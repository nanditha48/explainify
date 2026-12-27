"""
One entry point for every retrieval mode, used by the RAG service, the /search endpoint and the
evaluation harness, so all three run the same code.

    dense                   question ─► embed ─► pgvector top-k
    bm25                    question ─► tokens ─► BM25 top-k
    hybrid                  both, top-N each ─► RRF ─► top-k
    hybrid_with_reranking   hybrid top-M ─► cross-encoder scores ─► sort ─► top-k

Relevance: every mode marks each result as relevant or not, using a threshold on a score that HAS
a stable meaning for that mode. Scores from different methods are never compared:
    dense                   cosine similarity ≥ min_similarity
    bm25                    BM25 score ≥ min_bm25_score
    hybrid                  either of the two above (each on its own scale)
    hybrid_with_reranking   cross-encoder logit ≥ min_rerank_score
RRF scores are not used as a threshold: they reflect position in the lists, not how relevant
anything is (the best chunk for an unrelated question still gets rank 1).

If the reranker can't be loaded or fails, the hybrid order is used and `fallback` says so. The
learner still gets an answer, and the developer sees why it may be worse.
"""

import asyncio
import logging
import time

import numpy as np

from app.core import tracing
from app.core.config import Settings
from app.core.errors import RerankerError
from app.db.documents_repo import DocumentsRepository
from app.services.embedding_service import EmbeddingService
from app.services.retrieval.bm25_retriever import BM25Index, BM25IndexCache, BM25Retriever
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.types import Candidate, Method, RetrievalMode, RetrievalResult, stage

logger = logging.getLogger(__name__)


class _Timer:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}

    def __call__(self, name: str):
        timer = self

        class _Span:
            def __enter__(self):
                self.start = time.perf_counter()

            def __exit__(self, *exc):
                timer.timings[name] = round((time.perf_counter() - self.start) * 1000, 2)

        return _Span()


class RetrievalService:
    def __init__(
        self,
        repo: DocumentsRepository,
        embedder: EmbeddingService,
        bm25_cache: BM25IndexCache,
        reranker: CrossEncoderReranker,
        settings: Settings,
    ):
        self._repo = repo
        self._settings = settings
        self._reranker = reranker
        self.dense = DenseRetriever(repo, embedder)
        self.bm25 = BM25Retriever(repo, bm25_cache)
        self.hybrid = HybridRetriever(
            self.dense, self.bm25, fusion=settings.fusion, rrf_k=settings.rrf_k,
            dense_weight=settings.dense_weight, bm25_weight=settings.bm25_weight,
        )

    async def retrieve(
        self, document_id: int, question: str, mode: RetrievalMode | None = None, top_k: int | None = None
    ) -> RetrievalResult:
        s = self._settings
        mode = RetrievalMode(mode or s.retrieval_mode)
        top_k = top_k or s.top_k
        with tracing.span("retrieval", code_ref=f"{__name__}:RetrievalService.retrieve", requested_mode=mode.value,
                          top_k=top_k) as overall:
            result = await self._retrieve(document_id, question, mode, top_k)
            overall.annotate(mode=result.mode.value, fallback=result.fallback is not None,
                             candidates=len(result.candidates), relevant=sum(result.relevant),
                             relevant_flags=list(result.relevant), chunk_ids=[c.chunk_id for c in result.candidates],
                             min_similarity=s.min_similarity, min_bm25_score=s.min_bm25_score,
                             min_rerank_score=s.min_rerank_score)
            return result

    async def _retrieve(self, document_id: int, question: str, mode: RetrievalMode, top_k: int) -> RetrievalResult:
        s = self._settings
        timer = _Timer()
        fallback = None
        query_vector: np.ndarray | None = None
        stages: dict[str, list[tuple[int, int, float]]] = {}

        with timer("total"):
            if mode != RetrievalMode.BM25:
                with timer("embed"):
                    query_vector = await self.dense.embed(question)

            with timer("search"):
                if mode == RetrievalMode.DENSE:
                    candidates = await self.dense.retrieve(document_id, question, top_k, query_vector)
                    stages[Method.DENSE] = stage(candidates, Method.DENSE)
                elif mode == RetrievalMode.BM25:
                    candidates = await self.bm25.retrieve(document_id, question, top_k)
                    stages[Method.BM25] = stage(candidates, Method.BM25)
                else:
                    width = s.rerank_candidates if mode == RetrievalMode.HYBRID_WITH_RERANKING else top_k
                    found = await self.hybrid.search(
                        document_id, question, width, s.candidates_per_method, query_vector
                    )
                    candidates = found.fused
                    stages[Method.DENSE] = stage(found.dense, Method.DENSE)
                    stages[Method.BM25] = stage(found.bm25, Method.BM25)
                    stages[Method.FUSION] = stage(candidates, Method.FUSION)

            if mode == RetrievalMode.HYBRID_WITH_RERANKING:
                with timer("rerank"), tracing.span(
                    "retrieval.rerank", code_ref="app.services.retrieval.reranker:CrossEncoderReranker.score",
                    model=getattr(self._reranker, "model_name", None), candidates=len(candidates),
                ) as reranking:
                    try:
                        before = [c.chunk_id for c in candidates]
                        candidates = await self._rerank(question, candidates)
                        stages[Method.RERANK] = stage(candidates, Method.RERANK)
                        reranking.annotate(order_before=before[:20], **tracing.ranking(candidates, Method.RERANK))
                    except RerankerError as exc:
                        logger.warning("Reranking skipped: %s", exc.message)
                        fallback = f"{exc.message} Showing hybrid results without reranking."
                        mode = RetrievalMode.HYBRID
                        reranking.fail(exc.code)
                if fallback:
                    tracing.mark("retrieval.fallback", code_ref=f"{__name__}:RetrievalService.retrieve",
                                 from_mode=RetrievalMode.HYBRID_WITH_RERANKING.value, to_mode=mode.value,
                                 reason="reranker_unavailable")
                candidates = candidates[:top_k]

            if mode == RetrievalMode.HYBRID and query_vector is not None:
                # Chunks found only by BM25 have no cosine score yet; the relevance check needs it.
                with timer("similarity_lookup"), tracing.span(
                    "retrieval.similarity_lookup", code_ref=f"{__name__}:RetrievalService._fill_similarities",
                    looked_up=sum(Method.DENSE not in c.scores for c in candidates),
                ):
                    await self._fill_similarities(document_id, query_vector, candidates)

        relevant = [self.is_relevant(c, mode) for c in candidates]
        return RetrievalResult(mode, candidates, relevant, fallback, timer.timings, stages)

    async def document_index(self, document_id: int) -> BM25Index:
        """The document's cached BM25 index (its chunks and vocabulary), e.g. for coverage checks."""
        return await self.bm25.index(document_id)

    async def _rerank(self, question: str, candidates: list[Candidate]) -> list[Candidate]:
        if not candidates:
            return candidates
        scores = await asyncio.to_thread(self._reranker.score, question, [c.content for c in candidates])
        for candidate, score in zip(candidates, scores, strict=True):
            candidate.scores[Method.RERANK] = float(score)
        # sorted() is stable: equal reranker scores keep their hybrid order.
        reranked = sorted(candidates, key=lambda c: -c.scores[Method.RERANK])
        for rank, candidate in enumerate(reranked, start=1):
            candidate.ranks[Method.RERANK] = rank
        return reranked

    async def _fill_similarities(
        self, document_id: int, query_vector: np.ndarray, candidates: list[Candidate]
    ) -> None:
        missing = [c.chunk_id for c in candidates if Method.DENSE not in c.scores]
        found = await self._repo.similarities(document_id, query_vector, missing)
        for c in candidates:
            if c.chunk_id in found:
                c.scores[Method.DENSE] = found[c.chunk_id]

    def is_relevant(self, candidate: Candidate, mode: RetrievalMode) -> bool:
        s = self._settings
        dense = candidate.scores.get(Method.DENSE)
        bm25 = candidate.scores.get(Method.BM25)
        dense_ok = dense is not None and dense >= s.min_similarity
        bm25_ok = bm25 is not None and bm25 >= s.min_bm25_score
        if mode == RetrievalMode.DENSE:
            return dense_ok
        if mode == RetrievalMode.BM25:
            return bm25_ok
        if mode == RetrievalMode.HYBRID:
            return dense_ok or bm25_ok
        rerank = candidate.scores.get(Method.RERANK)
        return rerank is not None and rerank >= s.min_rerank_score
