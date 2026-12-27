"""
Hybrid retrieval: run BM25 and dense search, then fuse their rankings.

    question ─┬─► BM25 top-N (exact words, rare terms, codes, names)  ─┐
              └─► dense top-N (meaning, paraphrase, synonyms)          ─┴─► fuse (RRF) ─► one list

The two methods fail in different ways, which is why combining them helps: a passage that only one
method finds still enters the fused list, and a passage BOTH find rises to the top. N (the number of
candidates per method) is larger than the final top_k so each method can nominate passages the
other one ranked low.

Each Candidate keeps its rank and score from both methods (when it was in both lists), plus the
fused score, so the comparison panel and the relevance check can still see the original signals.
"""

import asyncio
from dataclasses import dataclass

import numpy as np

from app.core import tracing
from app.services.retrieval.bm25_retriever import BM25Retriever
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.rrf import normalised_score_fusion, reciprocal_rank_fusion
from app.services.retrieval.types import Candidate, Method

FUSION_STRATEGIES = ("rrf", "normalised")


@dataclass
class HybridSearch:
    fused: list[Candidate]  # the fused ranking, cut to top_k
    dense: list[Candidate]  # each method's own list, before fusion (kept for tracing)
    bm25: list[Candidate]


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        *,
        fusion: str = "rrf",
        rrf_k: float = 60.0,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        if fusion not in FUSION_STRATEGIES:
            raise ValueError(f"fusion must be one of {FUSION_STRATEGIES}")
        self._dense, self._bm25 = dense, bm25
        self.fusion, self._rrf_k = fusion, rrf_k
        self._weights = {Method.DENSE: dense_weight, Method.BM25: bm25_weight}

    async def retrieve(
        self, document_id: int, question: str, top_k: int, candidates_per_method: int,
        query_vector: np.ndarray | None = None,
    ) -> list[Candidate]:
        return (await self.search(document_id, question, top_k, candidates_per_method, query_vector)).fused

    async def search(
        self, document_id: int, question: str, top_k: int, candidates_per_method: int,
        query_vector: np.ndarray | None = None,
    ) -> HybridSearch:
        n = max(top_k, candidates_per_method)
        # The two searches run concurrently; each records its own span (retrieval.dense and
        # retrieval.bm25), so a trace shows them side by side, overlapping, as they ran.
        dense_hits, bm25_hits = await asyncio.gather(
            self._dense.retrieve(document_id, question, n, query_vector),
            self._bm25.retrieve(document_id, question, n),
        )
        return HybridSearch(self.fuse(dense_hits, bm25_hits)[:top_k], dense_hits, bm25_hits)

    def fuse(self, dense_hits: list[Candidate], bm25_hits: list[Candidate]) -> list[Candidate]:
        with tracing.span("retrieval.fusion", code_ref=(f"{__name__}:HybridRetriever.fuse"),
                          method=self.fusion, rrf_k=self._rrf_k if self.fusion == "rrf" else None,
                          dense_weight=self._weights[Method.DENSE], bm25_weight=self._weights[Method.BM25],
                          dense_in=len(dense_hits), bm25_in=len(bm25_hits)) as stage:
            fused = self._fuse(dense_hits, bm25_hits)
            both = {c.chunk_id for c in dense_hits} & {c.chunk_id for c in bm25_hits}
            stage.annotate(found_by_both=len(both), **tracing.ranking(fused, Method.FUSION))
            return fused

    def _fuse(self, dense_hits: list[Candidate], bm25_hits: list[Candidate]) -> list[Candidate]:
        # Merge by chunk id: one Candidate per chunk, carrying the scores/ranks from both lists.
        merged: dict[int, Candidate] = {}
        for hit in [*dense_hits, *bm25_hits]:
            existing = merged.get(hit.chunk_id)
            if existing is None:
                merged[hit.chunk_id] = Candidate(
                    hit.chunk_id, hit.chunk_index, hit.page_number, hit.content,
                    dict(hit.scores), dict(hit.ranks),
                )
            else:
                existing.scores.update(hit.scores)
                existing.ranks.update(hit.ranks)

        if self.fusion == "rrf":
            fused = reciprocal_rank_fusion(
                {Method.DENSE: [c.chunk_id for c in dense_hits], Method.BM25: [c.chunk_id for c in bm25_hits]},
                k=self._rrf_k, weights=self._weights,
            )
        else:
            fused = normalised_score_fusion(
                {
                    Method.DENSE: [(c.chunk_id, c.scores[Method.DENSE]) for c in dense_hits],
                    Method.BM25: [(c.chunk_id, c.scores[Method.BM25]) for c in bm25_hits],
                },
                weights=self._weights,
            )

        results = []
        for rank, (chunk_id, score) in enumerate(fused, start=1):
            candidate = merged[chunk_id]
            candidate.scores[Method.FUSION] = score
            candidate.ranks[Method.FUSION] = rank
            results.append(candidate)
        return results
