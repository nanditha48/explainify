"""
RetrievalService: mode selection, hybrid fusion, reranking order, fallback and relevance, with a
fake repository (no database), FakeEmbedder (bag of words) and FakeReranker (word overlap).
"""

import numpy as np
import pytest

from app.core.config import Settings
from app.db.documents_repo import ChunkRow, RetrievedChunk
from app.services.retrieval.bm25_retriever import BM25IndexCache
from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import Candidate, Method, RetrievalMode
from tests.conftest import FakeEmbedder, FakeReranker

pytestmark = pytest.mark.anyio

TEXTS = {
    1: (1, "Error E-271 means the upstream DNS server did not answer in time."),
    2: (1, "Error E-217 means the DHCP address pool is exhausted."),
    3: (2, "Photosynthesis lets green plants turn sunlight into sugar."),
    4: (3, "Bananas are rich in potassium."),
}


class SearchRepo:
    """Dense search ranks by the FakeEmbedder's cosine, like pgvector would."""

    def __init__(self):
        self.embedder = FakeEmbedder()
        self.dense_calls = 0
        self.similarity_lookups: list[list[int]] = []

    def _sims(self, q: np.ndarray) -> dict[int, float]:
        return {cid: float(self.embedder.embed_query(text) @ q) for cid, (_, text) in TEXTS.items()}

    async def search(self, document_id, query_embedding, top_k):
        self.dense_calls += 1
        sims = self._sims(query_embedding)
        order = sorted(sims, key=lambda cid: -sims[cid])[:top_k]
        return [RetrievedChunk(cid, cid - 1, TEXTS[cid][0], TEXTS[cid][1], sims[cid]) for cid in order]

    async def list_chunks(self, document_id):
        return [ChunkRow(cid, cid - 1, page, text) for cid, (page, text) in TEXTS.items()]

    async def similarities(self, document_id, query_embedding, chunk_ids):
        self.similarity_lookups.append(list(chunk_ids))
        sims = self._sims(query_embedding)
        return {cid: sims[cid] for cid in chunk_ids}


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        self.queries = 0

    def embed_query(self, text):
        self.queries += 1
        return super().embed_query(text)


def service(repo=None, reranker=None, embedder=None, **overrides):
    settings = Settings(top_k=3, min_similarity=0.25, min_bm25_score=0.5, min_rerank_score=-4.5, **overrides)
    return RetrievalService(repo or SearchRepo(), embedder or FakeEmbedder(), BM25IndexCache(),
                            reranker or FakeReranker(), settings)


# --- Mode selection -----------------------------------------------------------------------------


async def test_dense_mode_uses_only_vector_search():
    repo, embedder = SearchRepo(), CountingEmbedder()
    result = await service(repo, embedder=embedder).retrieve(1, "DNS server answer", RetrievalMode.DENSE)
    assert result.mode == RetrievalMode.DENSE and repo.dense_calls == 1 and embedder.queries == 1
    assert all(set(c.scores) == {Method.DENSE} for c in result.candidates)
    assert result.candidates[0].chunk_id == 1


async def test_bm25_mode_never_embeds_the_question():
    repo, embedder = SearchRepo(), CountingEmbedder()
    result = await service(repo, embedder=embedder).retrieve(1, "What does E-217 mean?", RetrievalMode.BM25)
    assert embedder.queries == 0 and repo.dense_calls == 0
    assert result.candidates[0].chunk_id == 2
    assert all(set(c.scores) == {Method.BM25} for c in result.candidates)


async def test_default_mode_comes_from_settings_and_top_k_is_respected():
    result = await service(retrieval_mode=RetrievalMode.BM25).retrieve(1, "error means", top_k=1)
    assert result.mode == RetrievalMode.BM25 and len(result.candidates) == 1


async def test_hybrid_runs_both_and_fills_missing_similarities():
    repo = SearchRepo()
    result = await service(repo, candidates_per_method=3).retrieve(1, "What does E-217 mean?", RetrievalMode.HYBRID)
    assert result.mode == RetrievalMode.HYBRID and repo.dense_calls == 1
    top = result.candidates[0]
    assert top.chunk_id == 2 and Method.FUSION in top.scores and Method.BM25 in top.ranks
    assert len({c.chunk_id for c in result.candidates}) == len(result.candidates)  # no duplicates
    assert all(c.similarity is not None for c in result.candidates)  # BM25-only hits got a cosine


async def test_reranking_reorders_hybrid_candidates_by_cross_encoder_score():
    reranker = FakeReranker()
    result = await service(reranker=reranker).retrieve(
        1, "error dns server upstream answer time", RetrievalMode.HYBRID_WITH_RERANKING
    )
    assert result.mode == RetrievalMode.HYBRID_WITH_RERANKING and result.fallback is None
    scores = [c.scores[Method.RERANK] for c in result.candidates]
    assert scores == sorted(scores, reverse=True)
    assert [c.ranks[Method.RERANK] for c in result.candidates] == list(range(1, len(scores) + 1))
    assert result.candidates[0].chunk_id == 1
    assert reranker.calls[0][1] <= 20  # only the candidates are scored, never the whole database
    assert "rerank" in result.timings_ms and "total" in result.timings_ms


async def test_rerank_candidates_setting_limits_the_work():
    reranker = FakeReranker()
    await service(reranker=reranker, rerank_candidates=3).retrieve(1, "error means", RetrievalMode.HYBRID_WITH_RERANKING)
    assert reranker.calls == [("error means", 3)]


async def test_reranker_failure_falls_back_to_hybrid_and_says_why():
    result = await service(reranker=FakeReranker(fail=True)).retrieve(
        1, "What does E-217 mean?", RetrievalMode.HYBRID_WITH_RERANKING
    )
    assert result.mode == RetrievalMode.HYBRID
    assert "couldn't be loaded" in result.fallback and "without reranking" in result.fallback
    assert result.candidates[0].chunk_id == 2 and len(result.candidates) == 3


# --- Relevance ----------------------------------------------------------------------------------


def cand(**scores) -> Candidate:
    return Candidate(1, 0, 1, "x", scores={Method(k): v for k, v in scores.items()})


@pytest.mark.parametrize(
    "mode, scores, expected",
    [
        (RetrievalMode.DENSE, {"dense": 0.3}, True),
        (RetrievalMode.DENSE, {"dense": 0.2}, False),
        (RetrievalMode.BM25, {"bm25": 0.6}, True),
        (RetrievalMode.BM25, {"bm25": 0.4, "dense": 0.9}, False),  # each mode uses its own signal
        (RetrievalMode.HYBRID, {"dense": 0.1, "bm25": 0.6}, True),  # either signal is enough
        (RetrievalMode.HYBRID, {"dense": 0.1, "bm25": 0.1, "fusion": 0.03}, False),  # RRF is not a threshold
        (RetrievalMode.HYBRID_WITH_RERANKING, {"rerank": -4.0, "dense": 0.0}, True),
        (RetrievalMode.HYBRID_WITH_RERANKING, {"rerank": -5.0, "dense": 0.9}, False),
    ],
)
def test_relevance_uses_each_signal_on_its_own_scale(mode, scores, expected):
    assert service().is_relevant(cand(**scores), mode) is expected


async def test_unrelated_question_has_no_relevant_results_in_any_mode():
    svc = service()
    for mode in RetrievalMode:
        result = await svc.retrieve(1, "Who won the football World Cup?", mode)
        assert not any(result.relevant), mode


# --- Hybrid fusion details ----------------------------------------------------------------------


def test_fuse_merges_metadata_and_keeps_both_ranks():
    dense = [Candidate(7, 3, 4, "text", {Method.DENSE: 0.7}, {Method.DENSE: 1}),
             Candidate(8, 4, 5, "other", {Method.DENSE: 0.5}, {Method.DENSE: 2})]
    bm25 = [Candidate(8, 4, 5, "other", {Method.BM25: 9.1}, {Method.BM25: 1})]
    fused = HybridRetriever(None, None).fuse(dense, bm25)
    assert [c.chunk_id for c in fused] == [8, 7]
    assert fused[0].ranks == {Method.DENSE: 2, Method.BM25: 1, Method.FUSION: 1}
    assert fused[0].scores[Method.BM25] == 9.1 and fused[0].page_number == 5
    assert dense[1].scores == {Method.DENSE: 0.5}  # inputs are not mutated


def test_normalised_fusion_can_be_selected_and_unknown_strategy_is_rejected():
    dense = [Candidate(1, 0, 1, "a", {Method.DENSE: 0.9}, {Method.DENSE: 1}),
             Candidate(2, 1, 1, "b", {Method.DENSE: 0.1}, {Method.DENSE: 2})]
    bm25 = [Candidate(2, 1, 1, "b", {Method.BM25: 10.0}, {Method.BM25: 1}),
            Candidate(1, 0, 1, "a", {Method.BM25: 9.9}, {Method.BM25: 2})]
    fused = HybridRetriever(None, None, fusion="normalised").fuse(dense, bm25)
    assert fused[0].chunk_id == 1  # 1.0 + 0.0 vs 0.0 + 1.0 → tie broken by first appearance; a's dense win
    with pytest.raises(ValueError):
        HybridRetriever(None, None, fusion="sum")


def test_settings_reject_top_k_larger_than_the_candidate_pool():
    with pytest.raises(ValueError):
        Settings(top_k=30, candidates_per_method=20)
    with pytest.raises(ValueError):
        Settings(retrieval_mode="magic")


async def test_bm25_only_hits_get_their_cosine_from_the_database():
    class NarrowDense(SearchRepo):
        async def search(self, document_id, query_embedding, top_k):  # dense finds only chunk 3
            return [RetrievedChunk(3, 2, 2, TEXTS[3][1], 0.05)]

    repo = NarrowDense()
    result = await service(repo).retrieve(1, "What does E-217 mean?", RetrievalMode.HYBRID)
    assert repo.similarity_lookups and set(repo.similarity_lookups[0]) == {1, 2}
    assert {c.chunk_id for c in result.candidates} == {1, 2, 3}
    # Each method's rank-1 chunk gets 1/(60+1): a tie, broken deterministically.
    top_two = result.candidates[:2]
    assert {c.chunk_id for c in top_two} == {2, 3}
    assert top_two[0].scores[Method.FUSION] == pytest.approx(top_two[1].scores[Method.FUSION]) == pytest.approx(1 / 61)
