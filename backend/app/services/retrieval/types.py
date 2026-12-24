"""
The common currency of the retrieval package.

Every retriever (dense, BM25, hybrid, reranked) returns a ranked list of `Candidate`s, so they can
be fused, reranked, evaluated and shown side by side. Each candidate remembers the rank and score it
got from EACH method that saw it. Scores from different methods live on different scales (cosine
in [-1, 1], BM25 in [0, ∞), RRF around 0.01–0.03, reranker logits around -11…+11), so they are
kept apart and never added or compared directly.
"""

from dataclasses import dataclass, field
from enum import StrEnum


class RetrievalMode(StrEnum):
    DENSE = "dense"  # embeddings + pgvector cosine search (Phase 3)
    BM25 = "bm25"  # lexical: term frequency × inverse document frequency
    HYBRID = "hybrid"  # both, fused by rank (RRF) or by normalised score
    HYBRID_WITH_RERANKING = "hybrid_with_reranking"  # hybrid candidates re-scored by a cross-encoder


class Method(StrEnum):
    """Keys for Candidate.scores / Candidate.ranks."""

    DENSE = "dense"
    BM25 = "bm25"
    FUSION = "fusion"
    RERANK = "rerank"


@dataclass
class Candidate:
    chunk_id: int
    chunk_index: int
    page_number: int
    content: str
    scores: dict[str, float] = field(default_factory=dict)  # Method → score on that method's scale
    ranks: dict[str, int] = field(default_factory=dict)  # Method → 1-based rank in that method's list

    @property
    def similarity(self) -> float | None:
        """Cosine similarity with the question, if the dense retriever scored this chunk."""
        return self.scores.get(Method.DENSE)


@dataclass
class RetrievalResult:
    mode: RetrievalMode  # the mode actually used (may differ from the one asked for, see fallback)
    candidates: list[Candidate]  # final order, best first, at most top_k
    relevant: list[bool]  # one per candidate: did it pass the relevance threshold for this mode?
    fallback: str | None = None  # why a cheaper mode was used, e.g. the reranker failed to load
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Each method's own ranked list before it was fused or cut to top_k, for tracing:
    # Method → [(chunk_id, rank, score)]. IDs and numbers only, never passage text.
    stages: dict[str, list[tuple[int, int, float]]] = field(default_factory=dict)


def stage(candidates: list["Candidate"], method: str) -> list[tuple[int, int, float]]:
    return [(c.chunk_id, c.ranks[method], round(c.scores[method], 4))
            for c in candidates if method in c.ranks and method in c.scores]
