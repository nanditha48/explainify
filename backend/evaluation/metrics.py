"""
Retrieval metrics. Inputs are per-query: `relevant[i]` says whether the i-th result (best first)
is relevant; for recall, `found[i]` lists which evidence items result i contains.

    precision@K = (relevant results in the top K) / K
        "Of what I handed the LLM, how much was useful?" Low precision = noise in the prompt.
    recall@K    = (evidence items found in the top K) / (all evidence items)
        "Did I find everything needed?" For RAG this matters most: the LLM can't use a passage
        that wasn't retrieved.
    MRR         = mean over queries of 1 / (rank of the first relevant result), 0 if none
        "How far down is the first good result?" 1st → 1, 2nd → 0.5, 3rd → 0.33.
    nDCG@K      = DCG@K / IDCG@K, where DCG@K = Σᵢ₌₁ᴷ relᵢ / log₂(i + 1)
        Like precision, but a relevant result at rank 1 counts more than one at rank 5
        (1, 0.63, 0.5, 0.43, 0.39, ...), and it's divided by the best achievable DCG (all relevant
        results first), so a perfect ranking scores 1.0 whatever the number of relevant results.
        We use binary relevance (0/1); graded relevance (0/1/2/3) plugs into the same formula.
"""

import math
from collections.abc import Sequence


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    return sum(bool(r) for r in relevant[:k]) / k


def recall_at_k(found: Sequence[set[int]], k: int, n_evidence: int) -> float:
    if n_evidence == 0:
        raise ValueError("a query needs at least one evidence item")
    covered = set().union(*found[:k]) if found[:k] else set()
    return len(covered) / n_evidence


def reciprocal_rank(relevant: Sequence[bool]) -> float:
    return next((1 / rank for rank, r in enumerate(relevant, start=1) if r), 0.0)


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], start=1))


def ndcg_at_k(relevant: Sequence[bool], k: int, n_relevant_available: int) -> float:
    """n_relevant_available: how many relevant chunks exist in the document (for the ideal ranking)."""
    ideal = dcg_at_k([1.0] * min(k, n_relevant_available), k)
    return dcg_at_k([float(r) for r in relevant], k) / ideal if ideal else 0.0
