"""
Fusing several ranked lists into one.

Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, 2009):

    RRF(d) = Σᵢ wᵢ / (k + rankᵢ(d))        (sum over the lists that contain d; wᵢ = 1 normally)

Worked example, k = 60:
    BM25 ranking:  [A, B, C]        dense ranking: [C, A, D]
    A: 1/(60+1) + 1/(60+2) = 0.01639 + 0.01613 = 0.03252   ← high in both lists
    C: 1/(60+3) + 1/(60+1) = 0.01587 + 0.01639 = 0.03226
    B: 1/(60+2)            = 0.01613                       ← only in one list
    D: 1/(60+3)            = 0.01587
    fused: [A, C, B, D]

Why ranks and not scores: BM25 scores are unbounded (3.1, 17.8, …) and cosine similarities sit in
[-1, 1], usually 0.1–0.7. Adding them lets whichever has the bigger numbers dominate. Ranks are on
the same scale for every method, so RRF needs no calibration at all.

What k does: it damps the advantage of the very top ranks. With k = 0, rank 1 scores 1.0 and
rank 2 only 0.5, so one list's top hit dominates. With k = 60, rank 1 (0.0164) and rank 10 (0.0143)
are close, so agreement between lists matters more than either list's exact order. 60 is the value
from the original paper and the usual default.

A document missing from a list simply gets nothing from that list (it is not given a pretend rank).
A document that appears twice in the same list (it shouldn't) is counted once, at its best rank.

normalised_score_fusion is the alternative that DOES use scores, after min-max scaling each list
to [0, 1]. It's kept for comparison in the evaluation. It is sensitive to outliers: one very high
BM25 score squashes all the others towards 0.
"""

from collections.abc import Hashable, Mapping, Sequence

Key = Hashable


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Key]], k: float = 60.0, weights: Mapping[str, float] | None = None
) -> list[tuple[Key, float]]:
    """
    rankings: list name → ids, best first. Returns (id, fused score) pairs, best first.
    Ties are broken by the best single rank the id achieved, then by first appearance, so the
    result is deterministic.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: dict[Key, float] = {}
    best_rank: dict[Key, int] = {}
    first_seen: dict[Key, int] = {}
    for name, ranking in rankings.items():
        weight = 1.0 if weights is None else weights.get(name, 1.0)
        seen_here: set[Key] = set()
        for rank, key in enumerate(ranking, start=1):
            if key in seen_here:  # duplicate inside one list: keep only its best (first) rank
                continue
            seen_here.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            best_rank[key] = min(best_rank.get(key, rank), rank)
            first_seen.setdefault(key, len(first_seen))
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], first_seen[kv[0]]))


def normalised_score_fusion(
    scored: Mapping[str, Sequence[tuple[Key, float]]], weights: Mapping[str, float] | None = None
) -> list[tuple[Key, float]]:
    """
    Min-max scale each list's scores to [0, 1], then take a weighted sum:
        fused(d) = Σᵢ wᵢ · (sᵢ(d) − minᵢ) / (maxᵢ − minᵢ)
    A list whose scores are all equal contributes 1.0 to each of its items.
    """
    fused: dict[Key, float] = {}
    first_seen: dict[Key, int] = {}
    for name, items in scored.items():
        if not items:
            continue
        weight = 1.0 if weights is None else weights.get(name, 1.0)
        best: dict[Key, float] = {}
        for key, score in items:  # duplicates: keep the higher score
            best[key] = max(score, best.get(key, score))
        low, high = min(best.values()), max(best.values())
        for key, score in best.items():
            norm = 1.0 if high == low else (score - low) / (high - low)
            fused[key] = fused.get(key, 0.0) + weight * norm
            first_seen.setdefault(key, len(first_seen))
    return sorted(fused.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
