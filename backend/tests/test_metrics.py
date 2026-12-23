"""Evaluation metrics, checked against values computed by hand."""

import math

import pytest

from evaluation.metrics import dcg_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from evaluation.retrieval_eval import keyword_rank, score_query
from evaluation.dataset import EvalQuery

R = [False, True, False, True, False]  # relevant results at ranks 2 and 4


def test_precision_at_k():
    assert precision_at_k(R, 1) == 0
    assert precision_at_k(R, 2) == 0.5
    assert precision_at_k(R, 5) == pytest.approx(2 / 5)
    assert precision_at_k([True], 3) == pytest.approx(1 / 3)  # fewer results than K still divides by K


def test_recall_counts_distinct_evidence_items():
    found = [set(), {0}, {0}, {1}]
    assert recall_at_k(found, 2, 2) == 0.5
    assert recall_at_k(found, 3, 2) == 0.5  # the same item twice is still one item
    assert recall_at_k(found, 4, 2) == 1.0
    assert recall_at_k([], 3, 1) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(found, 1, 0)


def test_reciprocal_rank():
    assert reciprocal_rank(R) == 0.5
    assert reciprocal_rank([True]) == 1.0
    assert reciprocal_rank([False, False]) == 0.0


def test_ndcg_rewards_relevant_results_higher_up():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert dcg_at_k([float(r) for r in R], 5) == pytest.approx(dcg)
    assert ndcg_at_k(R, 5, n_relevant_available=2) == pytest.approx(dcg / ideal)
    assert ndcg_at_k([True, True, False], 3, 2) == pytest.approx(1.0)
    assert ndcg_at_k([False, True, True], 3, 2) < ndcg_at_k([True, False, True], 3, 2) < 1
    assert ndcg_at_k([False], 1, 0) == 0.0


def test_score_query_uses_evidence_phrases_per_chunk():
    q = EvalQuery("q", "doc", ("alpha", "beta"), "multi", "")
    row = score_query(q, [3, 1, 2], {1: {0}, 2: {1}, 3: set()})
    assert row["P@1"] == 0 and row["R@3"] == 1.0 and row["MRR"] == 0.5 and not row["top1_relevant"]


def test_phase3_keyword_baseline_counts_shared_words():
    from app.db.documents_repo import ChunkRow

    chunks = [ChunkRow(1, 0, 1, "bananas potassium"), ChunkRow(2, 1, 1, "dns error timeout")]
    assert keyword_rank("dns error?", chunks) == [2]
