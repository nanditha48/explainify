"""Reciprocal Rank Fusion and normalised score fusion."""

import pytest

from app.services.retrieval.rrf import normalised_score_fusion, reciprocal_rank_fusion


def test_worked_example_matches_the_formula():
    fused = dict(reciprocal_rank_fusion({"bm25": ["A", "B", "C"], "dense": ["C", "A", "D"]}, k=60))
    assert fused["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["C"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["B"] == pytest.approx(1 / 62)
    assert fused["D"] == pytest.approx(1 / 63)
    assert list(fused) == ["A", "C", "B", "D"]


def test_item_in_only_one_list_still_counts_but_below_agreement():
    order = [key for key, _ in reciprocal_rank_fusion({"x": ["solo", "both"], "y": ["both"]})]
    assert order == ["both", "solo"]


def test_duplicates_inside_one_list_count_once_at_their_best_rank():
    with_dup = dict(reciprocal_rank_fusion({"x": ["A", "B", "A"]}, k=60))
    assert with_dup["A"] == pytest.approx(1 / 61)
    assert with_dup["B"] == pytest.approx(1 / 62)


def test_each_id_appears_once_in_the_output():
    fused = reciprocal_rank_fusion({"x": ["A", "B"], "y": ["B", "A"], "z": ["A"]})
    assert sorted(key for key, _ in fused) == ["A", "B"]


def test_k_changes_how_much_the_top_rank_dominates():
    lists = {"x": ["A", "B", "C", "D"], "y": ["D", "C", "B", "Z"]}
    # Small k: A's single 1st place beats C's two middling ranks. Large k: agreement wins.
    assert reciprocal_rank_fusion(lists, k=0)[0][0] in {"A", "D"}
    large = [key for key, _ in reciprocal_rank_fusion(lists, k=1000)]
    assert large.index("C") < large.index("A")


def test_weights_scale_each_list():
    fused = dict(reciprocal_rank_fusion({"x": ["A"], "y": ["B"]}, k=60, weights={"x": 2.0}))
    assert fused["A"] == pytest.approx(2 / 61) and fused["B"] == pytest.approx(1 / 61)


def test_ties_are_deterministic_and_empty_input_is_fine():
    assert [k for k, _ in reciprocal_rank_fusion({"x": ["A"], "y": ["B"]})] == ["A", "B"]
    assert reciprocal_rank_fusion({}) == [] and reciprocal_rank_fusion({"x": []}) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"x": ["A"]}, k=-1)


def test_normalised_fusion_puts_scores_on_the_same_scale():
    fused = dict(normalised_score_fusion({
        "bm25": [("A", 14.2), ("B", 9.8), ("C", 2.1)],
        "dense": [("C", 0.62), ("A", 0.41), ("D", 0.39)],
    }))
    assert fused["A"] == pytest.approx(1.0 + (0.41 - 0.39) / (0.62 - 0.39))
    assert fused["C"] == pytest.approx(0.0 + 1.0)
    assert fused["D"] == pytest.approx(0.0)


def test_normalised_fusion_handles_equal_scores_and_duplicates():
    fused = dict(normalised_score_fusion({"x": [("A", 3.0), ("B", 3.0), ("A", 1.0)], "y": []}))
    assert fused == {"A": 1.0, "B": 1.0}
