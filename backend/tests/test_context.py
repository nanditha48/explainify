"""Context selection: relevant only, no near-duplicates, within the size budget, order kept."""

from app.services.retrieval.context import jaccard, select_context
from app.services.retrieval.types import Candidate


def c(chunk_id: int, text: str, page: int = 1) -> Candidate:
    return Candidate(chunk_id, chunk_id, page, text)


def test_irrelevant_passages_are_dropped_and_order_is_kept():
    picked = select_context([c(1, "alpha beta"), c(2, "gamma delta"), c(3, "epsilon")], [True, False, True],
                            max_chars=1000)
    assert [p.chunk_id for p in picked.passages] == [1, 3]


def test_near_duplicates_keep_the_higher_ranked_copy():
    header = "Fernhill FR-200 Administrator Handbook chapter three error codes"
    picked = select_context(
        [c(1, header + " page 3", page=3), c(2, header + " page 4", page=4), c(3, "different content here")],
        [True, True, True], max_chars=1000, duplicate_threshold=0.8,
    )
    assert [p.chunk_id for p in picked.passages] == [1, 3]
    assert picked.dropped_duplicates == 1
    assert picked.passages[0].page_number == 3  # metadata of the kept copy is intact


def test_budget_limits_context_but_always_keeps_the_best_passage():
    long = "word " * 300  # 1,500 characters
    picked = select_context([c(1, long), c(2, "second " * 100), c(3, "short one")], [True] * 3, max_chars=1000)
    assert [p.chunk_id for p in picked.passages] == [1]
    assert picked.dropped_for_budget == 2
    picked = select_context([c(1, "a b c"), c(2, "x " * 400), c(3, "d e f")], [True] * 3, max_chars=100)
    assert [p.chunk_id for p in picked.passages] == [1, 3]  # a smaller later passage can still fit


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard(set(), set()) == 1.0
