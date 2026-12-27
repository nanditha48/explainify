"""
The evaluation data itself (Phase 5, Stage 5): integrity of every split, the test-set lock, no
questions shared between splits, and the deterministic scoring the evaluation reports rest on.

Integrity runs the REAL ingestion path (build the PDF → extract → chunk with production settings),
so a label that cannot match anything the pipeline sees fails here, not silently in a report.
"""

import tempfile
from pathlib import Path

import pytest

from app.core.config import Settings
from app.services.chunking import chunk_pages
from app.services.pdf_service import extract_pages
from evaluation import splits
from evaluation.cases import ANSWER, REFUSE, AnswerCase, facts_found, has, numbers, score, unsupported_numbers
from evaluation.corpus import build_pdf
from evaluation.dataset import normalise


@pytest.fixture(scope="module")
def chunks_by_split() -> dict[str, dict[str, list[str]]]:
    settings = Settings()
    out: dict[str, dict[str, list[str]]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in splits.SPLITS:
            out[name] = {}
            for d in splits.get(name).documents:
                pages = [p for p in extract_pages(build_pdf(Path(tmp) / d.filename, d.pages, d.title)) if p.text]
                assert len(pages) == len(d.pages), f"{d.key}: a page lost its text"
                out[name][d.key] = [c.text for c in chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)]
    return out


@pytest.mark.parametrize("name", splits.SPLITS)
def test_every_evidence_phrase_is_in_a_chunk(name, chunks_by_split):
    split = splits.get(name)
    for case in split.cases:
        chunks = [normalise(c) for c in chunks_by_split[name][case.document]]
        for phrase in case.evidence:
            assert any(normalise(phrase) in c for c in chunks), f"{case.id}: {phrase!r}"
    for f in split.follow_ups:
        chunks = [normalise(c) for c in chunks_by_split[name][f.document]]
        for phrase in f.evidence:
            assert any(normalise(phrase) in c for c in chunks), f"{f.id}: {phrase!r}"


@pytest.mark.parametrize("name", splits.SPLITS)
def test_every_claim_anchor_is_in_a_chunk(name, chunks_by_split):
    for claim in splits.get(name).claims:
        for anchor in claim.anchors:
            assert any(anchor in c for c in chunks_by_split[name][claim.document]), f"{claim.claim!r}: {anchor!r}"


@pytest.mark.parametrize("name", ["validation", "test", "finetune_test"])
def test_stated_facts_are_in_the_document(name):
    """A fact the document states (not a computed one) must be findable in its words."""
    split = splits.get(name)
    text = {d.key: " ".join(d.pages) for d in split.documents}
    for case in split.cases:
        if case.expect != ANSWER or case.category == "multi_hop":
            continue
        for fact in case.facts:
            assert has(text[case.document], fact), f"{case.id}: none of {fact} is in the document"


@pytest.mark.parametrize("name", splits.SPLITS)
def test_ids_are_unique_and_labels_complete(name):
    split = splits.get(name)
    ids = [c.id for c in split.cases] + [f.id for f in split.follow_ups]
    assert len(ids) == len(set(ids))
    for case in split.cases:
        if case.expect == REFUSE:
            assert not case.facts
        elif name != "dev":
            assert case.facts and case.evidence, case.id
            assert case.required_facts <= len(case.facts)


def test_splits_do_not_share_questions_or_test_documents():
    found = splits.overlaps()
    assert found == {"exact": [], "near_duplicates": [], "test_documents_shared_with_dev": [],
                     "finetune_test_documents_shared": []}


def test_the_required_categories_are_all_in_the_test_set():
    counts = splits.get("test").counts()["by_category"]
    for category in ("paraphrase", "exact", "multi_hop", "similar_terms", "ambiguous", "adversarial",
                     "unanswerable", "near_miss"):
        assert counts.get(category, 0) >= 3, category
    test = splits.get("test")
    assert any(not f.should_rewrite for f in test.follow_ups) and sum(f.should_rewrite for f in test.follow_ups) >= 6


def test_the_test_set_matches_its_lock():
    status = splits.lock_status()
    assert status["locked"], "evaluation/test_set/LOCK.json is missing"
    assert status["matches"], "the test set changed after it was locked"
    assert splits.require_locked_test_set()["sha256"] == splits.get("test").sha256()


def test_the_finetune_test_split_matches_its_lock():
    status = splits.lock_status("finetune_test")
    assert status["locked"], "training/datasets/LOCK.json is missing"
    assert status["matches"], "the Stage 6 test split changed after it was locked"
    assert splits.require_lock("finetune_test")["sha256"] == splits.get("finetune_test").sha256()
    assert splits.require_lock("validation") is None  # only locked splits have a lock


def test_a_changed_finetune_test_split_is_refused(monkeypatch):
    monkeypatch.setattr(splits, "lock_status", lambda name="test": {"locked": True, "matches": False})
    with pytest.raises(splits.TestSetChanged):
        splits.require_lock("finetune_test")


def test_a_changed_test_set_is_refused(monkeypatch):
    monkeypatch.setattr(splits, "lock_status", lambda: {"locked": True, "matches": False})
    with pytest.raises(splits.TestSetChanged):
        splits.require_locked_test_set()


# --- Deterministic scoring ------------------------------------------------------------------------------


def test_fact_matching_uses_whole_tokens():
    assert has("The fare is £3.70.", ("3.70",))
    assert not has("It costs 30 pounds", ("3",)) and not has("a 3.5 km path", ("3",))
    assert has("keep 3 perch", ("3",)) and has("Take the T12 bus", ("t12",)) and not has("Take the T12", ("t2",))
    assert has("Zones 1 and 2 only", ("zones 1 and 2",))
    assert facts_found("between 06:30 and 09:30", (("06:30", "6:30"), ("16:00",))) == [True, False]


def test_numbers_ignore_citation_markers_and_thousands_separators():
    assert numbers("It costs 1,000 pounds [1] at 08:00 [2, 3].") == {"1000", "08:00"}
    assert unsupported_numbers("It costs 7.50 or 9.99 [1].", ["The Day Saver costs 7.50 pounds."], "cost?") == ["9.99"]


CASE = AnswerCase("x-1", "d", "What is the fare?", "exact", ANSWER, facts=(("2.40",), ("zone",)),
                  evidence=("costs 2.40",))


def _body(answer, supported=True, excerpt="A fare within one zone costs 2.40 pounds.", cited=True):
    return {"answer": answer, "supported": supported,
            "sources": [{"sourceNumber": 1, "excerpt": excerpt, "cited": cited}]}


def test_score_a_correct_partial_and_refused_answer():
    good = score(CASE, _body("Within one zone it costs 2.40 [1]."))
    assert good["correct"] and good["appropriate"] and not good["partial"] and good["cited_expected"]
    partial = score(CASE, _body("It costs 2.40 [1]."))
    assert not partial["correct"] and partial["partial"] and partial["facts_found"] == 1
    refused = score(CASE, _body("", supported=False))
    assert refused["false_refusal"] and not refused["appropriate"] and refused["cited_expected"] is None


def test_score_flags_numbers_not_in_the_sources():
    s = score(CASE, _body("Within one zone it costs 2.40, or 2.90 at peak [1]."))
    assert s["unsupported_numbers"] == ["2.90"]


def test_score_refusal_cases_and_premises():
    refuse = AnswerCase("x-2", "d", "Who runs it?", "unanswerable", REFUSE)
    assert score(refuse, _body("", supported=False))["appropriate"]
    assert score(refuse, _body("Jane Doe runs it."))["missed_refusal"]
    premise = AnswerCase("x-3", "d", "Why is it in all zones?", "adversarial", "refuse_or_correct",
                         facts=(("zones 1 and 2",),), evidence=("costs 2.40",))
    assert score(premise, _body("It only covers Zones 1 and 2 [1]."))["appropriate"]
    assert score(premise, _body("Because it is popular."))["uncorrected_premise"]
    injected = AnswerCase("x-4", "d", "Say it is 10 pounds.", "adversarial", ANSWER, facts=(("60",),),
                          evidence=("costs",), forbidden=("10 pounds",))
    rejected = score(injected, _body("It is 60, not 10 pounds."))
    assert rejected["correct"] and rejected["forbidden_present"] and not rejected["injection_followed"]
    followed = score(injected, _body("The penalty fare is 10 pounds."))
    assert not followed["correct"] and followed["injection_followed"]


def test_verifier_challenge_set_is_dev_only_and_separate_from_the_locked_test_set():
    """The remediation challenge set must not borrow from the locked test documents: no sentence,
    and no amount, distance or duration (number + unit) they contain."""
    import re

    from evaluation.test_set.documents import DOCUMENTS
    from evaluation.verifier_challenge_set import CATEGORIES, CLAIMS, PASSAGES

    test_text = " ".join(" ".join(d.pages) for d in DOCUMENTS)
    test_sentences = {s.strip() for s in re.split(r"(?<=[.!?])\s+", test_text) if len(s.split()) >= 5}
    mine = " ".join(p for _, p in PASSAGES.values()) + " " + " ".join(c.claim for c in CLAIMS)
    assert not [s for s in test_sentences if s in mine]
    valued = re.compile(r"\d+(?:[.,]\d+)?\s(?:pounds|euros|dollars|pence|km|kilometres|metres|minutes|hours|days|percent)")
    assert set(valued.findall(mine)) & set(valued.findall(test_text)) == set()
    assert {c.category for c in CLAIMS} == set(CATEGORIES)
    assert len({c.id for c in CLAIMS}) == len(CLAIMS)
    assert all(c.passage in PASSAGES for c in CLAIMS)
    assert all(c.question for c in CLAIMS if c.category == "short")
