"""
Unit: the answer verifier with scripted NLI probabilities (every verdict, status and failure path),
plus a few checks with the REAL NLI model (skipped if it can't be loaded).
"""

import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import VerifierError
from app.services.answering.verifier import AnswerStatus, AnswerVerifier, NliModel, Verdict
from tests.conftest import FakeNli

SOURCES = ["Black holes trap light.", "Plates cause earthquakes."]


def verifier(nli=None, **kwargs) -> AnswerVerifier:
    options = {"entailment_threshold": 0.88, "contradiction_threshold": 0.97, "premise_window": 3,
               "title_prefix": False, **kwargs}
    return AnswerVerifier(FakeNli() if nli is None else nli, **options)


class ScriptedNli:
    """Returns the same [entailment, neutral, contradiction] row for every pair."""

    def __init__(self, row):
        self.row, self.pairs = row, []

    def probabilities(self, pairs):
        self.pairs += pairs
        return np.array([self.row] * len(pairs), dtype=np.float32).reshape(-1, 3)


# --- Answer-level status ----------------------------------------------------------------------


def test_all_claims_entailed_is_supported():
    v = verifier().verify("Black holes trap light [1]. Plates cause earthquakes [2].", SOURCES)
    assert v.status == AnswerStatus.SUPPORTED
    assert [c.verdict for c in v.checks] == [Verdict.SUPPORTED, Verdict.SUPPORTED]
    assert v.problems == []


def test_some_claims_unsupported_is_partial():
    v = verifier().verify("Black holes trap light [1]. Black holes are purple [1].", SOURCES)
    assert v.status == AnswerStatus.PARTIAL
    assert [c.verdict for c in v.checks] == [Verdict.SUPPORTED, Verdict.UNSUPPORTED]
    assert [c.claim.text for c in v.problems] == ["Black holes are purple."]


def test_no_claim_entailed_is_unsupported():
    v = verifier().verify("Black holes are purple [1].", SOURCES)
    assert v.status == AnswerStatus.UNSUPPORTED


def test_a_contradicted_claim_with_nothing_supported_is_contradicted():
    v = verifier().verify("Black holes never trap light [1].", SOURCES)  # FakeNli: "never" contradicts
    assert v.status == AnswerStatus.CONTRADICTED
    assert v.checks[0].verdict == Verdict.CONTRADICTED


def test_contradicted_plus_supported_is_partial_and_lists_the_contradiction_as_a_problem():
    v = verifier().verify("Black holes trap light [1]. Plates never move [2].", SOURCES)
    assert v.status == AnswerStatus.PARTIAL
    assert [c.verdict for c in v.problems] == [Verdict.CONTRADICTED]


# --- Thresholds -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "verdict"),
    [
        ([0.88, 0.10, 0.02], Verdict.SUPPORTED),  # exactly at the entailment threshold
        ([0.87, 0.12, 0.01], Verdict.UNSUPPORTED),  # just below it, neutral
        ([0.01, 0.02, 0.97], Verdict.CONTRADICTED),  # at the contradiction threshold
        ([0.01, 0.03, 0.96], Verdict.UNSUPPORTED),  # just below: unsupported, not contradicted
        ([0.90, 0.00, 0.95], Verdict.SUPPORTED),  # entailment is checked first
    ],
)
def test_thresholds_decide_the_verdict(row, verdict):
    v = verifier(ScriptedNli(row)).verify("Black holes trap light [1].", SOURCES)
    assert v.checks[0].verdict == verdict
    assert v.checks[0].entailment == pytest.approx(row[0], abs=1e-4)


def test_contradiction_from_a_joined_premise_is_ignored():
    class JoinedContradicts:
        def probabilities(self, pairs):
            # Single passages: neutral. The two passages joined: "contradiction".
            return np.array([[0.02, 0.01, 0.97] if "\n" in p else [0.05, 0.9, 0.05] for p, _ in pairs],
                            dtype=np.float32)

    v = verifier(JoinedContradicts()).verify("Light and plates are linked [1][2].", SOURCES)
    assert v.checks[0].verdict == Verdict.UNSUPPORTED  # not CONTRADICTED


# --- Deterministic checks and evidence --------------------------------------------------------


def test_a_fabricated_number_is_rejected_without_calling_the_model():
    nli = ScriptedNli([0.99, 0.0, 0.01])  # the model would accept it
    v = verifier(nli).verify("Black holes trap light within 12 seconds [1].", SOURCES)
    assert v.checks[0].verdict == Verdict.UNSUPPORTED
    assert v.checks[0].fabricated == ["12"]
    assert nli.pairs == []


def test_codes_in_the_document_title_are_not_fabricated():
    v = verifier().verify("The FR-200 traps light [1].", SOURCES, document_title="FR-200 Handbook")
    assert v.checks[0].fabricated == []


def test_evidence_is_the_cited_source_then_the_answers_citations_then_everything():
    v = verifier().verify("Black holes trap light [1]. Plates cause earthquakes.", SOURCES)
    assert [(c.evidence, c.evidence_from) for c in v.checks] == [([1], "cited"), ([1], "answer_citations")]
    v = verifier().verify("Black holes trap light.", SOURCES)
    assert (v.checks[0].evidence, v.checks[0].evidence_from) == ([1, 2], "all_sources")


def test_without_inline_citations_the_listed_sources_are_the_evidence():
    # llama3.1 often fills cited_sources but writes no [n]: the listed sources are what it credits.
    v = verifier().verify("Black holes trap light. Plates cause earthquakes.", SOURCES, listed_sources=[2])
    assert [(c.evidence, c.evidence_from) for c in v.checks] == [([2], "listed"), ([2], "listed")]
    assert [c.verdict for c in v.checks] == ["unsupported", "supported"]  # the first credits the wrong source
    assert v.status == AnswerStatus.PARTIAL


def test_inline_citations_take_precedence_over_the_listed_sources():
    v = verifier().verify("Black holes trap light [1]. Plates cause earthquakes.", SOURCES, listed_sources=[2])
    assert [c.evidence_from for c in v.checks] == ["cited", "answer_citations"]


def test_invalid_listed_sources_fall_back_to_every_source():
    v = verifier().verify("Black holes trap light.", SOURCES, listed_sources=[0, 9])
    assert v.checks[0].evidence_from == "all_sources" and v.status == AnswerStatus.SUPPORTED


def test_invalid_citation_numbers_are_ignored():
    v = verifier().verify("Black holes trap light [7].", SOURCES)
    assert v.checks[0].evidence_from == "all_sources"
    assert v.status == AnswerStatus.SUPPORTED


def test_a_claim_cited_to_the_wrong_source_is_not_supported():
    v = verifier().verify("Black holes trap light [2].", SOURCES)
    assert v.status == AnswerStatus.UNSUPPORTED


def test_introductions_are_skipped_and_a_bare_answer_is_checked_whole():
    v = verifier().verify("Here is what it says:\nBlack holes trap light [1].", SOURCES)
    assert [c.verdict for c in v.checks] == [Verdict.SKIPPED, Verdict.SUPPORTED]
    assert v.status == AnswerStatus.SUPPORTED
    v = verifier().verify("Yes [1].", SOURCES)
    assert len(v.checks) == 1 and v.checks[0].claim.citations == [1]
    assert v.status == AnswerStatus.UNSUPPORTED  # "Yes" alone isn't stated by any passage


# --- Premises ---------------------------------------------------------------------------------


def test_premises_are_sentence_windows_with_an_optional_title():
    passage = "One a. Two b. Three c. Four d."
    assert verifier(premise_window=0).premises(passage) == [passage]
    assert verifier(premise_window=3).premises(passage) == ["One a. Two b. Three c.", "Two b. Three c. Four d."]
    assert verifier(premise_window=5).premises(passage) == [passage]  # shorter than one window
    assert verifier(premise_window=2, title_prefix=True).premises("A x. B y.", "Guide") == ["Guide: A x. B y."]


def test_the_best_window_counts():
    class OnlyLastWindow:
        def probabilities(self, pairs):
            return np.array([[0.95, 0.04, 0.01] if "Four" in p else [0.05, 0.9, 0.05] for p, _ in pairs],
                            dtype=np.float32)

    v = verifier(OnlyLastWindow(), premise_window=2).verify("Four is here [1].", ["One. Two. Three. Four."])
    assert v.checks[0].verdict == Verdict.SUPPORTED


# --- Failures ---------------------------------------------------------------------------------


def test_model_failure_marks_the_answer_unverified():
    v = verifier(FakeNli(fail=True)).verify("Black holes trap light [1].", SOURCES)
    assert v.status == AnswerStatus.UNVERIFIED
    assert "couldn't be loaded" in v.model_error
    assert v.checks[0].verdict == Verdict.UNCHECKED


def test_model_failure_still_rejects_fabricated_codes():
    v = verifier(FakeNli(fail=True)).verify("Black holes trap light [1]. It is E-999 [1].", SOURCES)
    assert v.status == AnswerStatus.UNSUPPORTED  # the exact check needs no model


def test_no_model_configured_is_unverified():
    v = AnswerVerifier(None, entailment_threshold=0.9, contradiction_threshold=0.9).verify(
        "Black holes trap light [1].", SOURCES)
    assert v.status == AnswerStatus.UNVERIFIED


class _Config:
    def __init__(self, id2label):
        self.id2label = id2label


class _Model:
    def __init__(self, logits, id2label):
        self.logits = np.asarray(logits, dtype=np.float32)
        self.model = type("M", (), {"config": _Config(id2label)})()

    def predict(self, pairs, **kwargs):
        return self.logits


def nli_with(logits, id2label) -> NliModel:
    nli = NliModel("fake")
    nli._model = _Model(logits, id2label)
    return nli


def test_label_order_is_read_from_the_model_config():
    labels = {0: "contradiction", 1: "entailment", 2: "neutral"}  # this checkpoint's order
    probs = nli_with([[0.0, 5.0, 0.0]], labels).probabilities([("p", "h")])
    assert probs.shape == (1, 3) and int(np.argmax(probs[0])) == 0  # column 0 = entailment
    assert probs.sum() == pytest.approx(1.0)


def test_unexpected_model_output_is_a_verifier_error():
    labels = {0: "contradiction", 1: "entailment", 2: "neutral"}
    with pytest.raises(VerifierError, match="unexpected"):
        nli_with([[0.0, 1.0, 0.0]], labels).probabilities([("p", "h"), ("p", "h")])  # 1 row for 2 pairs
    with pytest.raises(VerifierError, match="unexpected"):
        nli_with([[0.0, np.nan, 0.0]], labels).probabilities([("p", "h")])
    with pytest.raises(VerifierError, match="not a 3-label NLI model"):
        nli_with([[1.0]], {0: "relevance"}).probabilities([("p", "h")])


def test_load_failure_becomes_a_verifier_error(monkeypatch):
    import sentence_transformers

    def broken(*args, **kwargs):
        raise OSError("no internet")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", broken)
    nli = NliModel("some/missing-model")
    with pytest.raises(VerifierError, match="couldn't be loaded") as info:
        nli.probabilities([("p", "h")])
    assert info.value.status_code == 503 and not nli.loaded


def test_empty_input_skips_the_model():
    assert NliModel("never-loaded").probabilities([]).shape == (0, 3)


# --- Real model -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_verifier() -> AnswerVerifier:
    s = Settings()
    nli = NliModel(s.verifier_model)
    try:
        nli.load()
    except VerifierError as exc:
        pytest.skip(exc.message)
    return AnswerVerifier(nli, entailment_threshold=s.verify_entailment_threshold,
                          contradiction_threshold=s.verify_contradiction_threshold,
                          premise_window=s.verifier_premise_window, title_prefix=s.verifier_title_prefix)


E271 = ("Error E-217. Error E-217 means the DHCP address pool is exhausted, so new devices cannot get "
        "an IP address.\n\nError E-271. Error E-271 means the upstream DNS server did not answer in "
        "time, so websites fail to load even though the connection is up.")


def test_real_model_accepts_a_stated_claim(real_verifier):
    v = real_verifier.verify("Error E-271 means the upstream DNS server did not answer in time [1].", [E271],
                             document_title="Router Handbook")
    assert v.status == AnswerStatus.SUPPORTED


def test_real_model_rejects_swapped_meaning_and_absence_claims(real_verifier):
    swapped = real_verifier.verify("Error E-271 means the DHCP address pool is exhausted [1].", [E271])
    assert swapped.status in (AnswerStatus.CONTRADICTED, AnswerStatus.UNSUPPORTED)
    absence = real_verifier.verify("The router does not support Wi-Fi 7 [1].", [E271])
    assert absence.status == AnswerStatus.UNSUPPORTED
