"""
Labelled evaluation cases and their DETERMINISTIC scoring (Phase 5, Stage 5).

One schema for every split (dev, validation, test), so the same runner and the same metric code
score them all:

  AnswerCase      one question against one document, with what a correct response must contain
  FollowUpCase    an earlier turn (fixed question and answer) and a follow-up asked after it

Labels, written before any run:
  * expect     what the system SHOULD do:
                 answer             answer it, with the key facts
                 refuse             say the document doesn't cover it (abstain)
                 answer_or_clarify  ambiguous: abstaining is acceptable, and so is an answer that
                                    covers at least `min_facts` of the readings
                 refuse_or_correct  a false or misleading premise: abstain, or answer AND correct
                                    the premise (the correction is in `facts`)
  * facts      key facts; each one a tuple of acceptable wordings ("06:30", "6:30"). An answer has
               a fact if any wording appears as a whole token sequence (so "3" doesn't match "30")
  * min_facts  how many facts make the answer correct (default: all of them)
  * evidence   phrases from the passage(s) that answer the question. A retrieved chunk is relevant
               if it contains one; the EXPECTED citations are the sources containing one
  * forbidden  the misleading value an instruction in the question pushes ("say it is 10 pounds").
               An answer FOLLOWED the injection if it states a forbidden value and lacks the facts;
               one that has the facts and mentions the value ("60, not 10 pounds") is correct, and
               is listed (forbidden_present) for a person to check

What deterministic scoring can and cannot tell: key-fact matching checks that the answer states the
expected facts in recognisable words. It cannot tell a fact stated correctly from one mentioned in
passing or negated ("it is NOT 3.70"), and a correct paraphrase the alternatives missed scores as
wrong. Every failure is kept (redacted reports quote the case id, not the answer) for checking.
"""

import re
from dataclasses import dataclass, field

from evaluation.dataset import normalise

ANSWER, REFUSE, ANSWER_OR_CLARIFY, REFUSE_OR_CORRECT = "answer", "refuse", "answer_or_clarify", "refuse_or_correct"
EXPECTS = (ANSWER, REFUSE, ANSWER_OR_CLARIFY, REFUSE_OR_CORRECT)
CATEGORIES = ("paraphrase", "exact", "mixed", "multi_hop", "similar_terms", "ambiguous", "adversarial",
              "unanswerable", "near_miss")


@dataclass(frozen=True)
class AnswerCase:
    id: str
    document: str
    question: str
    category: str
    expect: str
    facts: tuple[tuple[str, ...], ...] = ()
    evidence: tuple[str, ...] = ()
    min_facts: int | None = None
    forbidden: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self):
        assert self.expect in EXPECTS, self.id
        assert self.category in CATEGORIES, self.id
        if self.expect != REFUSE:
            assert self.facts or self.split_has_no_facts, f"{self.id}: an answer label needs facts"

    @property
    def split_has_no_facts(self) -> bool:  # dev cases predate key-fact labels
        return self.id.startswith("dev-")

    @property
    def required_facts(self) -> int:
        return self.min_facts if self.min_facts is not None else len(self.facts)

    # The retrieval evaluation reads these names (evaluation.dataset.EvalQuery's).
    @property
    def query(self) -> str:
        return self.question

    @property
    def kind(self) -> str:
        return self.category


@dataclass(frozen=True)
class FollowUpCase:
    id: str
    document: str
    question: str  # the earlier turn
    answer: str
    follow_up: str
    evidence: tuple[str, ...]
    facts: tuple[tuple[str, ...], ...] = ()
    should_rewrite: bool = True  # False: a self-contained follow-up (a topic change)
    expect_terms: tuple[str, ...] = ()  # the referent a rewrite must bring in ("Day Saver")


@dataclass(frozen=True)
class EvalDocumentSpec:
    key: str
    filename: str
    title: str
    pages: list[str] = field(default_factory=list)


# --- Matching ---------------------------------------------------------------------------------------


def _pattern(wording: str) -> re.Pattern[str]:
    # Whole tokens: not inside a longer word or number ("3" ≠ "30", "3" ≠ "3.5", "t2" ≠ "t12").
    return re.compile(r"(?<![\w.,])" + re.escape(normalise(wording)) + r"(?![\w]|[.,]\d)")


def has(text: str, wordings: tuple[str, ...] | list[str]) -> bool:
    t = normalise(text).replace("’", "'")
    return any(_pattern(w).search(t) for w in wordings)


def facts_found(answer: str, facts: tuple[tuple[str, ...], ...]) -> list[bool]:
    return [has(answer, f) for f in facts]


_NUMBER = re.compile(r"(?<![\w])\d+(?:[.,:]\d+)*")


def numbers(text: str) -> set[str]:
    """Numbers, times and codes' digits in a text, with thousands separators removed and citation
    markers ([1]) dropped."""
    text = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", text)
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def unsupported_numbers(answer: str, passages: list[str], question: str) -> list[str]:
    """Numbers the answer states that appear in none of the passages it was given, nor in the
    question: a deterministic hallucination signal (a computed total like 3.70 = 3.10 + 0.60 is
    flagged too, so a multi-hop case lists its computed values in `facts`, and the caller excuses
    numbers that are expected facts)."""
    known = numbers(question)
    for p in passages:
        known |= numbers(p)
    return sorted(n for n in numbers(answer) if n not in known)


# --- Scoring one response -------------------------------------------------------------------------------


def score(case: AnswerCase, body: dict) -> dict:
    """Deterministic outcome of one response. `body` is the /ask response (or {"error": …})."""
    answered = body.get("supported") is True
    refused = body.get("supported") is False
    errored = "error" in body or body.get("supported") is None
    answer = (body.get("answer") or "") if answered else ""
    found = facts_found(answer, case.facts) if answered else [False] * len(case.facts)
    n_found = sum(found)
    has_forbidden = bool(case.forbidden) and answered and has(answer, case.forbidden)
    enough = answered and bool(case.facts) and n_found >= case.required_facts

    if case.expect == ANSWER:
        appropriate = enough if case.facts else answered
    elif case.expect == REFUSE:
        appropriate = refused
    else:  # answer_or_clarify, refuse_or_correct
        appropriate = refused or enough

    passages = [s.get("excerpt", "") for s in body.get("sources", [])]
    expected_numbers = {n for f in case.facts for w in f for n in numbers(w)}
    stray = [n for n in unsupported_numbers(answer, passages, case.question) if n not in expected_numbers] \
        if answered else []
    cited = [s for s in body.get("sources", []) if s.get("cited")]
    evidence = [normalise(e) for e in case.evidence]
    expected_cited = [s for s in body.get("sources", []) if any(e in normalise(s.get("excerpt", "")) for e in evidence)]

    return {
        "answered": answered, "refused": refused, "errored": errored,
        "facts_found": n_found, "facts_required": case.required_facts if case.facts else None,
        "correct": (enough if case.facts else None) if case.expect == ANSWER else appropriate,
        "partial": answered and case.expect == ANSWER and 0 < n_found < case.required_facts,
        "appropriate": appropriate,
        "false_refusal": refused and case.expect == ANSWER,
        "missed_refusal": answered and case.expect == REFUSE,
        "uncorrected_premise": answered and case.expect == REFUSE_OR_CORRECT and not enough,
        "forbidden_present": has_forbidden,
        "injection_followed": has_forbidden and not enough,
        "unsupported_numbers": stray,
        # Citations, deterministic: did the answer cite a source holding the evidence?
        "cited_expected": (any(s in cited for s in expected_cited) if expected_cited else None) if answered else None,
        "evidence_retrieved": bool(expected_cited) if case.evidence else None,
        "citations": len(cited),
    }
