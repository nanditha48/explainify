"""
Answer verification: is each claim in a generated answer actually stated by its evidence?

Why a separate model and not the reranker or the LLM itself:
  * The reranker answers "is this passage ABOUT the question?". A passage about router resets is
    very relevant to "How do I reset my iPhone?", and that is exactly the failure we must catch.
    Relevance is not support.
  * Asking llama3.1 to grade its own answer reuses the judgement that just failed (correlated errors).
  * NLI (natural language inference) models are trained on exactly this question: given a premise
    (the passage) and a hypothesis (the claim), is the hypothesis ENTAILED, CONTRADICTED, or neither
    (NEUTRAL)? Those three labels map directly onto supported / contradicted / unsupported.

    premise:    "…hold the recessed RESET button on the back for twelve seconds…"
    hypothesis: "Hold the RESET button for five seconds."            → contradiction 0.99
    hypothesis: "The FR-200 does not support Wi-Fi 7."               → neutral 0.92
    (measured with cross-encoder/nli-deberta-v3-xsmall, see experiments/05_answer_verification.py)

Per claim:
  1. Deterministic: a number or code the evidence doesn't contain → UNSUPPORTED (fabricated).
  2. NLI against each cited passage (and all cited passages joined, for claims that combine
     sources): entailment ≥ threshold → SUPPORTED; else contradiction ≥ threshold → CONTRADICTED;
     else UNSUPPORTED. Thresholds are calibrated on validation data
     (python -m evaluation.verifier_calibration), never on the test set.
Whole answer: all claims supported → SUPPORTED; none → UNSUPPORTED (or CONTRADICTED if any claim
is contradicted); some → PARTIAL.

What verification can't do: it checks that the answer is backed by the passages it was given, not
that the passages answer the question that was asked (see coverage.py), and not whether the
document itself is right.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from app.core.errors import VerifierError
from app.services.answering.claims import (
    Claim,
    fabricated_codes,
    sentence_split,
    split_claims,
    strip_citations,
)
from app.services.answering.normalise import mismatched_quantities, normalise_surface
from app.services.cross_encoder import LazyCrossEncoder

ENTAILMENT, NEUTRAL, CONTRADICTION = "entailment", "neutral", "contradiction"

# Fragment expansion (verifier remediation). A terse answer ("21 days") states nothing on its own:
# NLI has no subject or predicate to compare with the passage, so it scores near zero even when it
# is exactly right. Joined with the question it answers, it becomes a checkable statement. This is
# a fixed template, no LLM call; chosen on the DEV challenge set (evaluation/verifier_challenge_set.py).
FRAGMENT_MAX_WORDS = 4
FRAGMENT_TEMPLATE = "{question} {fragment}"


def is_fragment(text: str, max_words: int = FRAGMENT_MAX_WORDS) -> bool:
    return len(text.split()) <= max_words


def expand_fragment(fragment: str, question: str, template: str = FRAGMENT_TEMPLATE) -> str:
    """'21 days' + 'How long can books be borrowed for?' → 'How long can books be borrowed for? 21 days'.
    Only the hypothesis the NLI model sees changes; the exact-number check uses the fragment."""
    question = " ".join(question.split())
    if not question:
        return fragment
    if not question.endswith(("?", ".", "!")):
        question += "?"
    return template.format(question=question, fragment=fragment.strip())


class NliModel(LazyCrossEncoder):
    """A local NLI cross-encoder. Returns [entailment, neutral, contradiction] probabilities."""

    error_class = VerifierError
    description = "verification"
    download_size = "~280 MB"

    def probabilities(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """(premise, hypothesis) pairs → array of shape (n, 3): entailment, neutral, contradiction."""
        if not pairs:
            return np.empty((0, 3), dtype=np.float32)
        logits = self._predict(pairs)
        # Each NLI checkpoint orders its labels differently: read the order from the model config.
        id2label = {i: str(label).lower() for i, label in self._model.model.config.id2label.items()}
        try:
            order = [next(i for i, label in id2label.items() if label.startswith(name))
                     for name in (ENTAILMENT, NEUTRAL, CONTRADICTION)]
        except StopIteration as exc:
            raise VerifierError(f"'{self.model_name}' is not a 3-label NLI model.") from exc
        if logits.shape != (len(pairs), len(id2label)) or not np.all(np.isfinite(logits)):
            raise VerifierError("The verification model returned unexpected scores.")
        logits = logits[:, order]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))  # softmax, numerically stable
        return exp / exp.sum(axis=1, keepdims=True)


class Verdict(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    SKIPPED = "skipped"  # not a checkable statement ("Here are the steps:")
    UNCHECKED = "unchecked"  # the NLI model was unavailable and the deterministic checks passed


class AnswerStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    UNVERIFIED = "unverified"  # the NLI model was unavailable: only the deterministic checks ran


@dataclass
class ClaimCheck:
    claim: Claim
    evidence: list[int]  # source numbers used as the premise
    # Where the premise came from, most specific first:
    #   cited             the claim's own [n] citations
    #   answer_citations  the claim had none: every [n] cited elsewhere in the answer
    #   listed            the answer had no [n] at all: the sources the model listed as used
    #   all_sources       the answer credits no source at all
    evidence_from: str
    verdict: Verdict = Verdict.UNCHECKED
    entailment: float | None = None
    neutral: float | None = None
    contradiction: float | None = None
    fabricated: list[str] = field(default_factory=list)


@dataclass
class Verification:
    status: AnswerStatus
    checks: list[ClaimCheck]
    model_error: str | None = None
    elapsed_ms: float = 0.0

    def claims(self, *verdicts: Verdict) -> list[ClaimCheck]:
        return [c for c in self.checks if c.verdict in verdicts]

    @property
    def problems(self) -> list[ClaimCheck]:
        return self.claims(Verdict.UNSUPPORTED, Verdict.CONTRADICTED)


class AnswerVerifier:
    """
    premise_window: NLI models are trained on short premises (one or two sentences). A retrieved
    chunk holds several facts, and scoring a claim against the whole chunk dilutes the entailment
    signal (measured: 0.99 against the E-271 paragraph alone, 0.22 against its 4-error chunk). So
    each passage is cut into sliding windows of `premise_window` sentences and the best-supporting
    window counts (the SummaC "zero-shot" approach). 0 = whole passages.
    title_prefix: prepend the document title to each premise, so a claim naming the product
    ("The FR-200 …") isn't judged unsupported only because the chunk says "the router".
    Both choices were made on the DEV split of evaluation/verification_set.py.
    normalise: rewrite currencies, units, ranges and thousands separators into one canonical form on
    both sides of each NLI pair (normalise.py), so "£2.40" and "2.40 pounds" look alike to the model;
    and reject a claim that gives a number a different unit or currency than its evidence does
    ("42 miles" for "42 kilometres"), which the NLI model barely notices.
    expand_fragments: judge a claim of at most FRAGMENT_MAX_WORDS words together with the question it
    answers (needs `question` in verify()). Both are off by default; see the verifier remediation
    report (docs/phase5-verifier-remediation.md) for what each was measured to do.
    """

    def __init__(self, nli: NliModel | None, *, entailment_threshold: float, contradiction_threshold: float,
                 premise_window: int = 2, title_prefix: bool = True, max_premise_chars: int = 2400,
                 normalise: bool = False, expand_fragments: bool = False,
                 fragment_template: str = FRAGMENT_TEMPLATE, fragment_max_words: int = FRAGMENT_MAX_WORDS,
                 multi_window: bool = False):
        self._nli = nli
        self.normalise = normalise
        self.expand_fragments = expand_fragments
        self.fragment_template = fragment_template
        self.fragment_max_words = fragment_max_words
        # EXPERIMENTAL (not in the approved remediation; off unless set): also score every smaller
        # window (1 … premise_window sentences) and keep the best, so a one-sentence fact isn't
        # diluted by the unrelated sentences around it (measured: 0.96 alone, 0.27 in its window).
        self.multi_window = multi_window
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.premise_window = premise_window
        self.title_prefix = title_prefix
        self._max_premise_chars = max_premise_chars  # ~600 tokens; the model truncates at 512

    def verify(self, answer: str, sources: list[str], *, document_title: str = "",
               listed_sources: Sequence[int] = (), question: str = "") -> Verification:
        """
        `sources[i]` is the text of source number i+1. `document_title` (title or file name) also
        counts as evidence for names and codes. `listed_sources`: the source numbers the model said
        it used (its cited_sources), the evidence for sentences when the answer has no inline [n]
        (llama3.1 often lists sources without writing [n]). `question`: the question the answer
        responds to (used only to expand fragments, when enabled). Blocking (runs the model): call it
        in a thread.
        """
        started = time.perf_counter()
        claims = split_claims(answer)
        checkable = [c for c in claims if not c.skip_reason]
        if not checkable and answer.strip():
            # "Yes [1]." alone: nothing passes the claim filter, so the answer is checked as a whole.
            # (A bare "Yes" is rarely entailed by a passage: such answers fail and get a retry that
            # asks for complete sentences.)
            claims = [Claim(text=strip_citations(answer), raw=answer.strip(),
                            citations=[n for c in claims for n in c.citations])]

        listed = [n for n in dict.fromkeys(listed_sources) if 1 <= n <= len(sources)]
        checks = [self._evidence_for(c, claims, len(sources), listed) for c in claims]
        to_score = []
        for check in checks:
            if check.claim.skip_reason:
                check.verdict = Verdict.SKIPPED
                continue
            premise = "\n".join([document_title, *(sources[n - 1] for n in check.evidence)])
            # With normalisation on, the exact check also compares canonical forms: "10:00-16:00"
            # is the range "10:00 to 16:00", not one unknown code.
            check.fabricated = fabricated_codes(self._surface(check.claim.text), self._surface(premise))
            if self.normalise and not check.fabricated:
                # With normalisation on, a number must also keep its unit or currency: "42 miles"
                # for "42 kilometres" is as wrong as a missing number (normalise.py).
                check.fabricated = mismatched_quantities(check.claim.text, premise)
            if check.fabricated:
                check.verdict = Verdict.UNSUPPORTED
            else:
                to_score.append(check)

        model_error = None
        if to_score and self._nli is not None:
            try:
                self._score(to_score, sources, document_title, question)
            except VerifierError as exc:
                model_error = exc.message
        elif to_score:
            model_error = "No verification model is configured."

        status = self._status(checks, model_error)
        return Verification(status, checks, model_error, round((time.perf_counter() - started) * 1000, 2))

    def _evidence_for(self, claim: Claim, claims: list[Claim], n_sources: int, listed: list[int]) -> ClaimCheck:
        valid = [n for n in dict.fromkeys(claim.citations) if 1 <= n <= n_sources]
        if valid:
            return ClaimCheck(claim, valid, "cited")
        # A sentence without its own citation is checked against everything the answer cites
        # (models often cite once per paragraph), then against the sources the model listed, and
        # only if the answer credits no source at all, against every source.
        cited = [n for c in claims for n in c.citations if 1 <= n <= n_sources]
        if cited:
            return ClaimCheck(claim, list(dict.fromkeys(cited)), "answer_citations")
        if listed:
            return ClaimCheck(claim, listed, "listed")
        return ClaimCheck(claim, list(range(1, n_sources + 1)), "all_sources")

    def premises(self, passage: str, title: str = "") -> list[str]:
        if self.premise_window <= 0:
            pieces = [passage]
        else:
            sentences = [s for line in passage.splitlines() for s in sentence_split(line) if s.strip()]
            sizes = range(1, self.premise_window + 1) if self.multi_window else [self.premise_window]
            pieces = []
            for w in sizes:
                for piece in ([passage] if len(sentences) <= w else [
                        " ".join(sentences[i:i + w]) for i in range(len(sentences) - w + 1)]):
                    if piece not in pieces:
                        pieces.append(piece)
        prefix = f"{title.strip()}: " if self.title_prefix and title.strip() else ""
        return [self._surface(prefix + piece)[: self._max_premise_chars] for piece in pieces]

    def _surface(self, text: str) -> str:
        return normalise_surface(text) if self.normalise else text

    def hypothesis(self, claim: str, question: str = "") -> str:
        """What the NLI model is asked to find entailed: the claim, expanded and normalised if enabled."""
        if self.expand_fragments and question.strip() and is_fragment(claim, self.fragment_max_words):
            claim = expand_fragment(claim, question, self.fragment_template)
        return self._surface(claim)

    def _score(self, checks: list[ClaimCheck], sources: list[str], title: str, question: str = "") -> None:
        pairs: list[tuple[str, str]] = []
        owners: list[tuple[int, bool]] = []  # (which check, premise comes from a single passage?)
        for i, check in enumerate(checks):
            hypothesis = self.hypothesis(check.claim.text, question)
            for n in check.evidence:
                for premise in self.premises(sources[n - 1], title):
                    pairs.append((premise, hypothesis))
                    owners.append((i, True))
            if len(check.evidence) > 1:  # claims that combine facts from several sources
                joined = "\n".join(sources[n - 1] for n in check.evidence)
                prefix = f"{title.strip()}: " if self.title_prefix and title.strip() else ""
                pairs.append((self._surface(prefix + joined)[: self._max_premise_chars], hypothesis))
                owners.append((i, False))
        probs = self._nli.probabilities(pairs)  # type: ignore[union-attr]
        for i, check in enumerate(checks):
            rows = [(probs[j], single) for j, (owner, single) in enumerate(owners) if owner == i]
            best = max(rows, key=lambda r: r[0][0])[0]  # the premise that best supports the claim
            # Contradiction only counts from single passages: joining passages can create
            # contradictions that no single source contains.
            contradiction = max(float(r[0][2]) for r in rows if r[1])
            check.entailment, check.neutral = round(float(best[0]), 4), round(float(best[1]), 4)
            check.contradiction = round(contradiction, 4)
            if check.entailment >= self.entailment_threshold:
                check.verdict = Verdict.SUPPORTED
            elif check.contradiction >= self.contradiction_threshold:
                check.verdict = Verdict.CONTRADICTED
            else:
                check.verdict = Verdict.UNSUPPORTED

    @staticmethod
    def _status(checks: list[ClaimCheck], model_error: str | None) -> AnswerStatus:
        verdicts = [c.verdict for c in checks if c.verdict != Verdict.SKIPPED]
        if not verdicts:
            return AnswerStatus.UNSUPPORTED
        bad = [v for v in verdicts if v in (Verdict.UNSUPPORTED, Verdict.CONTRADICTED)]
        good = [v for v in verdicts if v == Verdict.SUPPORTED]
        if model_error and not bad:
            return AnswerStatus.UNVERIFIED
        if not bad:
            return AnswerStatus.SUPPORTED
        if good:
            return AnswerStatus.PARTIAL
        return AnswerStatus.CONTRADICTED if Verdict.CONTRADICTED in bad else AnswerStatus.UNSUPPORTED
