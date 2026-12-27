"""
Deterministic checks on model outputs (Phase 5, Stage 6). Shared by the dataset builder (a teacher
output becomes a training target only if it passes) and the evaluation (the same checks, measured on
every model). No model is involved here: every result can be recomputed from the text alone.

What these checks can and cannot tell: they measure FORM (valid JSON, field counts, sentence
length, readability, distinct options, citation format, abstention wording). They do not measure
whether an explanation is correct or good to read; that needs a person or a model judge, and the
evaluation keeps those numbers separate (training/evaluation/README section in the Stage 6 doc).
"""

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.schemas.explanation import ExplanationDraft
from app.schemas.quiz import QUIZ_MAX_QUESTIONS, QUIZ_MIN_QUESTIONS, QuizDraft

# --- Text measures ------------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(])")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_VOWEL_GROUPS = re.compile(r"[aeiouy]+")
# Three or more tokens joined by ^ with no spaces: the signature of datamarked text, not of maths.
DATAMARKED = re.compile(r"[^\s^]+\^[^\s^]+\^[^\s^]+")
MARKDOWN = re.compile(r"\*\*|__|^#{1,6}\s|```|^\s*[-*•]\s|^\s*\d+\.\s", re.M)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if _WORD.search(s)]


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def syllables(word: str) -> int:
    """A standard heuristic (vowel groups, silent final e): good enough to compare texts, not exact."""
    w = word.lower()
    if len(w) <= 3:
        return 1
    if w.endswith("e") and not w.endswith(("le", "ee")):
        w = w[:-1]
    return max(1, len(_VOWEL_GROUPS.findall(w)))


def fk_grade(text: str) -> float:
    """Flesch–Kincaid grade level: 0.39·words/sentence + 11.8·syllables/word − 15.59."""
    sents, ws = sentences(text), words(text)
    if not sents or not ws:
        return 0.0
    return 0.39 * len(ws) / len(sents) + 11.8 * sum(syllables(w) for w in ws) / len(ws) - 15.59


def jaccard(a: str, b: str) -> float:
    ta, tb = {w.lower() for w in words(a)}, {w.lower() for w in words(b)}
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def mentions_any(text: str, keywords: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(re.search(r"\b" + re.escape(k.lower()), low) for k in keywords)


# --- JSON parsing -------------------------------------------------------------------------------


def parse_json(raw: str) -> dict | None:
    """Strict: the whole reply must be one JSON object (what production requires). Code fences or
    text around the JSON count as invalid, because the app would reject them."""
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


# --- Explanations -------------------------------------------------------------------------------

ELI5_MAX_MEAN_WORDS = 12.0  # the ELI5 style rule: "short sentences of about 12 words or fewer"
ELI5_MAX_SENTENCE_WORDS = 18
TITLE_MAX_WORDS = 9  # "under 10 words"


def explanation_text(d: dict) -> str:
    parts = [d.get("summary", ""), *d.get("explanation", []), d.get("analogy", ""), d.get("example", "")]
    return " ".join(p for p in parts if isinstance(p, str))


@dataclass
class ExplanationCheck:
    json_valid: bool = False
    schema_valid: bool = False
    failures: list[str] = field(default_factory=list)
    measures: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.schema_valid and not self.failures


def check_explanation(raw: str, style: str, senses: tuple[tuple[str, ...], ...] = ()) -> ExplanationCheck:
    """Every rule the production prompt states that can be checked without a judge."""
    out = ExplanationCheck()
    data = parse_json(raw)
    out.json_valid = data is not None
    if data is None:
        out.failures.append("invalid_json")
        return out
    try:
        draft = ExplanationDraft.model_validate(data)
    except ValidationError:
        out.failures.append("schema")
        return out
    out.schema_valid = True
    d = draft.model_dump()
    text = explanation_text(d)
    all_strings = [d["title"], d["summary"], *d["explanation"], d["analogy"], d["example"],
                   *d["key_takeaways"], *d["follow_up_questions"]]
    sents = sentences(text)
    lengths = [len(words(s)) for s in sents]
    out.measures = {
        "fk_grade": round(fk_grade(text), 2),
        "mean_sentence_words": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
        "max_sentence_words": max(lengths, default=0),
        "words": len(words(text)),
        "paragraphs": len(d["explanation"]),
        "takeaways": len(d["key_takeaways"]),
        "follow_ups": len(d["follow_up_questions"]),
        "title_words": len(words(d["title"])),
        "analogy_example_jaccard": round(jaccard(d["analogy"], d["example"]), 3),
    }
    if not 2 <= len(d["explanation"]) <= 4:
        out.failures.append("paragraph_count")
    if not 3 <= len(d["key_takeaways"]) <= 5:
        out.failures.append("takeaway_count")
    if len(d["follow_up_questions"]) != 3:
        out.failures.append("follow_up_count")
    if not all(q.rstrip().endswith("?") for q in d["follow_up_questions"]):
        out.failures.append("follow_up_not_question")
    if out.measures["title_words"] > TITLE_MAX_WORDS:
        out.failures.append("title_length")
    if out.measures["analogy_example_jaccard"] >= 0.5:
        out.failures.append("analogy_equals_example")
    if any(MARKDOWN.search(s) for s in all_strings):
        out.failures.append("markdown")
    # Datamarked text is words joined by ^ instead of spaces (rag_prompts.datamark); an explanation
    # can contain it only by copying a datamarked "previous example" from an another_example
    # follow-up. A lone ^ is maths notation (c^2, 2^x, g/cm^3) and is allowed. Stage 6 audit:
    # the earlier "any ^" rule rejected 10 valid maths attempts and dropped 3 examples.
    if any(DATAMARKED.search(s) for s in all_strings):
        out.failures.append("datamark_leak")
    if style == "eli5" and (out.measures["mean_sentence_words"] > ELI5_MAX_MEAN_WORDS
                            or out.measures["max_sentence_words"] > ELI5_MAX_SENTENCE_WORDS):
        out.failures.append("eli5_sentence_length")
    if senses:
        covered = sum(mentions_any(text + " " + d["title"], group) for group in senses)
        out.measures["senses_mentioned"] = covered
        if covered < 2:
            out.failures.append("ambiguity_not_acknowledged")
    return out


# --- Quizzes ------------------------------------------------------------------------------------

_ALL_NONE = re.compile(r"\b(all|none|both|neither) of (the )?(above|these|them)\b", re.I)


@dataclass
class QuizCheck:
    json_valid: bool = False
    schema_valid: bool = False
    failures: list[str] = field(default_factory=list)
    measures: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.schema_valid and not self.failures


def check_quiz(raw: str, count: int | None = None) -> QuizCheck:
    out = QuizCheck()
    data = parse_json(raw)
    out.json_valid = data is not None
    if data is None:
        out.failures.append("invalid_json")
        return out
    try:
        draft = QuizDraft.model_validate(data)
    except ValidationError:
        out.failures.append("schema")
        return out
    out.schema_valid = True
    qs = draft.questions
    expected = count or 5
    out.measures = {"questions": len(qs), "correct_index": [q.correct_index for q in qs]}
    if not QUIZ_MIN_QUESTIONS <= len(qs) <= QUIZ_MAX_QUESTIONS or len(qs) != expected:
        out.failures.append("question_count")
    if any(_ALL_NONE.search(o) for q in qs for o in q.options):
        out.failures.append("all_or_none_of_the_above")
    if not all(q.question.rstrip().endswith("?") or q.question.rstrip().endswith(":") for q in qs):
        out.failures.append("question_form")
    dupes = sum(1 for i, a in enumerate(qs) for b in qs[i + 1:] if jaccard(a.question, b.question) >= 0.8)
    if dupes:
        out.failures.append("duplicate_questions")
    # The correct option should not give itself away by being much longer than the others.
    giveaway = 0
    for q in qs:
        lengths = [len(o) for o in q.options]
        others = [n for i, n in enumerate(lengths) if i != q.correct_index]
        if lengths[q.correct_index] > 1.8 * max(others):
            giveaway += 1
    out.measures["longest_option_giveaways"] = giveaway
    if giveaway > len(qs) // 2:
        out.failures.append("correct_option_length_giveaway")
    return out


# --- Document answers ---------------------------------------------------------------------------

_CITATION = re.compile(r"\[(\d+)\]")


def citations(answer: str) -> list[int]:
    return [int(n) for n in _CITATION.findall(answer)]
