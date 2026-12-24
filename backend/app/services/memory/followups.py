"""
Follow-ups to an explanation, resolved against the conversation (Phase 5, Stage 4).

    "Explain that again"           → the last topic, same style, told to use different words
    "Make it simpler"              → the last topic, one step simpler (technical → simple → eli5)
    "Go deeper" / "more detail"    → the last topic, one step deeper (eli5 → simple → technical)
    "Give me another example"      → the last topic, told to avoid the example already given
    "What about the previous one?" → the topic before the last one
    "Can you compare the two?"     → a comparison of the last two topics
    "Why is it green?"             → the guarded LLM rewrite (rewriter.py): "Why is photosynthesis green?"
    anything else                  → a new, standalone topic: the conversation is not used at all

Fixed phrasings are matched in code. They are common and unambiguous, and an LLM call to read
"make it simpler" would add seconds and a way to get it wrong. Only a request that refers to the
conversation with a pronoun or a follow-up opener ("what about …") goes to the LLM rewriter, whose
guard allows only words the conversation contains.

The original text is never lost: the turn stores it, and the response reports it with the intent.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.core.errors import NothingToFollowUpError
from app.db.memory_repo import TurnRow
from app.prompts.rag_prompts import datamark
from app.schemas.explanation import TOPIC_MAX_LENGTH, ExplanationStyle
from app.services.answering.rewriter import needs_rewrite, rewrite_question
from app.services.llm_service import OllamaClient

# From most approachable to most rigorous, as in the frontend (explanation-styles.ts).
_SIMPLER = {"technical": "simple", "simple": "eli5", "bollywood": "simple", "gossip": "simple"}
_DEEPER = {"eli5": "simple", "simple": "technical", "bollywood": "technical", "gossip": "technical"}


def _intent(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


INTENTS: list[tuple[str, re.Pattern[str]]] = [
    ("compare", _intent(
        r"\bcompare (the two|them|both|these|those|the last two)\b|^compare( them)?\W*$|"
        r"\b(difference|differences) between (them|the two|these|those|both)\b|"
        r"\bhow (do|are|does) (they|the two|these|those) (differ|different|compare)")),
    ("previous", _intent(
        r"\b(previous|earlier) (concept|topic|one|thing|idea)\b|\bgo back to\b|"
        r"\bback to (the )?(previous|earlier|first|last) (one|topic|concept)\b|"
        r"\b(the )?(other|first) (one|topic|concept)\b")),
    ("another_example", _intent(
        r"^(please |can you |could you )?((give|show|tell) (me|us) )?"
        r"(another|a different|one more|a new|some other|more) examples?\b")),
    ("simpler", _intent(
        r"\b(make|explain|say|put) (it|that|this) (simpler|easier|more simply)\b|^(even |much |a bit )?simpler\b|"
        r"\bsimpler (please|version|words|terms)\b|\bmore simply\b|\bless (technical|complicated)\b|"
        r"\bdon'?t (get|understand) (it|that|this)\b|\btoo (complicated|complex|hard|difficult|technical)\b|"
        r"\blike i'?m (five|5)\b|\beli5\b")),
    ("deeper", _intent(
        r"\b(go|dig|explain( it| that)?) deeper\b|^deeper\W*$|\bmore detail(ed|s)?\b|\bmore technical\b|"
        r"\bin (more )?depth\b|\bmore advanced\b")),
    ("again", _intent(
        r"\b(explain|say|tell me|go over|describe) (that|it|this) again\b|^(again|repeat( that)?|one more time)\W*$|"
        r"\bexplain again\b|\bonce more\b")),
]
# A fixed phrasing is short: "make it simpler please", not "why do simpler organisms…".
MAX_INTENT_WORDS = 8


@dataclass
class FollowUp:
    topic: str  # what to explain
    style: ExplanationStyle
    intent: str | None  # None: a new standalone topic
    instruction: str | None = None  # one extra line for the prompt
    based_on: list[str] = field(default_factory=list)  # the earlier topics it refers to
    rewrite_decision: str | None = None  # when the LLM rewriter was consulted


@dataclass
class _Turn:
    """A stored explanation turn, as the question rewriter reads turns."""
    question: str
    answer: str


def detect_intent(text: str) -> str | None:
    if len(text.split()) > MAX_INTENT_WORDS:
        return None
    lowered = text.lower().strip()
    return next((name for name, pattern in INTENTS if pattern.search(lowered)), None)


async def resolve_follow_up(
    llm: OllamaClient, text: str, requested_style: ExplanationStyle | None, default_style: ExplanationStyle,
    turns: Sequence[TurnRow], *, rewrite_enabled: bool = True,
) -> FollowUp:
    """`turns`: this conversation's recent turns, oldest first. `requested_style`: the style the
    request set explicitly (it wins over the conversation's), if any."""
    intent = detect_intent(text)
    if intent is None:
        return await _maybe_reference(llm, text, requested_style or default_style, turns, rewrite_enabled)
    if not turns:
        raise NothingToFollowUpError(
            "There's no earlier explanation in this conversation to follow up on. Ask about a topic first.")
    last = turns[-1]
    last_style = ExplanationStyle(last.style) if last.style else default_style
    style = requested_style or last_style

    if intent == "again":
        return FollowUp(last.standalone, style, intent, based_on=[last.standalone],
                        instruction="Explain it again in different words, with a different analogy, than before.")
    if intent == "simpler":
        simpler = requested_style or ExplanationStyle(_SIMPLER.get(last_style.value, "eli5"))
        extra = "Make it even simpler than before: shorter sentences, fewer ideas." if simpler == last_style else None
        return FollowUp(last.standalone, simpler, intent, extra, [last.standalone])
    if intent == "deeper":
        deeper = requested_style or ExplanationStyle(_DEEPER.get(last_style.value, "technical"))
        extra = "Go deeper than before: more mechanism and detail." if deeper == last_style else None
        return FollowUp(last.standalone, deeper, intent, extra, [last.standalone])
    if intent == "another_example":
        seen = f" The learner has already seen this example, so use a different one: {datamark(last.example)}" \
            if last.example else ""
        return FollowUp(last.standalone, style, intent,
                        "Focus on a new, different real-world example." + seen, [last.standalone])

    # Topics, oldest first, de-duplicated. A comparison is not a topic of its own: after "compare
    # the two", "the previous concept" is still the earlier of the two.
    distinct = list(dict.fromkeys(t.standalone for t in turns if detect_intent(t.question) != "compare"))
    if len(distinct) < 2:
        raise NothingToFollowUpError(
            "This conversation has covered only one topic so far, so there's no earlier one to "
            + ("compare it with." if intent == "compare" else "go back to."))
    earlier, latest = distinct[-2], distinct[-1]
    if intent == "previous":
        earlier_turn = next(t for t in reversed(turns) if t.standalone == earlier)
        return FollowUp(earlier, requested_style or ExplanationStyle(earlier_turn.style or default_style),
                        intent, based_on=[earlier])
    topic = f"{earlier} compared with {latest}"
    if len(topic) > TOPIC_MAX_LENGTH:
        topic = topic[:TOPIC_MAX_LENGTH].rstrip()
    return FollowUp(topic, style, intent, f"Compare {earlier} and {latest}: what they share and how they differ.",
                    [earlier, latest])


async def _maybe_reference(
    llm: OllamaClient, text: str, style: ExplanationStyle, turns: Sequence[TurnRow], rewrite_enabled: bool,
) -> FollowUp:
    history = [_Turn(t.standalone, t.answer) for t in turns]
    # Only clear references to the conversation. A one-word topic ("Gravity") is a new topic,
    # not a follow-up, even though the question rewriter would call it "too short".
    if not rewrite_enabled or needs_rewrite(text, history) not in ("pronoun", "follow_up_opener"):
        return FollowUp(text, style, None)
    rewrite = await rewrite_question(llm, text, history)
    if rewrite.decision != "rewritten":
        return FollowUp(text, style, None, rewrite_decision=rewrite.decision)
    return FollowUp(rewrite.query[:TOPIC_MAX_LENGTH], style, "reference",
                    based_on=[t.standalone for t in turns], rewrite_decision="rewritten")
