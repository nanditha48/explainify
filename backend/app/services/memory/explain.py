"""
Explanations with memory (Phase 5, Stage 4).

    request ─► learner session (header)  ─► saved preferences, if memory is on   [soft: skipped on failure]
            ─► conversation (conversationId) ─► its recent turns                  [strict: 404/410/503]
            ─► resolve the follow-up ("make it simpler", "compare the two", "what about it?")
            ─► the existing explanation service, with a follow-up instruction and the relevant
               part of the learner profile as extra prompt lines
            ─► save the turn (the exact text typed, the topic it resolved to, the summary)
                                                                                  [soft: saved=false]

No session header and no conversationId: nothing here touches the database, and the request is
exactly the one Explainify always made. Explanations stay plain service code, not a graph: there
is one LLM call and no retry loop to orchestrate.
"""

import logging
import time

from app.core import tracing
from app.core.config import Settings
from app.core.errors import AppError, DatabaseUnavailableError, MemoryDisabledError, SessionNotFoundError
from app.core.observability import current_stats, emit
from app.db.memory_repo import ConversationRow, SessionRow
from app.schemas.explanation import ExplainRequest, Explanation, ExplanationStyle
from app.schemas.memory import ConversationRef, FollowUpInfo
from app.services.explanation_service import generate_explanation
from app.services.llm_service import OllamaClient
from app.services.memory.followups import FollowUp, resolve_follow_up
from app.services.memory.personalise import profile_lines
from app.services.memory.service import LearnerProfile, MemoryService, fingerprint

logger = logging.getLogger("explainify")

# Failures that mean "no personalisation this time", never a failed explanation.
_SOFT = (DatabaseUnavailableError, SessionNotFoundError, MemoryDisabledError)


async def soft_profile(memory: MemoryService, token: str | None) -> tuple[SessionRow | None, LearnerProfile | None]:
    """The session and its preferences, or (None, None) if there is no token, the server's
    memory is off, the token is unknown or expired, or the database is down."""
    if not token:
        return None, None
    with tracing.span("memory.preferences.read", code_ref=f"{__name__}:soft_profile") as read:
        try:
            session = await memory.require_session(token)
            profile = await memory.profile(session)
            read.annotate(**_profile_summary(profile))
            return session, profile
        except _SOFT as exc:
            logger.info("memory profile skipped reason=%s", exc.code)
            read.annotate(skipped=exc.code)
            return None, None
        except AppError as exc:  # e.g. the schema is out of date: still explain
            logger.warning("memory profile skipped reason=%s", exc.code)
            read.annotate(skipped=exc.code)
            return None, None


def _profile_summary(profile: LearnerProfile | None) -> dict:
    """Which preference CATEGORIES are saved, never their values."""
    if profile is None:
        return {"found": False}
    present = [kind for kind, v in (("style", profile.style), ("difficulty", profile.difficulty),
                                    ("studying", profile.studying), ("knowledge_gap", profile.knowledge_gaps),
                                    ("learning_preference", profile.learning_preferences)) if v]
    return {"found": True, "categories": present}


async def explain_with_memory(
    llm: OllamaClient, request: ExplainRequest, memory: MemoryService, settings: Settings,
    session_token: str | None,
) -> Explanation:
    started = time.perf_counter()
    conversation: ConversationRow | None = None
    if request.conversation_id is not None:
        # A conversation is checked strictly: its owner must be the session that sent it.
        with tracing.span("memory.conversation.open", code_ref="app.services.memory.service:MemoryService.open_conversation"):
            session = await memory.optional_session(session_token)
            conversation = await memory.open_conversation(request.conversation_id, session, kind="explain")
        profile = await _profile_or_none(memory, session)
    else:
        _, profile = await soft_profile(memory, session_token)

    # An explicit style always wins; otherwise the saved one; otherwise simple (as before).
    requested = request.style if "style" in request.model_fields_set else None
    default = profile.style if profile and profile.style else ExplanationStyle.SIMPLE

    if conversation is not None:
        with tracing.span("memory.turns.read", code_ref="app.services.memory.service:MemoryService.recent_turns") as read:
            turns = await memory.recent_turns(conversation)
            read.annotate(turns_loaded=len(turns))
        with tracing.span("follow_up.resolve", code_ref="app.services.memory.followups:resolve_follow_up") as resolved:
            follow = await resolve_follow_up(llm, request.topic, requested, default, turns,
                                             rewrite_enabled=settings.rewrite_enabled)
            resolved.annotate(intent=follow.intent or "new", based_on_turns=len(follow.based_on or []),
                              adds_instruction=follow.instruction is not None)
    else:
        follow = FollowUp(request.topic, requested or default, None)

    personal = profile_lines(profile, follow.topic)
    if profile is not None:
        tracing.mark("memory.personalisation", code_ref="app.services.memory.personalise:profile_lines",
                     prompt_lines_added=len(personal))
    source = ("request" if requested is not None else "follow_up" if follow.intent
              else "saved" if profile is not None and profile.style is not None else "default")
    # A saved style is a preference value: the trace says that one was used, not which.
    tracing.mark("style.selection", code_ref=f"{__name__}:explain_with_memory", source=source,
                 style=None if source == "saved" else follow.style.value)
    extra = ([follow.instruction] if follow.instruction else []) + personal
    explanation = await generate_explanation(
        llm, ExplainRequest(topic=follow.topic, style=follow.style), extra)

    saved_style_used = requested is None and profile is not None and profile.style is not None \
        and follow.intent is None
    explanation.personalised = bool(personal) or saved_style_used
    if conversation is not None:
        explanation.follow_up = FollowUpInfo(original=request.topic, intent=follow.intent, based_on=follow.based_on)
        explanation.conversation = await _save(memory, conversation, request.topic, follow, explanation)
    style_source = ("request" if requested is not None else "saved" if saved_style_used
                    else "follow_up" if follow.intent else "default")
    _log_explain(explanation, follow, conversation, profile is not None, style_source,
                 (time.perf_counter() - started) * 1000)
    return explanation


def _log_explain(explanation: Explanation, follow: FollowUp, conversation: ConversationRow | None,
                 has_profile: bool, style_source: str, ms: float) -> None:
    """One `explain` event: what memory decided, never the topic or the text."""
    stats = current_stats()
    emit(logger, "explain",
         style=explanation.style.value, style_source=style_source,
         intent=(follow.intent or "new") if conversation is not None else None,
         profile=has_profile, personalised=explanation.personalised,
         conversation=fingerprint(conversation.id) if conversation is not None else None,
         turns=explanation.conversation.turns if explanation.conversation else None,
         saved=explanation.conversation.saved if explanation.conversation else None,
         ms=round(ms), **(stats.summary() if stats else {}))


async def _profile_or_none(memory: MemoryService, session: SessionRow | None) -> LearnerProfile | None:
    if session is None:
        return None
    with tracing.span("memory.preferences.read", code_ref="app.services.memory.service:MemoryService.profile") as read:
        try:
            profile = await memory.profile(session)
            read.annotate(**_profile_summary(profile))
            return profile
        except AppError as exc:
            logger.info("memory profile skipped reason=%s", exc.code)
            read.annotate(skipped=exc.code)
            return None


async def _save(memory: MemoryService, conversation: ConversationRow, original: str, follow: FollowUp,
                explanation: Explanation) -> ConversationRef:
    with tracing.span("memory.turn.save", code_ref="app.services.memory.service:MemoryService.save_turn") as saving:
        try:
            count = await memory.save_turn(
                conversation, question=original, resolved=follow.topic, answer=explanation.summary,
                style=explanation.style.value, example=explanation.example)
            saving.annotate(saved=count > 0, turns=count)
        except DatabaseUnavailableError as exc:
            logger.warning("memory save failed conversation=%s", fingerprint(conversation.id))
            saving.fail(exc.code, saved=False)
            return ConversationRef(id=conversation.id, turns=0, saved=False)
    logger.info("memory explain conversation=%s intent=%s turns=%d", fingerprint(conversation.id),
                follow.intent or "new", count)
    return ConversationRef(id=conversation.id, turns=count, saved=count > 0)
