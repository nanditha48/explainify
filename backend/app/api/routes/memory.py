"""
Learner memory and conversations (Phase 5, Stage 4).

    POST   /api/memory/session            start an anonymous learner session (memory off)
    GET    /api/memory                    the session's settings and saved preferences
    PUT    /api/memory/settings           turn long-term memory on or off
    DELETE /api/memory                    forget everything: session, preferences, its conversations
    POST   /api/memory/preferences        save one preference (memory must be on)
    PUT    /api/memory/preferences/{id}   change one
    DELETE /api/memory/preferences/{id}   delete one (allowed with memory off)
    DELETE /api/memory/preferences        delete all
    POST   /api/conversations             start a conversation (explain, or about one document)
    GET    /api/conversations/{id}        its turns
    DELETE /api/conversations/{id}        delete it

The session token (X-Explainify-Session header) is a random bearer value: whoever holds it can
read and change that memory. It is not a login, and it proves nothing about who someone is.
"""

import uuid

from fastapi import APIRouter, status

from app.api.deps import Memory, Repo, SessionToken
from app.core.errors import DocumentNotFoundError
from app.db.memory_repo import ConversationRow, PreferenceRow, SessionRow
from app.schemas.common import ErrorResponse
from app.schemas.memory import (
    ConversationIn,
    ConversationOut,
    MemoryOut,
    MemorySettings,
    PreferenceIn,
    PreferenceOut,
    PreferenceUpdate,
    SessionCreated,
    TurnOut,
)
from app.services.memory.service import MemoryService

router = APIRouter(tags=["memory"])


def _errors(*codes: int) -> dict:
    return {code: {"model": ErrorResponse} for code in codes}


def _preference(row: PreferenceRow) -> PreferenceOut:
    return PreferenceOut(id=row.id, kind=row.kind, value=row.value, created_at=row.created_at,
                         updated_at=row.updated_at)


async def _memory_out(memory: MemoryService, session: SessionRow) -> MemoryOut:
    settings = memory.settings
    return MemoryOut(
        memory_enabled=session.memory_enabled, created_at=session.created_at,
        preferences=[_preference(p) for p in await memory.list_preferences(session)],
        retention={"conversationHours": settings.memory_conversation_ttl_hours,
                   "sessionDays": settings.memory_session_ttl_days},
    )


async def _conversation_out(memory: MemoryService, conversation: ConversationRow) -> ConversationOut:
    turns = await memory.all_turns(conversation)
    return ConversationOut(
        id=conversation.id, kind=conversation.kind, document_id=conversation.document_id,
        created_at=conversation.created_at, last_active_at=conversation.last_active_at,
        expires_at=memory.expires_at(conversation),
        turns=[TurnOut(question=t.question, resolved=t.resolved, style=t.style, answer=t.answer,
                       created_at=t.created_at) for t in turns],
    )


# --- Session and long-term memory -------------------------------------------------------------


@router.post("/memory/session", response_model=SessionCreated, status_code=status.HTTP_201_CREATED,
             responses=_errors(409, 503))
async def create_session(memory: Memory) -> SessionCreated:
    """A new anonymous session. Long-term memory starts OFF: nothing is saved until the learner
    turns it on and saves something."""
    token, session = await memory.create_session()
    return SessionCreated(session_token=token, memory_enabled=session.memory_enabled, created_at=session.created_at)


@router.get("/memory", response_model=MemoryOut, responses=_errors(404, 409, 503))
async def get_memory(memory: Memory, token: SessionToken) -> MemoryOut:
    return await _memory_out(memory, await memory.require_session(token))


@router.put("/memory/settings", response_model=MemoryOut, responses=_errors(404, 409, 422, 503))
async def update_settings(body: MemorySettings, memory: Memory, token: SessionToken) -> MemoryOut:
    """Turning memory off keeps what is saved (unused) until it is deleted or expires; turning
    it on again uses it again. To delete it, use DELETE /api/memory/preferences."""
    session = await memory.set_memory_enabled(await memory.require_session(token), body.memory_enabled)
    return await _memory_out(memory, session)


@router.delete("/memory", status_code=status.HTTP_204_NO_CONTENT, responses=_errors(404, 409, 503))
async def forget_me(memory: Memory, token: SessionToken) -> None:
    await memory.forget(await memory.require_session(token))


@router.post("/memory/preferences", response_model=PreferenceOut, status_code=status.HTTP_201_CREATED,
             responses=_errors(404, 409, 422, 503))
async def add_preference(body: PreferenceIn, memory: Memory, token: SessionToken) -> PreferenceOut:
    """Style and difficulty hold one value (saving replaces it); the others are lists."""
    session = await memory.require_session(token)
    return _preference(await memory.save_preference(session, body.kind, body.value))


@router.put("/memory/preferences/{preference_id}", response_model=PreferenceOut,
            responses=_errors(404, 409, 422, 503))
async def update_preference(preference_id: int, body: PreferenceUpdate, memory: Memory,
                            token: SessionToken) -> PreferenceOut:
    session = await memory.require_session(token)
    return _preference(await memory.update_preference(session, preference_id, body.value))


@router.delete("/memory/preferences/{preference_id}", status_code=status.HTTP_204_NO_CONTENT,
               responses=_errors(404, 409, 503))
async def delete_preference(preference_id: int, memory: Memory, token: SessionToken) -> None:
    await memory.delete_preference(await memory.require_session(token), preference_id)


@router.delete("/memory/preferences", status_code=status.HTTP_204_NO_CONTENT, responses=_errors(404, 409, 503))
async def clear_preferences(memory: Memory, token: SessionToken) -> None:
    await memory.clear_preferences(await memory.require_session(token))


# --- Conversations (short-term memory) --------------------------------------------------------


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED,
             responses=_errors(404, 409, 422, 503))
async def create_conversation(body: ConversationIn, memory: Memory, repo: Repo,
                              token: SessionToken) -> ConversationOut:
    """Owned by the session that sent the header; without one, by nobody (anyone holding the id
    can continue it, as with the MCP server)."""
    session = await memory.optional_session(token)
    if body.kind == "document" and await repo.get(body.document_id) is None:
        raise DocumentNotFoundError("That document doesn't exist (it may have been deleted).")
    conversation = await memory.start_conversation(body.kind, body.document_id, session)
    return await _conversation_out(memory, conversation)


@router.get("/conversations/{conversation_id}", response_model=ConversationOut,
            responses=_errors(404, 409, 410, 503))
async def get_conversation(conversation_id: uuid.UUID, memory: Memory, token: SessionToken) -> ConversationOut:
    conversation = await memory.open_conversation(conversation_id, await memory.optional_session(token))
    return await _conversation_out(memory, conversation)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT,
               responses=_errors(404, 409, 503))
async def delete_conversation(conversation_id: uuid.UUID, memory: Memory, token: SessionToken) -> None:
    await memory.delete_conversation(conversation_id, await memory.optional_session(token))
