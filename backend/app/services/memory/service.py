"""
Memory rules (Phase 5, Stage 4): who may see which memory, what may be saved, how long it lasts.

    learner session   an anonymous random token the browser keeps (localStorage). The server stores
                      only sha256(token). It is NOT authentication: anyone holding the token is
                      that learner; it only keeps one browser's memory apart from another's.
    preferences       long-term, opt-in: saved only by an explicit action, used only while the
                      session has memory turned on. Values that look like personal data (an email,
                      a phone or card number) are refused.
    conversations     short-term: the recent turns of one thread. A conversation is bound to its
                      kind (explanations | one document) and to the session that started it, and
                      expires after memory_conversation_ttl_hours without use.

Access to a conversation is checked here, before any turn is read: it must exist, belong to the
caller's session (or to no session, when it was started without one), match the kind and the
document, and not have expired. A wrong owner gets the same "not found" as a wrong id, so ids
can't be probed.
"""

import hashlib
import logging
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.core.config import Settings
from app.core.errors import (
    ConversationExpiredError,
    ConversationMismatchError,
    ConversationNotFoundError,
    InvalidPreferenceError,
    MemoryDisabledError,
    MemoryOffError,
    PreferenceNotFoundError,
    SessionNotFoundError,
)
from app.db.memory_repo import ConversationRow, MemoryRepository, PreferenceRow, SessionRow, TurnRow
from app.schemas.explanation import ExplanationStyle
from app.schemas.quiz import QuizDifficulty

logger = logging.getLogger("app.memory")

SESSION_HEADER = "X-Explainify-Session"
SINGLE_KINDS = ("style", "difficulty")  # one value each
LIST_KINDS = ("studying", "knowledge_gap", "learning_preference")
PREFERENCE_KINDS = SINGLE_KINDS + LIST_KINDS
PREFERENCE_MAX_CHARS = 200

_NOT_FOUND = "That conversation doesn't exist or has been cleared. Start a new one."
_SESSION_GONE = "This learner session doesn't exist or has expired. A new one will be started."

# Personal data the learner might paste by mistake. A screen, not a guarantee (documented).
_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[a-z]{2,}", re.I)
_LONG_NUMBER = re.compile(r"(?:\d[\s().+-]*){9,}")  # phone, card, account, ID numbers
_URL_SECRET = re.compile(r"\b(password|passwd|api[_ -]?key|token|secret)\b\s*[:=]", re.I)


def new_token() -> str:
    """256 random bits, URL-safe: what the browser keeps."""
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def fingerprint(conversation_id: uuid.UUID | str) -> str:
    """For logs: the id itself is a capability (whoever has it can continue the conversation)."""
    return hashlib.sha256(str(conversation_id).encode()).hexdigest()[:12]


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


class RedactConversationIds(logging.Filter):
    """For uvicorn's access log, which prints every request path: a conversation id in a URL
    (GET /api/conversations/{id}) becomes its fingerprint. Without an owner, the id alone is
    enough to continue a conversation, so it must not sit in log files."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                _UUID.sub(lambda m: f"<conversation {fingerprint(m.group())}>", a) if isinstance(a, str) else a
                for a in record.args
            )
        return True


def looks_sensitive(value: str) -> str | None:
    if _EMAIL.search(value):
        return "an email address"
    if _LONG_NUMBER.search(value):
        return "a long number (phone, card or ID number)"
    if _URL_SECRET.search(value):
        return "a password or key"
    return None


@dataclass
class LearnerProfile:
    """What a session with memory on has saved, as the explanation and quiz services use it."""
    style: ExplanationStyle | None = None
    difficulty: QuizDifficulty | None = None
    studying: tuple[str, ...] = ()
    knowledge_gaps: tuple[str, ...] = ()
    learning_preferences: tuple[str, ...] = ()


class MemoryService:
    def __init__(self, repo: MemoryRepository, settings: Settings):
        self.repo = repo
        self.settings = settings

    def _require_enabled(self) -> None:
        if not self.settings.memory_enabled:
            raise MemoryDisabledError("Memory is turned off on this Explainify server.")

    # --- Sessions ------------------------------------------------------------------------------

    async def create_session(self) -> tuple[str, SessionRow]:
        self._require_enabled()
        await self.purge_expired()
        token = new_token()
        return token, await self.repo.create_session(hash_token(token))

    async def require_session(self, token: str | None) -> SessionRow:
        self._require_enabled()
        if not token:
            raise SessionNotFoundError(f"No learner session was sent ({SESSION_HEADER} header).")
        session = await self.repo.touch_session(hash_token(token), self.settings.memory_session_ttl_days)
        if session is None:
            raise SessionNotFoundError(_SESSION_GONE)
        return session

    async def optional_session(self, token: str | None) -> SessionRow | None:
        """No token: no session (anonymous use). A token that is unknown or expired is an error,
        so a client never silently loses its memory."""
        return await self.require_session(token) if token else None

    async def set_memory_enabled(self, session: SessionRow, enabled: bool) -> SessionRow:
        updated = await self.repo.set_memory_enabled(session.token_hash, enabled)
        if updated is None:
            raise SessionNotFoundError(_SESSION_GONE)
        return updated

    async def forget(self, session: SessionRow) -> None:
        """Delete the session, its preferences and every conversation it started."""
        await self.repo.delete_session(session.token_hash)

    # --- Preferences ---------------------------------------------------------------------------

    def clean_value(self, kind: str, value: str) -> str:
        if kind not in PREFERENCE_KINDS:
            raise InvalidPreferenceError(f"Unknown preference '{kind}'. Use one of: {', '.join(PREFERENCE_KINDS)}.")
        value = " ".join(str(value).split())
        if kind == "style":
            value = value.lower()
            if value not in ExplanationStyle._value2member_map_:
                raise InvalidPreferenceError(
                    f"Unsupported style '{value}'. Choose one of: {', '.join(s.value for s in ExplanationStyle)}.")
        elif kind == "difficulty":
            value = value.lower()
            if value not in QuizDifficulty._value2member_map_:
                raise InvalidPreferenceError("Difficulty must be easy, medium or hard.")
        if not value:
            raise InvalidPreferenceError("A preference can't be empty.")
        if len(value) > PREFERENCE_MAX_CHARS:
            raise InvalidPreferenceError(f"Keep it under {PREFERENCE_MAX_CHARS} characters.")
        if found := looks_sensitive(value):
            raise InvalidPreferenceError(
                f"That looks like {found}. Explainify doesn't store personal details: save learning "
                "preferences only.")
        return value

    async def list_preferences(self, session: SessionRow) -> list[PreferenceRow]:
        return await self.repo.list_preferences(session.token_hash)

    async def save_preference(self, session: SessionRow, kind: str, value: str) -> PreferenceRow:
        if not session.memory_enabled:
            raise MemoryOffError("Turn on memory to save preferences.")
        value = self.clean_value(kind, value)
        if kind in SINGLE_KINDS:
            return await self.repo.set_single_preference(session.token_hash, kind, value)
        limit = self.settings.memory_max_preferences_per_kind
        if await self.repo.count_preferences(session.token_hash, kind) >= limit:
            raise InvalidPreferenceError(f"You can save up to {limit} of these. Delete one first.")
        return await self.repo.add_preference(session.token_hash, kind, value)

    async def update_preference(self, session: SessionRow, preference_id: int, value: str) -> PreferenceRow:
        if not session.memory_enabled:
            raise MemoryOffError("Turn on memory to change preferences.")
        current = await self.repo.get_preference(session.token_hash, preference_id)
        if current is None:
            raise PreferenceNotFoundError("That preference doesn't exist.")
        updated = await self.repo.update_preference(session.token_hash, preference_id,
                                                    self.clean_value(current.kind, value))
        if updated is None:
            raise PreferenceNotFoundError("That preference doesn't exist.")
        return updated

    async def delete_preference(self, session: SessionRow, preference_id: int) -> None:
        # Allowed with memory off: the learner can always delete what is stored.
        if not await self.repo.delete_preference(session.token_hash, preference_id):
            raise PreferenceNotFoundError("That preference doesn't exist.")

    async def clear_preferences(self, session: SessionRow) -> int:
        return await self.repo.clear_preferences(session.token_hash)

    async def profile(self, session: SessionRow | None) -> LearnerProfile | None:
        """The saved preferences, or None when there is no session or its memory is off."""
        if session is None or not session.memory_enabled or not self.settings.memory_enabled:
            return None
        rows = await self.repo.list_preferences(session.token_hash)
        values = {kind: tuple(r.value for r in rows if r.kind == kind) for kind in PREFERENCE_KINDS}
        return LearnerProfile(
            style=ExplanationStyle(values["style"][0]) if values["style"] else None,
            difficulty=QuizDifficulty(values["difficulty"][0]) if values["difficulty"] else None,
            studying=values["studying"], knowledge_gaps=values["knowledge_gap"],
            learning_preferences=values["learning_preference"],
        )

    # --- Conversations -------------------------------------------------------------------------

    def expires_at(self, conversation: ConversationRow) -> datetime:
        return conversation.last_active_at + timedelta(hours=self.settings.memory_conversation_ttl_hours)

    async def start_conversation(
        self, kind: str, document_id: int | None, session: SessionRow | None
    ) -> ConversationRow:
        self._require_enabled()
        await self.purge_expired()
        return await self.repo.create_conversation(kind, document_id if kind == "document" else None,
                                                   session.token_hash if session else None)

    async def open_conversation(
        self, conversation_id: uuid.UUID, session: SessionRow | None, *, kind: str | None = None,
        document_id: int | None = None,
    ) -> ConversationRow:
        self._require_enabled()
        conversation = await self.repo.get_conversation(conversation_id)
        owner = session.token_hash if session else None
        if conversation is None or conversation.session != owner:
            raise ConversationNotFoundError(_NOT_FOUND)
        if datetime.now(UTC) >= self.expires_at(conversation):
            await self.repo.delete_conversation(conversation.id)
            raise ConversationExpiredError("That conversation has expired. Start a new one.")
        if kind is not None and conversation.kind != kind:
            raise ConversationMismatchError(
                "That conversation is about " + ("explanations" if conversation.kind == "explain" else "a document")
                + ". Start a new one here.")
        if document_id is not None and conversation.document_id != document_id:
            raise ConversationMismatchError(
                "That conversation belongs to a different document. Start a new one for this document.")
        return conversation

    async def delete_conversation(self, conversation_id: uuid.UUID, session: SessionRow | None) -> None:
        """The owner check only: an expired conversation is deleted like any other."""
        self._require_enabled()
        conversation = await self.repo.get_conversation(conversation_id)
        if conversation is None or conversation.session != (session.token_hash if session else None):
            raise ConversationNotFoundError(_NOT_FOUND)
        await self.repo.delete_conversation(conversation.id)

    async def recent_turns(self, conversation: ConversationRow) -> list[TurnRow]:
        return await self.repo.recent_turns(conversation.id, self.settings.rewrite_history_turns)

    async def all_turns(self, conversation: ConversationRow) -> list[TurnRow]:
        return await self.repo.list_turns(conversation.id)

    async def save_turn(
        self, conversation: ConversationRow, *, question: str, resolved: str | None, answer: str,
        style: str | None = None, example: str | None = None,
    ) -> int:
        return await self.repo.add_turn(
            conversation.id, question=question, resolved=resolved if resolved != question else None,
            answer=answer, style=style, example=example, keep=self.settings.memory_max_stored_turns,
        )

    async def purge_expired(self) -> None:
        conversations, sessions = await self.repo.purge_expired(
            self.settings.memory_conversation_ttl_hours, self.settings.memory_session_ttl_days)
        if conversations or sessions:
            logger.info("memory purge conversations=%d sessions=%d", conversations, sessions)
