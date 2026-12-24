"""
All SQL for memory (Phase 5, Stage 4): learner sessions, their saved preferences, conversations
and conversation turns. Same rules as documents_repo.py: every value is a query parameter.

Isolation is in the SQL itself: every preference query has `WHERE session = %s`, so a learner can
only read, change or delete rows of their own session; a preference id from another session simply
matches nothing. Conversations carry their owner, and the service checks it before any turn is read.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from psycopg.rows import class_row

from app.db.database import Database


@dataclass
class SessionRow:
    token_hash: str
    memory_enabled: bool
    created_at: datetime
    last_seen_at: datetime


@dataclass
class PreferenceRow:
    id: int
    kind: str
    value: str
    created_at: datetime
    updated_at: datetime


@dataclass
class ConversationRow:
    id: uuid.UUID
    kind: str  # explain | document
    document_id: int | None
    session: str | None  # owner's token hash; None = no owner (MCP clients)
    created_at: datetime
    last_active_at: datetime
    turn_count: int = 0


@dataclass
class TurnRow:
    id: int
    question: str
    resolved: str | None
    style: str | None
    answer: str
    example: str | None
    created_at: datetime

    @property
    def standalone(self) -> str:
        """The question as it was understood (the rewrite, if there was one)."""
        return self.resolved or self.question


_SESSION = "token_hash, memory_enabled, created_at, last_seen_at"
_PREFERENCE = "id, kind, value, created_at, updated_at"
_CONVERSATION = (
    "c.id, c.kind, c.document_id, c.session, c.created_at, c.last_active_at, "
    "(SELECT count(*) FROM conversation_turns t WHERE t.conversation_id = c.id)::int AS turn_count"
)
_TURN = "id, question, resolved, style, answer, example, created_at"


class MemoryRepository:
    def __init__(self, db: Database):
        self._db = db

    # --- Sessions ------------------------------------------------------------------------------

    async def create_session(self, token_hash: str) -> SessionRow:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(SessionRow))
            await cur.execute(f"INSERT INTO learner_sessions (token_hash) VALUES (%s) RETURNING {_SESSION}",
                              (token_hash,))
            return await cur.fetchone()

    async def touch_session(self, token_hash: str, ttl_days: float) -> SessionRow | None:
        """The session, with last_seen_at updated, if it exists and hasn't expired."""
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(SessionRow))
            await cur.execute(
                f"UPDATE learner_sessions SET last_seen_at = now() WHERE token_hash = %s "
                f"AND last_seen_at > now() - make_interval(secs => %s) RETURNING {_SESSION}",
                (token_hash, ttl_days * 86400),
            )
            return await cur.fetchone()

    async def set_memory_enabled(self, token_hash: str, enabled: bool) -> SessionRow | None:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(SessionRow))
            await cur.execute(
                f"UPDATE learner_sessions SET memory_enabled = %s, last_seen_at = now() WHERE token_hash = %s "
                f"RETURNING {_SESSION}",
                (enabled, token_hash),
            )
            return await cur.fetchone()

    async def delete_session(self, token_hash: str) -> bool:
        """Deletes the session; ON DELETE CASCADE removes its preferences and conversations."""
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM learner_sessions WHERE token_hash = %s", (token_hash,))
            return cur.rowcount > 0

    # --- Preferences (always scoped by session) ------------------------------------------------

    async def list_preferences(self, session: str) -> list[PreferenceRow]:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(PreferenceRow))
            await cur.execute(
                f"SELECT {_PREFERENCE} FROM learner_preferences WHERE session = %s ORDER BY kind, updated_at DESC, id",
                (session,),
            )
            return await cur.fetchall()

    async def count_preferences(self, session: str, kind: str) -> int:
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT count(*) FROM learner_preferences WHERE session = %s AND kind = %s", (session, kind)
            )
            return (await cur.fetchone())[0]

    async def set_single_preference(self, session: str, kind: str, value: str) -> PreferenceRow:
        """style / difficulty: one value per session, replaced in place."""
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(PreferenceRow))
            await cur.execute(
                "INSERT INTO learner_preferences (session, kind, value) VALUES (%s, %s, %s) "
                "ON CONFLICT (session, kind) WHERE kind IN ('style', 'difficulty') "
                f"DO UPDATE SET value = EXCLUDED.value, updated_at = now() RETURNING {_PREFERENCE}",
                (session, kind, value),
            )
            return await cur.fetchone()

    async def add_preference(self, session: str, kind: str, value: str) -> PreferenceRow:
        """A list item (a topic, a gap, a preference). Saving the same value again just refreshes it."""
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(PreferenceRow))
            await cur.execute(
                "INSERT INTO learner_preferences (session, kind, value) VALUES (%s, %s, %s) "
                "ON CONFLICT (session, kind, value) DO UPDATE SET updated_at = now() "
                f"RETURNING {_PREFERENCE}",
                (session, kind, value),
            )
            return await cur.fetchone()

    async def update_preference(self, session: str, preference_id: int, value: str) -> PreferenceRow | None:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(PreferenceRow))
            await cur.execute(
                f"UPDATE learner_preferences SET value = %s, updated_at = now() WHERE id = %s AND session = %s "
                f"RETURNING {_PREFERENCE}",
                (value, preference_id, session),
            )
            return await cur.fetchone()

    async def get_preference(self, session: str, preference_id: int) -> PreferenceRow | None:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(PreferenceRow))
            await cur.execute(f"SELECT {_PREFERENCE} FROM learner_preferences WHERE id = %s AND session = %s",
                              (preference_id, session))
            return await cur.fetchone()

    async def delete_preference(self, session: str, preference_id: int) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM learner_preferences WHERE id = %s AND session = %s", (preference_id, session)
            )
            return cur.rowcount > 0

    async def clear_preferences(self, session: str) -> int:
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM learner_preferences WHERE session = %s", (session,))
            return cur.rowcount

    # --- Conversations -------------------------------------------------------------------------

    async def create_conversation(self, kind: str, document_id: int | None, session: str | None) -> ConversationRow:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(ConversationRow))
            await cur.execute(
                "INSERT INTO conversations AS c (id, kind, document_id, session) VALUES (%s, %s, %s, %s) "
                "RETURNING c.id, c.kind, c.document_id, c.session, c.created_at, c.last_active_at, 0 AS turn_count",
                (uuid.uuid4(), kind, document_id, session),
            )
            return await cur.fetchone()

    async def get_conversation(self, conversation_id: uuid.UUID) -> ConversationRow | None:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(ConversationRow))
            await cur.execute(f"SELECT {_CONVERSATION} FROM conversations c WHERE c.id = %s", (conversation_id,))
            return await cur.fetchone()

    async def delete_conversation(self, conversation_id: uuid.UUID) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM conversations WHERE id = %s", (conversation_id,))
            return cur.rowcount > 0

    async def recent_turns(self, conversation_id: uuid.UUID, limit: int) -> list[TurnRow]:
        """The last `limit` turns, oldest first (the order the rewrite prompt reads them in)."""
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(TurnRow))
            await cur.execute(
                f"SELECT {_TURN} FROM (SELECT {_TURN} FROM conversation_turns WHERE conversation_id = %s "
                "ORDER BY id DESC LIMIT %s) recent ORDER BY id",
                (conversation_id, limit),
            )
            return await cur.fetchall()

    async def add_turn(
        self, conversation_id: uuid.UUID, *, question: str, resolved: str | None, answer: str,
        style: str | None = None, example: str | None = None, keep: int,
    ) -> int:
        """Store a turn, keep only the newest `keep`, mark the conversation active: one transaction.
        Returns the number of turns now stored."""
        async with self._db.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "UPDATE conversations SET last_active_at = now() WHERE id = %s RETURNING id", (conversation_id,)
            )
            if await cur.fetchone() is None:  # deleted meanwhile (cleared, or its document deleted)
                return 0
            await conn.execute(
                "INSERT INTO conversation_turns (conversation_id, question, resolved, style, answer, example) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (conversation_id, question, resolved, style, answer, example),
            )
            await conn.execute(
                "DELETE FROM conversation_turns WHERE conversation_id = %s AND id NOT IN ("
                "SELECT id FROM conversation_turns WHERE conversation_id = %s ORDER BY id DESC LIMIT %s)",
                (conversation_id, conversation_id, keep),
            )
            cur = await conn.execute("SELECT count(*) FROM conversation_turns WHERE conversation_id = %s",
                                     (conversation_id,))
            return (await cur.fetchone())[0]

    async def list_turns(self, conversation_id: uuid.UUID) -> list[TurnRow]:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(TurnRow))
            await cur.execute(f"SELECT {_TURN} FROM conversation_turns WHERE conversation_id = %s ORDER BY id",
                              (conversation_id,))
            return await cur.fetchall()

    # --- Retention -----------------------------------------------------------------------------

    async def purge_expired(self, conversation_ttl_hours: float, session_ttl_days: float) -> tuple[int, int]:
        """Delete idle conversations and sessions (sessions cascade to their preferences and
        conversations). Both use the last-activity indexes. Returns (conversations, sessions)."""
        async with self._db.connection() as conn:
            conversations = await conn.execute(
                "DELETE FROM conversations WHERE last_active_at < now() - make_interval(secs => %s)",
                (conversation_ttl_hours * 3600,),
            )
            sessions = await conn.execute(
                "DELETE FROM learner_sessions WHERE last_seen_at < now() - make_interval(secs => %s)",
                (session_ttl_days * 86400,),
            )
            return conversations.rowcount, sessions.rowcount
