-- Explainify schema (Phase 3). Applied automatically at startup; every statement is idempotent.
-- {dimension} is filled in from EXPLAINIFY_EMBEDDING_DIMENSION (an integer from config, never user
-- input). DDL can't use query parameters, which is why this one value is formatted in.

-- pgvector adds the `vector(n)` column type, distance operators (<=> cosine, <-> euclidean,
-- <#> negative inner product) and ANN index types (HNSW, IVFFlat).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename         TEXT        NOT NULL,
    status           TEXT        NOT NULL DEFAULT 'processing'
                     CHECK (status IN ('processing', 'ready', 'failed')),
    error            TEXT,                       -- why processing failed, shown to the learner
    title            TEXT,                       -- from the PDF's metadata, if any
    size_bytes       BIGINT      NOT NULL,
    page_count       INTEGER     NOT NULL,
    pages_with_text  INTEGER,                    -- < page_count means some pages were images
    chunk_count      INTEGER     NOT NULL DEFAULT 0,
    embedding_model  TEXT        NOT NULL,       -- which model made this document's vectors
    uploaded_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at     TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id           BIGINT  GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- ON DELETE CASCADE: deleting a document deletes its chunks in the same statement.
    document_id  BIGINT  NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index  INTEGER NOT NULL,
    page_number  INTEGER NOT NULL,
    content      TEXT    NOT NULL,
    -- A real vector column: fixed dimension, enforced by PostgreSQL on every insert.
    embedding    vector({dimension}) NOT NULL,
    -- Also creates the B-tree index that "WHERE document_id = ..." searches use.
    UNIQUE (document_id, chunk_index)
);

-- Why no vector (HNSW) index yet:
-- Every search is scoped to ONE document ("WHERE document_id = $1"), so PostgreSQL uses the
-- B-tree index above to fetch that document's few hundred chunks and computes the exact cosine
-- distance for each. That is fast (well under a millisecond per hundred chunks) and 100% accurate.
-- An approximate HNSW index pays off when searching across many thousands of chunks at once, e.g.
-- "search all my documents". It would be:
--   CREATE INDEX ON document_chunks USING hnsw (embedding vector_cosine_ops);

-- === Phase 5, Stage 4: memory ===================================================================
-- Added with CREATE ... IF NOT EXISTS like everything above, so an existing database gains these
-- tables at the next start and nothing already stored is touched. Two kinds of memory, kept apart:
--   short-term  conversations + conversation_turns: the recent turns of one thread, so follow-ups
--               ("make it simpler", "how do I fix it?") can be resolved. Expire after inactivity.
--   long-term   learner_preferences: only what the learner explicitly saved, only while their
--               session has memory turned on.
-- A learner session is an ANONYMOUS random token held by the browser. It is not authentication:
-- whoever has the token is that learner. Only its SHA-256 hash is stored.

CREATE TABLE IF NOT EXISTS learner_sessions (
    token_hash      TEXT        PRIMARY KEY,                 -- sha256(token), hex; never the token
    memory_enabled  BOOLEAN     NOT NULL DEFAULT false,       -- long-term memory is opt-in
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Expiry sweeps scan by age.
CREATE INDEX IF NOT EXISTS learner_sessions_last_seen_idx ON learner_sessions (last_seen_at);

CREATE TABLE IF NOT EXISTS learner_preferences (
    id          BIGINT      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session     TEXT        NOT NULL REFERENCES learner_sessions (token_hash) ON DELETE CASCADE,
    kind        TEXT        NOT NULL
                CHECK (kind IN ('style', 'difficulty', 'studying', 'knowledge_gap', 'learning_preference')),
    value       TEXT        NOT NULL CHECK (length(value) BETWEEN 1 AND 200),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (session, kind, value)                             -- no duplicates; also the lookup index
);
-- style and difficulty hold one value each.
CREATE UNIQUE INDEX IF NOT EXISTS learner_preferences_single_idx
    ON learner_preferences (session, kind) WHERE kind IN ('style', 'difficulty');

CREATE TABLE IF NOT EXISTS conversations (
    id              UUID        PRIMARY KEY,                  -- random (uuid4), made by the server
    kind            TEXT        NOT NULL CHECK (kind IN ('explain', 'document')),
    -- A document conversation belongs to ONE document and is deleted with it.
    document_id     BIGINT      REFERENCES documents (id) ON DELETE CASCADE,
    -- The learner session that started it; NULL for clients without one (MCP). Deleting the
    -- session deletes its conversations.
    session         TEXT        REFERENCES learner_sessions (token_hash) ON DELETE CASCADE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((kind = 'document') = (document_id IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS conversations_session_idx ON conversations (session);
CREATE INDEX IF NOT EXISTS conversations_last_active_idx ON conversations (last_active_at);

CREATE TABLE IF NOT EXISTS conversation_turns (
    id               BIGINT      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id  UUID        NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    question         TEXT        NOT NULL,                    -- exactly what the learner typed
    resolved         TEXT,                                    -- the standalone question / topic used, if different
    style            TEXT,                                    -- explanations: the style used
    answer           TEXT        NOT NULL,                    -- the answer shown (summary, for explanations)
    example          TEXT,                                    -- explanations: so "another example" can avoid it
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- "The last N turns of this conversation" is the hot query.
CREATE INDEX IF NOT EXISTS conversation_turns_conversation_idx ON conversation_turns (conversation_id, id);
