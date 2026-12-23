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
