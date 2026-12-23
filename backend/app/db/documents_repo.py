"""
All SQL for documents and chunks lives here, and every value goes in as a query parameter (%s).
psycopg sends parameters separately from the SQL text, so a filename like "x'); DROP TABLE ..."
is just data, never code. That is SQL-injection safety by construction.
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from psycopg.rows import class_row

from app.db.database import Database
from app.services.chunking import Chunk


@dataclass
class DocumentRow:
    id: int
    filename: str
    status: str
    error: str | None
    title: str | None
    size_bytes: int
    page_count: int
    pages_with_text: int | None
    chunk_count: int
    embedding_model: str
    uploaded_at: datetime
    processed_at: datetime | None


@dataclass
class RetrievedChunk:
    chunk_id: int
    chunk_index: int
    page_number: int
    content: str
    similarity: float  # cosine similarity, 1 = same direction, 0 = unrelated


@dataclass
class ChunkRow:
    """A stored chunk without its vector: what the BM25 index is built from."""

    chunk_id: int
    chunk_index: int
    page_number: int
    content: str


_DOCUMENT_COLUMNS = (
    "id, filename, status, error, title, size_bytes, page_count, pages_with_text, chunk_count, "
    "embedding_model, uploaded_at, processed_at"
)


class DocumentsRepository:
    def __init__(self, db: Database):
        self._db = db

    async def create(
        self, *, filename: str, size_bytes: int, page_count: int, title: str | None, embedding_model: str
    ) -> DocumentRow:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DocumentRow))
            await cur.execute(
                "INSERT INTO documents (filename, size_bytes, page_count, title, embedding_model) "
                f"VALUES (%s, %s, %s, %s, %s) RETURNING {_DOCUMENT_COLUMNS}",
                (filename, size_bytes, page_count, title, embedding_model),
            )
            return await cur.fetchone()

    async def get(self, document_id: int) -> DocumentRow | None:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DocumentRow))
            await cur.execute(f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE id = %s", (document_id,))
            return await cur.fetchone()

    async def list_all(self) -> list[DocumentRow]:
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DocumentRow))
            await cur.execute(f"SELECT {_DOCUMENT_COLUMNS} FROM documents ORDER BY uploaded_at DESC, id DESC")
            return await cur.fetchall()

    async def delete(self, document_id: int) -> bool:
        """Delete a document; ON DELETE CASCADE removes its chunks. Returns False if it didn't exist."""
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            return cur.rowcount > 0

    async def mark_failed(self, document_id: int, error: str) -> None:
        async with self._db.connection() as conn:
            await conn.execute(
                "UPDATE documents SET status = 'failed', error = %s, processed_at = now() WHERE id = %s",
                (error, document_id),
            )

    async def save_chunks(
        self, document_id: int, chunks: list[Chunk], embeddings: np.ndarray, pages_with_text: int
    ) -> bool:
        """
        Store all chunks and mark the document ready, in ONE transaction: either the document is
        fully searchable or nothing was stored. Returns False if the document was deleted meanwhile.
        """
        async with self._db.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT 1 FROM documents WHERE id = %s FOR UPDATE", (document_id,)
            )  # lock the row so a concurrent DELETE waits for us (or we see it's gone)
            if await cur.fetchone() is None:
                return False
            async with conn.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO document_chunks (document_id, chunk_index, page_number, content, embedding) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    [
                        (document_id, c.chunk_index, c.page_number, c.text, vector)
                        for c, vector in zip(chunks, embeddings, strict=True)
                    ],
                )
            await conn.execute(
                "UPDATE documents SET status = 'ready', error = NULL, chunk_count = %s, "
                "pages_with_text = %s, processed_at = now() WHERE id = %s",
                (len(chunks), pages_with_text, document_id),
            )
            return True

    async def search(self, document_id: int, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        """
        Exact nearest-neighbour search within one document.

        `<=>` is pgvector's cosine DISTANCE (1 − cosine similarity): 0 = identical direction,
        1 = unrelated, 2 = opposite. ORDER BY distance ascending + LIMIT k gives the top-k most
        similar chunks. We return 1 − distance so callers work with the more intuitive similarity.
        """
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(RetrievedChunk))
            await cur.execute(
                "SELECT id AS chunk_id, chunk_index, page_number, content, "
                "       1 - (embedding <=> %(q)s) AS similarity "
                "FROM document_chunks "
                "WHERE document_id = %(doc)s "
                "ORDER BY embedding <=> %(q)s "
                "LIMIT %(k)s",
                {"q": query_embedding, "doc": document_id, "k": top_k},
            )
            return await cur.fetchall()

    async def list_chunks(self, document_id: int) -> list[ChunkRow]:
        """All of a document's chunks in reading order (for building its BM25 index)."""
        async with self._db.connection() as conn:
            cur = conn.cursor(row_factory=class_row(ChunkRow))
            await cur.execute(
                "SELECT id AS chunk_id, chunk_index, page_number, content FROM document_chunks "
                "WHERE document_id = %s ORDER BY chunk_index",
                (document_id,),
            )
            return await cur.fetchall()

    async def similarities(
        self, document_id: int, query_embedding: np.ndarray, chunk_ids: list[int]
    ) -> dict[int, float]:
        """Cosine similarity of specific chunks to the query (for chunks found by BM25 only)."""
        if not chunk_ids:
            return {}
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT id, 1 - (embedding <=> %(q)s) FROM document_chunks "
                "WHERE document_id = %(doc)s AND id = ANY(%(ids)s)",
                {"q": query_embedding, "doc": document_id, "ids": chunk_ids},
            )
            return {row[0]: float(row[1]) for row in await cur.fetchall()}
