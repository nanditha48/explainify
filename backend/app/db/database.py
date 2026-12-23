"""
PostgreSQL connection handling.

* One async connection pool per process (opening a connection costs ~10-50 ms; reusing is ~free).
* The schema is applied lazily the first time the database is needed, so the backend still starts,
  and explanations and quizzes still work, when PostgreSQL is down. Document endpoints then
  return a clear 503 instead.
* `register_vector_async` teaches psycopg to send and receive pgvector's `vector` type as NumPy
  arrays, so query parameters can be vectors, safely parameterised like any other value.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.core.errors import DatabaseUnavailableError, SchemaMismatchError

logger = logging.getLogger(__name__)

SCHEMA_SQL = (Path(__file__).parent / "schema.sql").read_text()

_UNAVAILABLE = (
    "Can't reach the document database. Start it with “docker compose up -d” "
    "(from the project folder) and try again."
)


class Database:
    def __init__(self, url: str, dimension: int):
        self._url = url
        self._dimension = dimension
        self._pool: AsyncConnectionPool | None = None
        self._lock = asyncio.Lock()

    async def ensure_ready(self) -> None:
        """Apply the schema and open the pool, once. Retries on the next call after a failure."""
        if self._pool is not None:
            return
        async with self._lock:
            if self._pool is not None:
                return
            try:
                await self._apply_schema()
                pool = AsyncConnectionPool(
                    self._url,
                    min_size=1,
                    max_size=5,
                    timeout=5,  # seconds to wait for a free connection
                    open=False,
                    configure=register_vector_async,
                    kwargs={"connect_timeout": 3},
                )
                await pool.open(wait=True, timeout=5)
            except (psycopg.OperationalError, PoolTimeout) as exc:
                logger.warning("Database unavailable: %s", exc)
                raise DatabaseUnavailableError(_UNAVAILABLE) from exc
            self._pool = pool
            logger.info("Database ready.")

    async def _apply_schema(self) -> None:
        # A plain connection: the pool's configure step needs the vector type to exist already.
        async with await psycopg.AsyncConnection.connect(self._url, connect_timeout=3, autocommit=True) as conn:
            await conn.execute(SCHEMA_SQL.replace("{dimension}", str(int(self._dimension))))
            row = await (
                await conn.execute(
                    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                    "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
                )
            ).fetchone()
            expected = f"vector({self._dimension})"
            if row and row[0] != expected:
                raise SchemaMismatchError(
                    f"The database stores {row[0]} embeddings but the model makes {expected}. "
                    "Re-create the database (docker compose down -v) or switch back to the old model."
                )
            # Anything still "processing" was interrupted by a restart: it will never finish.
            await conn.execute(
                "UPDATE documents SET status = 'failed', "
                "error = 'Processing was interrupted by a server restart. Delete it and upload again.' "
                "WHERE status = 'processing'"
            )

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[psycopg.AsyncConnection]:
        """Borrow a pooled connection. Each `async with` block is one transaction."""
        await self.ensure_ready()
        assert self._pool is not None
        try:
            async with self._pool.connection() as conn:
                yield conn
        except (psycopg.OperationalError, PoolTimeout) as exc:
            raise DatabaseUnavailableError(_UNAVAILABLE) from exc

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
