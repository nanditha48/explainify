"""
Dense retrieval: the Phase 3 semantic search, adapted to the common Candidate format.

Nothing is reimplemented here. The question is embedded by the same EmbeddingService (MiniLM,
384 numbers, normalised) that embedded the chunks, and DocumentsRepository.search asks pgvector for
the nearest chunks by cosine distance (`ORDER BY embedding <=> query LIMIT k`).

"Dense" because every dimension of the vector carries a little of the meaning (versus BM25's
"sparse" vector: one dimension per vocabulary word, almost all zero). Dense vectors capture meaning
and paraphrase ("collapsed star" ≈ "black hole") but blur exact strings: "E-271" and "E-217" get
nearly the same vector, and a rare product name the model never saw has no reliable meaning.
"""

import asyncio

import numpy as np

from app.core import tracing
from app.db.documents_repo import DocumentsRepository
from app.services.embedding_service import EmbeddingService
from app.services.retrieval.types import Candidate, Method


class DenseRetriever:
    def __init__(self, repo: DocumentsRepository, embedder: EmbeddingService):
        self._repo, self._embedder = repo, embedder

    async def embed(self, question: str) -> np.ndarray:
        with tracing.span("retrieval.embed_query", code_ref="app.services.embedding_service:EmbeddingService.embed_query",
                          model=getattr(self._embedder, "model_name", None),
                          dimensions=getattr(self._embedder, "dimension", None)):
            return await asyncio.to_thread(self._embedder.embed_query, question)

    async def retrieve(
        self, document_id: int, question: str, top_k: int, query_vector: np.ndarray | None = None
    ) -> list[Candidate]:
        with tracing.span("retrieval.dense", code_ref=f"{__name__}:DenseRetriever.retrieve",
                          metric="cosine", limit=top_k) as stage:
            if query_vector is None:
                query_vector = await self.embed(question)
            rows = await self._repo.search(document_id, query_vector, top_k)
            hits = [
                Candidate(
                    r.chunk_id, r.chunk_index, r.page_number, r.content,
                    scores={Method.DENSE: float(r.similarity)}, ranks={Method.DENSE: rank},
                )
                for rank, r in enumerate(rows, start=1)
            ]
            stage.annotate(**tracing.ranking(hits, Method.DENSE))
            return hits
