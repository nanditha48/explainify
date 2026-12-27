"""
BM25: ranking chunks by the words they share with the question, weighted sensibly.

For a query Q with terms q₁…qₙ and a chunk D:

    score(D, Q) = Σᵢ IDF(qᵢ) · tf(qᵢ, D) · (k1 + 1) / ( tf(qᵢ, D) + k1 · (1 − b + b · |D| / avgdl) )

  * tf(q, D): how often term q occurs in chunk D. More occurrences = more about q, but with
    diminishing returns: the k1 term makes the contribution saturate (the 10th "photosynthesis"
    adds far less than the 2nd). Plain keyword counting has no such ceiling.
  * IDF(q): how rare q is across ALL chunks. A term in every chunk ("light" in a physics book)
    tells you little; a term in one chunk ("Sagittarius") is a strong signal.
  * |D| / avgdl: chunk length relative to the average. A long chunk contains more words by chance,
    so b (0…1) scales its term counts down; b = 0 turns length normalisation off.

IDF variant: the classic Robertson–Spärck Jones IDF, log((N − n + 0.5) / (n + 0.5)), is negative
for terms in more than half the chunks. rank_bm25's BM25Okapi then substitutes an arbitrary floor.
With per-document indexes of a dozen to a few hundred chunks this happens often, so we use the
Lucene / Elasticsearch IDF, log(1 + (N − n + 0.5) / (n + 0.5)), which is always positive and
otherwise behaves the same. experiments/03_bm25_basics.py shows the difference.

Where the index lives: in memory, one index per document, built on first use from the chunks
already in PostgreSQL (no schema or ingestion change) and cached. Documents never change after
processing, so a cached index never goes stale; it is evicted when the document is deleted.
Building is cheap (a few ms for hundreds of chunks). At a much larger scale you would persist it,
e.g. with a BM25 extension for PostgreSQL. PostgreSQL's built-in ts_rank is NOT BM25: it has no
IDF and no length saturation.
"""

import asyncio
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from app.core import tracing
from app.db.documents_repo import ChunkRow, DocumentsRepository
from app.services.retrieval.tokenizer import tokenize
from app.services.retrieval.types import Candidate, Method


class LuceneBM25(BM25Okapi):
    """rank_bm25's Okapi BM25 with the always-positive Lucene IDF."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for term, n in nd.items():
            self.idf[term] = math.log(1 + (self.corpus_size - n + 0.5) / (n + 0.5))


@dataclass
class BM25Index:
    """BM25 over one document's chunks."""

    chunks: list[ChunkRow]
    model: LuceneBM25 | None  # None when the document has no chunks
    # The document's terms for coverage checks (answering/coverage.py), built on first use.
    coverage_terms: object | None = field(default=None, repr=False, compare=False)

    @classmethod
    def build(cls, chunks: list[ChunkRow], k1: float = 1.2, b: float = 0.75) -> "BM25Index":
        if not chunks:
            return cls([], None)
        return cls(chunks, LuceneBM25([tokenize(c.content) for c in chunks], k1=k1, b=b))

    def search(self, question: str, top_k: int) -> list[Candidate]:
        """The top_k chunks by BM25 score. Chunks sharing no term with the question are not returned."""
        terms = tokenize(question)
        if self.model is None or not terms:
            return []
        scores = self.model.get_scores(terms)
        order = np.argsort(-scores, kind="stable")  # ties keep document order
        results = []
        for rank, i in enumerate(order[:top_k], start=1):
            if scores[i] <= 0:
                break  # no shared term: lexically, this chunk is simply not a match
            c = self.chunks[i]
            results.append(Candidate(
                c.chunk_id, c.chunk_index, c.page_number, c.content,
                scores={Method.BM25: float(scores[i])}, ranks={Method.BM25: rank},
            ))
        return results


class BM25IndexCache:
    """LRU cache of per-document BM25 indexes, shared by all requests (created in main.py)."""

    def __init__(self, max_documents: int = 32, k1: float = 1.2, b: float = 0.75):
        self._max = max_documents
        self._k1, self._b = k1, b
        self._indexes: OrderedDict[int, BM25Index] = OrderedDict()
        self._lock = threading.Lock()

    async def get(self, repo: DocumentsRepository, document_id: int) -> BM25Index:
        with self._lock:
            index = self._indexes.get(document_id)
            if index is not None:
                self._indexes.move_to_end(document_id)
                return index
        chunks = await repo.list_chunks(document_id)
        index = await asyncio.to_thread(BM25Index.build, chunks, self._k1, self._b)
        with self._lock:
            self._indexes[document_id] = index
            self._indexes.move_to_end(document_id)
            while len(self._indexes) > self._max:
                self._indexes.popitem(last=False)
        return index

    def evict(self, document_id: int) -> None:
        with self._lock:
            self._indexes.pop(document_id, None)

    def __contains__(self, document_id: int) -> bool:
        return document_id in self._indexes


class BM25Retriever:
    def __init__(self, repo: DocumentsRepository, cache: BM25IndexCache):
        self._repo, self._cache = repo, cache

    async def index(self, document_id: int) -> BM25Index:
        return await self._cache.get(self._repo, document_id)

    async def retrieve(self, document_id: int, question: str, top_k: int) -> list[Candidate]:
        with tracing.span("retrieval.bm25", code_ref=f"{__name__}:BM25Index.search", limit=top_k,
                          index_cached=document_id in self._cache) as stage:
            index = await self.index(document_id)
            hits = await asyncio.to_thread(index.search, question, top_k)
            stage.annotate(query_terms=len(tokenize(question)), chunks_indexed=len(index.chunks),
                           **tracing.ranking(hits, Method.BM25))
            return hits
