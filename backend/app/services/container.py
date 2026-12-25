"""
The long-lived objects every interface shares: the HTTP API (main.py) and the MCP server
(app/mcp_server). Built once per process, closed once at shutdown.

    AppServices        what is expensive to create: the Ollama HTTP client, the database pool, and
                       the embedding, reranking and verification models
    app_services()     builds them, checks Ollama and the database (warnings, not crashes: either can
                       come up later), loads the models in the background, and closes everything

The cheap, per-call objects (LLM client, repository, retrieval service, verifier) are made from
these by the methods below, with the same builders the FastAPI dependencies use (api/deps.py).
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx

from app.core.config import Settings
from app.core.errors import AppError
from app.db.database import Database
from app.db.documents_repo import DocumentsRepository
from app.db.memory_repo import MemoryRepository
from app.services.answering.verifier import AnswerVerifier, NliModel
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMError, OllamaClient
from app.services.memory.service import MemoryService
from app.services.retrieval.bm25_retriever import BM25IndexCache
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.retrieval_service import RetrievalService

logger = logging.getLogger("explainify")


def build_llm(http: httpx.AsyncClient, settings: Settings) -> OllamaClient:
    return OllamaClient(
        http,
        model=settings.model,
        timeout_seconds=settings.llm_timeout_seconds,
        num_ctx=settings.llm_num_ctx,
        max_tokens=settings.llm_max_tokens,
        max_retries=settings.llm_max_retries,
        seed=settings.llm_seed,
    )


def build_verifier(nli: NliModel, settings: Settings) -> AnswerVerifier | None:
    if not settings.verification_enabled:
        return None
    return AnswerVerifier(
        nli,
        entailment_threshold=settings.verify_entailment_threshold,
        contradiction_threshold=settings.verify_contradiction_threshold,
        premise_window=settings.verifier_premise_window,
        title_prefix=settings.verifier_title_prefix,
        normalise=settings.verifier_normalise,
        expand_fragments=settings.verifier_expand_fragments,
        multi_window=settings.verifier_multi_window,
    )


@dataclass
class AppServices:
    settings: Settings
    http: httpx.AsyncClient
    db: Database
    embedder: EmbeddingService
    bm25_cache: BM25IndexCache
    reranker: CrossEncoderReranker
    nli: NliModel

    def llm(self) -> OllamaClient:
        return build_llm(self.http, self.settings)

    def repo(self) -> DocumentsRepository:
        return DocumentsRepository(self.db)

    def retrieval(self) -> RetrievalService:
        return RetrievalService(self.repo(), self.embedder, self.bm25_cache, self.reranker, self.settings)

    def verifier(self) -> AnswerVerifier | None:
        return build_verifier(self.nli, self.settings)

    def memory(self) -> MemoryService:
        return MemoryService(MemoryRepository(self.db), self.settings)


@asynccontextmanager
async def app_services(settings: Settings) -> AsyncIterator[AppServices]:
    http = httpx.AsyncClient(base_url=settings.ollama_url)

    # Check Ollama, but don't refuse to start: the user may start Ollama after the backend, and
    # /api/health plus clear 503 errors will tell them what's wrong in the meantime.
    try:
        llm = build_llm(http, settings)
        if await llm.is_model_available():
            logger.info("Ollama is reachable and model '%s' is available.", settings.model)
        else:
            logger.warning("Model '%s' is not pulled. Run: ollama pull %s", settings.model, settings.model)
    except LLMError as exc:
        logger.warning("Ollama check failed at startup: %s", exc.message)

    services = AppServices(
        settings=settings,
        http=http,
        # Phase 3: the vector database and the embedding model. Neither is required for
        # explanations and quizzes, so a failure here is a warning, not a crash.
        db=Database(settings.database_url, settings.embedding_dimension),
        embedder=EmbeddingService(
            settings.embedding_model,
            settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
            device=settings.embedding_device,
        ),
        # Phase 4: per-document BM25 indexes (built lazily) and the cross-encoder reranker.
        bm25_cache=BM25IndexCache(settings.bm25_cache_documents, k1=settings.bm25_k1, b=settings.bm25_b),
        reranker=CrossEncoderReranker(
            settings.reranker_model, batch_size=settings.reranker_batch_size, device=settings.reranker_device
        ),
        # Phase 5: the NLI model that verifies answers against their sources.
        nli=NliModel(
            settings.verifier_model, batch_size=settings.verifier_batch_size, device=settings.verifier_device
        ),
    )
    try:
        await services.db.ensure_ready()
    except AppError as exc:
        logger.warning("Document features unavailable: %s", exc.message)
    else:
        # Stage 4: delete conversations and sessions past their retention (also done when one is
        # created). Best effort: memory is never a reason not to start.
        if settings.memory_enabled:
            try:
                await services.memory().purge_expired()
            except AppError as exc:
                logger.warning("Memory purge skipped: %s", exc.code)
    warmups = []
    # Load models in background threads so the first upload/question isn't slowed by them.
    if settings.embedding_warmup:
        warmups.append(asyncio.create_task(asyncio.to_thread(_warm_up, services.embedder)))
    if settings.reranker_warmup:
        warmups.append(asyncio.create_task(asyncio.to_thread(_warm_up, services.reranker)))
    if settings.verification_enabled and settings.verifier_warmup:
        warmups.append(asyncio.create_task(asyncio.to_thread(_warm_up, services.nli)))
    try:
        yield services
    finally:
        for task in warmups:
            if not task.done():
                task.cancel()
        await services.db.close()
        await http.aclose()


def _warm_up(model: EmbeddingService | CrossEncoderReranker | NliModel) -> None:
    try:
        model.load()
    except AppError as exc:
        logger.warning("Model not loaded: %s", exc.message)
