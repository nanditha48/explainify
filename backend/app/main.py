"""
Explainify API.

Run it:  uvicorn app.main:app --reload      (from the backend/ folder, with the venv active)
Docs:    http://localhost:8000/docs         (interactive Swagger UI generated from the schemas)
"""

import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import build_llm
from app.api.routes import documents, explain, health, quiz
from app.core.config import get_settings
from app.core.errors import AppError
from app.db.database import Database
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMError
from app.services.retrieval.bm25_retriever import BM25IndexCache
from app.services.answering.verifier import NliModel
from app.services.retrieval.reranker import CrossEncoderReranker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("explainify")

# Validation errors whose message is already written for end users (no field prefix needed).
_FRIENDLY_ERRORS = {
    "topic_empty", "topic_too_short", "topic_too_long", "style_unsupported",
    "question_too_short", "question_too_long",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (before `yield`) and once at shutdown (after)."""
    settings = get_settings()
    app.state.http = httpx.AsyncClient(base_url=settings.ollama_url)

    # Check Ollama, but don't refuse to start: the user may start Ollama after the backend, and
    # /api/health plus clear 503 errors will tell them what's wrong in the meantime.
    try:
        llm = build_llm(app.state.http, settings)
        if await llm.is_model_available():
            logger.info("Ollama is reachable and model '%s' is available.", settings.model)
        else:
            logger.warning("Model '%s' is not pulled. Run: ollama pull %s", settings.model, settings.model)
    except LLMError as exc:
        logger.warning("Ollama check failed at startup: %s", exc.message)

    # Phase 3: the vector database and the embedding model. Neither is required for explanations
    # and quizzes, so a failure here is a warning, not a crash.
    app.state.db = Database(settings.database_url, settings.embedding_dimension)
    app.state.embedder = EmbeddingService(
        settings.embedding_model,
        settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
    )
    # Phase 4: per-document BM25 indexes (built lazily) and the cross-encoder reranker.
    app.state.bm25_cache = BM25IndexCache(
        settings.bm25_cache_documents, k1=settings.bm25_k1, b=settings.bm25_b
    )
    app.state.reranker = CrossEncoderReranker(
        settings.reranker_model, batch_size=settings.reranker_batch_size, device=settings.reranker_device
    )
    # Phase 5: the NLI model that verifies answers against their sources.
    app.state.nli = NliModel(
        settings.verifier_model, batch_size=settings.verifier_batch_size, device=settings.verifier_device
    )
    try:
        await app.state.db.ensure_ready()
    except AppError as exc:
        logger.warning("Document features unavailable: %s", exc.message)
    warmups = []
    # Load models in background threads so the first upload/question isn't slowed by them.
    if settings.embedding_warmup:
        warmups.append(asyncio.create_task(asyncio.to_thread(_warm_up, app.state.embedder)))
    if settings.reranker_warmup:
        warmups.append(asyncio.create_task(asyncio.to_thread(_warm_up, app.state.reranker)))
    if settings.verification_enabled and settings.verifier_warmup:
        warmups.append(asyncio.create_task(asyncio.to_thread(_warm_up, app.state.nli)))

    yield
    for task in warmups:
        if not task.done():
            task.cancel()
    await app.state.db.close()
    await app.state.http.aclose()


def _warm_up(model: EmbeddingService | CrossEncoderReranker | NliModel) -> None:
    try:
        model.load()
    except AppError as exc:
        logger.warning("Model not loaded: %s", exc.message)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Explainify API",
        version="0.5.0",
        summary="Explanations, quizzes and document Q&A (RAG) with a local LLM (Ollama).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(AppError)  # LLM, upload, document, database and embedding errors
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        logger.warning("%s: %s", exc.code, exc.message)
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        # A bug, not a user or model problem: log the traceback, but don't leak it to the client.
        logger.exception("Unhandled error", exc_info=exc)
        return _error(500, "internal_error", "Something went wrong on the server. Please try again.")

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, "invalid_request", _validation_message(exc))

    for module in (explain, quiz, health, documents):
        app.include_router(module.router, prefix="/api")
    return app


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _validation_message(exc: RequestValidationError) -> str:
    """Turn Pydantic's list of errors into one readable sentence for the UI."""
    parts = []
    for err in exc.errors():
        if err["type"] in _FRIENDLY_ERRORS:
            parts.append(err["msg"])
            continue
        field = ".".join(str(p) for p in err["loc"] if p != "body") or "body"
        parts.append(f"{field}: {err['msg']}")
    return " ".join(parts) or "The request was invalid."


app = create_app()
