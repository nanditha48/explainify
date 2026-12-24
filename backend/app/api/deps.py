"""
FastAPI dependencies: small functions that build what a route needs. FastAPI calls them for each
request (`Depends(...)`), and tests swap them out with `app.dependency_overrides`.
"""

from typing import Annotated

from fastapi import Depends, Header, Request

from app.core.config import Settings, get_settings
from app.db.documents_repo import DocumentsRepository
from app.db.memory_repo import MemoryRepository
from app.services.embedding_service import EmbeddingService
from app.services.answering.verifier import AnswerVerifier
from app.services.container import build_llm, build_verifier  # noqa: F401  (re-exported for tests)
from app.services.llm_service import OllamaClient
from app.services.memory.service import SESSION_HEADER, MemoryService
from app.services.retrieval.bm25_retriever import BM25IndexCache
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.retrieval_service import RetrievalService


def get_llm(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> OllamaClient:
    # request.app.state.http is the shared httpx.AsyncClient created in main.py's lifespan.
    return build_llm(request.app.state.http, settings)


LLM = Annotated[OllamaClient, Depends(get_llm)]


# --- Phase 3: documents -----------------------------------------------------------------------
# Both are created once in main.py's lifespan and shared: the pool and the loaded model are
# expensive, so they must not be rebuilt per request.


def get_documents_repo(request: Request) -> DocumentsRepository:
    return DocumentsRepository(request.app.state.db)


def get_embedder(request: Request) -> EmbeddingService:
    return request.app.state.embedder


Repo = Annotated[DocumentsRepository, Depends(get_documents_repo)]
Embedder = Annotated[EmbeddingService, Depends(get_embedder)]
AppSettings = Annotated[Settings, Depends(get_settings)]


# --- Phase 4: retrieval -----------------------------------------------------------------------
# The BM25 index cache and the cross-encoder are created once in main.py's lifespan; the service
# that combines them is cheap and built per request.


def get_reranker(request: Request) -> CrossEncoderReranker:
    return request.app.state.reranker


def get_bm25_cache(request: Request) -> BM25IndexCache:
    return request.app.state.bm25_cache


def get_retrieval_service(
    repo: Repo,
    embedder: Embedder,
    bm25_cache: Annotated[BM25IndexCache, Depends(get_bm25_cache)],
    reranker: Annotated[CrossEncoderReranker, Depends(get_reranker)],
    settings: AppSettings,
) -> RetrievalService:
    return RetrievalService(repo, embedder, bm25_cache, reranker, settings)


Retrieval = Annotated[RetrievalService, Depends(get_retrieval_service)]
BM25Cache = Annotated[BM25IndexCache, Depends(get_bm25_cache)]


# --- Phase 5: answer verification -------------------------------------------------------------
# The NLI model is loaded once (services/container.py); the verifier around it holds only the
# calibrated settings. build_llm and build_verifier live in container.py, shared with the MCP server.


def get_verifier(request: Request, settings: AppSettings) -> AnswerVerifier | None:
    return build_verifier(request.app.state.nli, settings)


Verifier = Annotated[AnswerVerifier | None, Depends(get_verifier)]


# --- Phase 5, Stage 4: memory -----------------------------------------------------------------
# The anonymous learner session travels in a header, never in a URL (URLs end up in logs and
# browser history). It identifies a browser's memory; it is not authentication.


def get_memory(request: Request, settings: AppSettings) -> MemoryService:
    return MemoryService(MemoryRepository(request.app.state.db), settings)


_SESSION_HEADER_DOC = "The anonymous learner session (POST /api/memory/session)."


def get_session_token(
    token: Annotated[str | None, Header(alias=SESSION_HEADER, max_length=128, description=_SESSION_HEADER_DOC)] = None,
) -> str | None:
    return token.strip() or None if token else None


Memory = Annotated[MemoryService, Depends(get_memory)]
SessionToken = Annotated[str | None, Depends(get_session_token)]
