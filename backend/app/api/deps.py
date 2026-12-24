"""
FastAPI dependencies: small functions that build what a route needs. FastAPI calls them for each
request (`Depends(...)`), and tests swap them out with `app.dependency_overrides`.
"""

from typing import Annotated

import httpx
from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.db.documents_repo import DocumentsRepository
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import OllamaClient
from app.services.answering.verifier import AnswerVerifier, NliModel
from app.services.retrieval.bm25_retriever import BM25IndexCache
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.retrieval_service import RetrievalService


def build_llm(http: httpx.AsyncClient, settings: Settings) -> OllamaClient:
    return OllamaClient(
        http,
        model=settings.model,
        timeout_seconds=settings.llm_timeout_seconds,
        num_ctx=settings.llm_num_ctx,
        max_tokens=settings.llm_max_tokens,
        max_retries=settings.llm_max_retries,
    )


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
# The NLI model is loaded once (main.py); the verifier around it holds only the calibrated settings.


def build_verifier(nli: NliModel, settings: Settings) -> AnswerVerifier | None:
    if not settings.verification_enabled:
        return None
    return AnswerVerifier(
        nli,
        entailment_threshold=settings.verify_entailment_threshold,
        contradiction_threshold=settings.verify_contradiction_threshold,
        premise_window=settings.verifier_premise_window,
        title_prefix=settings.verifier_title_prefix,
    )


def get_verifier(request: Request, settings: AppSettings) -> AnswerVerifier | None:
    return build_verifier(request.app.state.nli, settings)


Verifier = Annotated[AnswerVerifier | None, Depends(get_verifier)]
