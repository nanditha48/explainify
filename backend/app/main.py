"""
Explainify API.

Run it:  uvicorn app.main:app --reload      (from the backend/ folder, with the venv active)
Docs:    http://localhost:8000/docs         (interactive Swagger UI generated from the schemas)
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import documents, explain, health, memory, quiz
from app.core.config import get_settings
from app.core.errors import AppError, validation_message
from app.core.observability import REQUEST_ID_HEADER, RequestScope, accept_request_id, configure_logging, emit
from app.services.container import app_services
from app.services.memory.service import SESSION_HEADER, RedactConversationIds

configure_logging(get_settings().log_format)
logger = logging.getLogger("explainify")
# Stage 4: request paths can carry conversation ids; the access log gets their fingerprints.
logging.getLogger("uvicorn.access").addFilter(RedactConversationIds())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (before `yield`) and once at shutdown (after). The shared services are
    built in services/container.py, which the MCP server uses too."""
    async with app_services(get_settings()) as services:
        # The FastAPI dependencies (api/deps.py) and the tests read these from app.state.
        app.state.http = services.http
        app.state.db = services.db
        app.state.embedder = services.embedder
        app.state.bm25_cache = services.bm25_cache
        app.state.reranker = services.reranker
        app.state.nli = services.nli
        yield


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
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", SESSION_HEADER, REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        """Stage 5: a request id for every request (in every log line and the X-Request-ID
        response header), and one `request` event with the route TEMPLATE, never the raw path."""
        with RequestScope(accept_request_id(request.headers.get(REQUEST_ID_HEADER))) as scope:
            status = 500
            try:
                response = await call_next(request)
                status = response.status_code
                response.headers[REQUEST_ID_HEADER] = scope.request_id
                return response
            finally:
                if request.url.path.startswith(f"{API_PREFIX}/"):
                    emit(logger, "request", method=request.method,
                         route=_route_template(request), status=status,
                         ms=round((time.perf_counter() - scope.stats.started) * 1000, 1),
                         **scope.stats.summary())

    @app.exception_handler(AppError)  # LLM, upload, document, database and embedding errors
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        # The code and status only: messages can quote what was sent (a style, a preference).
        emit(logger, "error", logging.WARNING, code=exc.code, status=exc.status_code)
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        # A bug, not a user or model problem: log the traceback, but don't leak it to the client.
        logger.exception("Unhandled error", exc_info=exc)
        return _error(500, "internal_error", "Something went wrong on the server. Please try again.")

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        emit(logger, "error", logging.INFO, code="invalid_request", status=422)  # never the input
        return _error(422, "invalid_request", validation_message(exc.errors()))

    for module in (explain, quiz, health, documents, memory):
        app.include_router(module.router, prefix=API_PREFIX)
    return app


API_PREFIX = "/api"


def _route_template(request: Request) -> str:
    """The matched route's template (/api/documents/{document_id}/ask), never the raw path, which
    carries ids. FastAPI dispatches an included router lazily, so the route in the scope is the
    router's own (no prefix); every API router is included under API_PREFIX."""
    path = getattr(request.scope.get("route"), "path", None)
    if path is None:
        return "unmatched"
    return path if path.startswith(f"{API_PREFIX}/") else f"{API_PREFIX}{path}"


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


app = create_app()
