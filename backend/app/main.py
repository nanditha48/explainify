"""
Explainify API.

Run it:  uvicorn app.main:app --reload      (from the backend/ folder, with the venv active)
Docs:    http://localhost:8000/docs         (interactive Swagger UI generated from the schemas)
"""

import logging
import time
from contextlib import asynccontextmanager, nullcontext

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import documents, explain, health, memory, quiz, traces
from app.core import tracing
from app.core.config import Settings, get_settings
from app.core.errors import AppError, validation_message
from app.core.observability import REQUEST_ID_HEADER, RequestScope, accept_request_id, configure_logging, emit
from app.services.container import app_services
from app.services.memory.service import SESSION_HEADER, RedactConversationIds, hash_token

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
        allow_headers=["Content-Type", SESSION_HEADER, REQUEST_ID_HEADER, tracing.TRACE_HEADER],
        expose_headers=[REQUEST_ID_HEADER, tracing.TRACE_ID_HEADER],
    )
    # Part 2: finished execution traces, in memory only (core/tracing.py).
    app.state.trace_store = tracing.TraceStore(settings.trace_store_size, settings.trace_ttl_minutes * 60)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        """Stage 5: a request id for every request (in every log line and the X-Request-ID
        response header), and one `request` event with the route TEMPLATE, never the raw path."""
        with RequestScope(accept_request_id(request.headers.get(REQUEST_ID_HEADER))) as scope:
            trace = _start_trace(request, scope.request_id, settings)
            scoped = tracing.trace_scope(trace, code_ref="app.main:create_app", method=request.method,
                                         route=trace.route_template) if trace else nullcontext()
            with scoped:
                status = 500
                try:
                    response = await call_next(request)
                    status = response.status_code
                    response.headers[REQUEST_ID_HEADER] = scope.request_id
                    if trace is not None:
                        response.headers[tracing.TRACE_ID_HEADER] = trace.trace_id
                    return response
                finally:
                    if trace is not None:
                        _finish_trace(request, trace, status)
                    if request.url.path.startswith(f"{API_PREFIX}/"):
                        emit(logger, "request", method=request.method,
                             route=_route_template(request), status=status,
                             ms=round((time.perf_counter() - scope.stats.started) * 1000, 1),
                             **scope.stats.summary())

    @app.exception_handler(AppError)  # LLM, upload, document, database and embedding errors
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        # The code and status only: messages can quote what was sent (a style, a preference).
        emit(logger, "error", logging.WARNING, code=exc.code, status=exc.status_code)
        tracing.record_error(exc.code)
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        # A bug, not a user or model problem: log the traceback, but don't leak it to the client.
        logger.exception("Unhandled error", exc_info=exc)
        tracing.record_error("internal_error")
        return _error(500, "internal_error", "Something went wrong on the server. Please try again.")

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        emit(logger, "error", logging.INFO, code="invalid_request", status=422)  # never the input
        # Traced requests: validation is the stage that failed. Error types only (missing,
        # string_too_short, ...), never the input or the field locations (a location can be a key
        # the client invented).
        tracing.record_since_start("request.validation", status="error", error="invalid_request",
                                   code_ref="fastapi.exceptions:RequestValidationError",
                                   error_count=len(exc.errors()),
                                   error_types=[str(e.get("type")) for e in exc.errors()][:10])
        tracing.record_error("invalid_request")
        return _error(422, "invalid_request", validation_message(exc.errors()))

    for module in (explain, quiz, health, documents, memory, traces):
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


def _start_trace(request: Request, request_id: str, settings: Settings) -> tracing.Trace | None:
    """A trace only for a traceable route that asked for one (X-Explainify-Trace: 1)."""
    route = tracing.traced_route(request.url.path)
    if not (settings.tracing_enabled and route and request.method == "POST"
            and request.headers.get(tracing.TRACE_HEADER, "").strip() == "1"):
        return None
    token = (request.headers.get(SESSION_HEADER) or "").strip()
    trace = tracing.Trace(route[1], request_id, hash_token(token) if token else None)
    trace.route_template = route[0]
    return trace


def _finish_trace(request: Request, trace: tracing.Trace, status: int) -> None:
    root = trace.root()
    if root is not None:
        root.end = trace.now()
        root.annotate(http_status=status)
        if status < 400:
            root.status = "ok"
        else:
            root.fail(trace.error_code or "internal_error")
    trace.finish(status)
    request.app.state.trace_store.put(trace)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


app = create_app()
