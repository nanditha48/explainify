"""
Execution traces (Part 2, Milestone 1): what actually ran for one request, stage by stage, for
"Under the Hood".

    browser ──► X-Explainify-Trace: 1 ──► middleware (main.py) opens a Trace and its root span
            ──► code that runs opens spans:   with span("prompt.construction", ...):
                  each span: id, parent, name, start/end, duration, status, safe metadata,
                  error CODE (never a message), and a code reference (module:qualname)
            ──► the response carries X-Explainify-Trace-Id
            ──► GET /api/traces/{id} returns the sanitised trace (in memory, 30 min, ≤ 200)

ONLY WHAT RAN. A span exists because the code inside it ran: there is no list of "expected"
stages anywhere, so a stage that didn't execute cannot appear. A span whose code raised is
`error`; one still open when the request ended (the client went away) is `incomplete`.

OPT-IN. Without the header there is no Trace, `span()` is a no-op, and the request is exactly the
one it was before (nothing is stored, no header is added).

SANITISED AT THE DOOR. Metadata passes through `clean_meta` when it is recorded, so the trace never
holds unsafe values, not even internally, and again when it is serialised:
  * keys: lower_snake_case only, and none whose words name content or credentials (question,
    answer, topic, passage, prompt text, token, session, password, url, ...);
  * values: numbers, booleans, None, short identifier-like strings (no spaces, ≤ 64 chars, no
    credentials in URLs), or short lists of those. Anything else becomes "<redacted>".
So prompts, answers, document passages, preference values, session tokens, credentials and
environment variables cannot be written into a trace by mistake; tests/test_tracing.py checks
real requests for the text that was sent.

NOT AUTHENTICATION. A trace id is 128 random bits and works as a capability, nothing more. When
the request carried a learner session header, the trace is bound to it (its hash) and only that
session can read it; Explainify still has no accounts and listens on localhost only.
"""

import asyncio
import math
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

TRACE_HEADER = "X-Explainify-Trace"
TRACE_ID_HEADER = "X-Explainify-Trace-Id"
TRACE_ID_PATTERN = re.compile(r"[0-9a-f]{32}")

# The routes that can be traced: (POST path pattern, route template, operation). Every other route
# ignores the header. The template, never the raw path, is what a trace records.
TRACED_ROUTES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"/api/explain"), "/api/explain", "explain"),
    (re.compile(r"/api/quiz"), "/api/quiz", "quiz"),
    (re.compile(r"/api/documents/\d{1,18}/ask"), "/api/documents/{document_id}/ask", "ask"),
    (re.compile(r"/api/documents/\d{1,18}/search"), "/api/documents/{document_id}/search", "search"),
)


def traced_route(path: str) -> tuple[str, str] | None:
    """(route template, operation) for a traceable path, else None."""
    for pattern, template, operation in TRACED_ROUTES:
        if pattern.fullmatch(path):
            return template, operation
    return None

REDACTED = "<redacted>"
MAX_LIST_ITEMS = 50
MAX_STRING_CHARS = 64
MAX_SPANS = 500  # a guard rail: a runaway loop can't grow a trace without bound

_KEY = re.compile(r"[a-z][a-z0-9_]{0,47}")
_SAFE_STRING = re.compile(r"[A-Za-z0-9_.:+\-/{}]*")
_URL_CREDENTIALS = re.compile(r"://[^/\s:@]*:[^@\s]*@")
# Words that name content or secrets. A key containing one as a word is never recorded, whatever
# its value: `prompt_tokens` is fine (the word is "tokens"), `token` or `session_id` is not.
FORBIDDEN_KEY_WORDS = frozenset({
    "question", "answer", "topic", "passage", "passages", "content", "text", "excerpt", "prompt",
    "system", "user", "preference", "value", "values", "token", "session", "password", "passwd",
    "secret", "credential", "credentials", "key", "url", "dsn", "env", "environment", "cookie",
    "authorization", "auth", "email", "name",
})


def clean_value(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    if isinstance(value, str):
        ok = (len(value) <= MAX_STRING_CHARS and _SAFE_STRING.fullmatch(value) is not None
              and not _URL_CREDENTIALS.search(value))
        return value if ok else REDACTED
    if isinstance(value, (list, tuple)) and len(value) <= MAX_LIST_ITEMS:
        return [clean_value(v) if not isinstance(v, (list, tuple, dict)) else REDACTED for v in value]
    return REDACTED


def key_allowed(key: str) -> bool:
    return bool(_KEY.fullmatch(key)) and not (set(key.split("_")) & FORBIDDEN_KEY_WORDS)


def _numeric(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float))


def clean_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """The safe part of `meta`. Malformed keys are dropped. A key that names content or a secret
    (`topic_chars`, `prompt_tokens`, `system_chars`) may carry a number or a boolean, never a
    string or a list: a one-word topic or a session token would pass the value check, so for those
    keys strings are dropped outright. Other unsafe values become "<redacted>"."""
    out = {}
    for k, v in meta.items():
        if not (isinstance(k, str) and _KEY.fullmatch(k)):
            continue
        if set(k.split("_")) & FORBIDDEN_KEY_WORDS:
            if _numeric(v):
                out[k] = clean_value(v)
            continue
        out[k] = clean_value(v)
    return out


def code_allowed(code: str) -> bool:
    """Error codes are written by us (llm_timeout, session_not_found): format only."""
    return isinstance(code, str) and bool(_KEY.fullmatch(code))


def error_code(exc: BaseException) -> str:
    """A stable code for an exception, never its message (messages can quote input)."""
    code = getattr(exc, "code", None)  # AppError and its subclasses
    if code_allowed(code):
        return code
    if type(exc).__name__ == "ValidationError":  # pydantic: the model's output broke the contract
        return "invalid_output"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, asyncio.CancelledError):  # stopped from outside (a time limit), not a fault
        return "cancelled"
    return "internal_error"


# --- Spans and traces ---------------------------------------------------------------------------


@dataclass
class Span:
    id: str
    parent_id: str | None
    name: str
    start: float  # perf_counter seconds
    code_ref: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    end: float | None = None
    status: str = "running"  # running → ok | error | incomplete
    error: str | None = None

    def annotate(self, **meta: Any) -> None:
        self.meta.update(clean_meta(meta))

    def fail(self, code: str, **meta: Any) -> None:
        """Mark this span failed without an exception (e.g. an attempt that was retried)."""
        self.status = "error"
        self.error = code if code_allowed(code) else "internal_error"
        self.annotate(**meta)


class _NoSpan:
    """What `span()` yields when the request isn't traced: accepts and ignores everything."""

    def annotate(self, **meta: Any) -> None:
        pass

    def fail(self, code: str, **meta: Any) -> None:
        pass


NO_SPAN = _NoSpan()


class Trace:
    def __init__(self, operation: str, request_id: str, session_hash: str | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.trace_id = secrets.token_hex(16)
        self.request_id = request_id
        self.operation = operation
        self.session_hash = session_hash
        self.started_at = datetime.now(UTC)
        self._clock = clock
        self.t0 = clock()
        self.spans: list[Span] = []
        self.http_status: int | None = None
        self.error_code: str | None = None
        self.finished_at: float | None = None  # perf_counter
        self.route_template: str | None = None
        self._lock = threading.Lock()

    def now(self) -> float:
        return self._clock()

    def open(self, name: str, parent_id: str | None, code_ref: str | None, meta: dict[str, Any],
             start: float | None = None) -> Span | None:
        with self._lock:
            if len(self.spans) >= MAX_SPANS:
                return None
            s = Span(id=f"s{len(self.spans) + 1}", parent_id=parent_id, name=name,
                     start=self.now() if start is None else start, code_ref=code_ref, meta=clean_meta(meta))
            self.spans.append(s)
            return s

    def root(self) -> Span | None:
        return self.spans[0] if self.spans else None

    def finish(self, http_status: int | None) -> None:
        """`http_status`: None for a trace that is not an HTTP request (an MCP tool call)."""
        self.http_status = http_status
        self.finished_at = self.now()
        for s in self.spans:
            if s.end is None:
                s.end = self.finished_at
                if s.status == "running":
                    s.status = "incomplete"

    def to_public(self) -> dict[str, Any]:
        """The trace as the API returns it. Values are cleaned again (defence in depth)."""
        end = self.finished_at if self.finished_at is not None else self.now()

        def ms(t: float) -> float:
            return round((t - self.t0) * 1000, 2)

        def iso(t: float) -> str:
            return datetime.fromtimestamp(self.started_at.timestamp() + (t - self.t0), UTC).isoformat(
                timespec="milliseconds")

        return {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "operation": self.operation,
            "started_at": self.started_at.isoformat(timespec="milliseconds"),
            "duration_ms": ms(end),
            "outcome": {
                "status": "ok" if self.error_code is None and (self.http_status is None or self.http_status < 400)
                else "error",
                "http_status": self.http_status,
                "error_code": self.error_code,
            },
            "spans": [
                {
                    "id": s.id, "parent_id": s.parent_id, "name": s.name, "status": s.status,
                    "started_at": iso(s.start), "start_ms": ms(s.start),
                    "end_ms": ms(s.end if s.end is not None else end),
                    "duration_ms": round(((s.end if s.end is not None else end) - s.start) * 1000, 2),
                    "meta": clean_meta(s.meta), "error": {"code": s.error} if s.error else None,
                    "code_ref": s.code_ref,
                }
                for s in self.spans
            ],
        }


def ranking(candidates: Any, method: str, limit: int = 20) -> dict[str, Any]:
    """A ranked list as a trace records it: how many, and the chunk ids with this method's scores,
    in rank order (numbers only: never the passages)."""
    items = list(candidates)
    return {"hits": len(items), "chunk_ids": [c.chunk_id for c in items[:limit]],
            "scores": [round(float(c.scores[method]), 4) for c in items[:limit] if method in c.scores]}


# --- The current trace and span ---------------------------------------------------------------

_trace: ContextVar[Trace | None] = ContextVar("explainify_trace", default=None)
_span: ContextVar[str | None] = ContextVar("explainify_span", default=None)


def current_trace() -> Trace | None:
    return _trace.get()


def active() -> bool:
    return _trace.get() is not None


@contextmanager
def trace_scope(trace: Trace, root_name: str = "request", code_ref: str | None = None,
                **meta: Any) -> Iterator[Trace]:
    """Bind `trace` to the current task and open its root span (closed by `Trace.finish`)."""
    root = trace.open(root_name, None, code_ref, meta)
    t1 = _trace.set(trace)
    t2 = _span.set(root.id if root else None)
    try:
        yield trace
    finally:
        _span.reset(t2)
        _trace.reset(t1)


@contextmanager
def span(name: str, *, code_ref: str | None = None, **meta: Any) -> Iterator[Span | _NoSpan]:
    """Record one stage, if the request is traced. The span is `ok` when the block finishes,
    `error` (with a code) when it raises; the exception is never swallowed."""
    trace = _trace.get()
    if trace is None:
        yield NO_SPAN
        return
    s = trace.open(name, _span.get(), code_ref, meta)
    if s is None:
        yield NO_SPAN
        return
    token = _span.set(s.id)
    try:
        yield s
    except BaseException as exc:
        if s.status != "error":
            s.status, s.error = "error", error_code(exc)
        raise
    else:
        if s.status == "running":
            s.status = "ok"
    finally:
        s.end = trace.now()
        _span.reset(token)


def annotate(**meta: Any) -> None:
    """Add measurements to the innermost open span, if traced."""
    trace, span_id = _trace.get(), _span.get()
    if trace is None or span_id is None:
        return
    for s in reversed(trace.spans):
        if s.id == span_id:
            s.annotate(**meta)
            return


def mark(name: str, *, code_ref: str | None = None, **meta: Any) -> None:
    """Record a decision made at this moment (a span of ~zero duration), if traced."""
    with span(name, code_ref=code_ref, **meta):
        pass


def record_since_start(name: str, *, status: str = "ok", error: str | None = None,
                       code_ref: str | None = None, **meta: Any) -> None:
    """A span from the start of the trace until now: used for request validation, which FastAPI
    performs before any of our code runs (the route function starting means it passed)."""
    trace = _trace.get()
    if trace is None:
        return
    s = trace.open(name, _span.get(), code_ref, meta, start=trace.t0)
    if s is None:
        return
    s.end = trace.now()
    s.status = status
    s.error = error


def record_error(code: str) -> None:
    trace = _trace.get()
    if trace is not None and code_allowed(code):
        trace.error_code = code


# --- Owners of traces that don't start with an HTTP request -----------------------------------

_owner: ContextVar[str | None] = ContextVar("explainify_trace_owner", default=None)


@contextmanager
def owned_by(session_hash: str | None) -> Iterator[None]:
    """Traces started inside this block (the in-process MCP server's tool calls) are bound to
    `session_hash`, as an HTTP request's are bound to its session header."""
    token = _owner.set(session_hash)
    try:
        yield
    finally:
        _owner.reset(token)


def current_owner() -> str | None:
    return _owner.get()


# --- Storage ------------------------------------------------------------------------------------


class TraceStore:
    """Finished traces in memory: at most `max_traces`, each kept `ttl_seconds` after it finished.
    Restarting the server empties it. Safe to use from several threads."""

    def __init__(self, max_traces: int = 200, ttl_seconds: float = 1800.0,
                 clock: Callable[[], float] = time.monotonic):
        self.max_traces = max_traces
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, Trace]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            self._expire()
            return len(self._items)

    def put(self, trace: Trace) -> None:
        with self._lock:
            self._expire()
            self._items[trace.trace_id] = (self._clock(), trace)
            self._items.move_to_end(trace.trace_id)
            while len(self._items) > self.max_traces:
                self._items.popitem(last=False)

    def get(self, trace_id: str, session_hash: str | None) -> Trace | None:
        """The trace, or None if it doesn't exist, has expired, or belongs to another session
        (the same None for all three, so the answer reveals nothing)."""
        if not TRACE_ID_PATTERN.fullmatch(trace_id or ""):
            return None
        with self._lock:
            self._expire()
            item = self._items.get(trace_id)
        if item is None:
            return None
        trace = item[1]
        if trace.session_hash is not None and not secrets.compare_digest(trace.session_hash, session_hash or ""):
            return None
        return trace

    def _expire(self) -> None:
        cutoff = self._clock() - self.ttl_seconds
        while self._items:
            oldest_id, (stored, _) = next(iter(self._items.items()))
            if stored >= cutoff:
                break
            del self._items[oldest_id]
