"""
Observability (Phase 5, Stage 5): request ids, per-request counters, and structured events.

    request ──► middleware: request id (new, or the client's X-Request-ID if it is well formed)
            ──► every log line of that request carries it ([req=…] in text, "request_id" in JSON)
            ──► the LLM client adds each call's token counts and time to the request's stats
            ──► services emit ONE structured event per unit of work:
                  ask      document answers: path, stage timings, retrieval, verification, memory
                  explain  explanations: style, follow-up intent, personalisation, memory
                  mcp_tool MCP calls: tool, outcome, time
                  request  every HTTP request: route template, status, time, LLM calls and tokens
                  error    an application error: code and status (never its message)
            ──► the response carries X-Request-ID, so a learner's "it failed" can be found in the log

Privacy rule for events: identifiers are fingerprints, text is never logged. Fields are numbers,
enums, booleans, fingerprints and route templates (/api/documents/{document_id}/ask, not the
path). `unsafe_fields` (used by `emit`) is a guard rail for that rule: a string field longer than 64 characters or
containing a space is redacted, which stops sentences (questions, answers, preferences, PDF text)
from being logged by mistake. It can't stop a one-word topic passed as a field; that is what the
privacy tests are for (tests/test_observability.py searches real log output for the text sent).
A redacted field is named in a warning; logging never fails a request.

EXPLAINIFY_LOG_FORMAT=json writes one JSON object per line (for jq or a log tool); text, the
default, writes the same fields as key=value.
"""

import json
import logging
import re
import secrets
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

REQUEST_ID_HEADER = "X-Request-ID"
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{8,64}")
MAX_FIELD_CHARS = 64

_request_id: ContextVar[str | None] = ContextVar("explainify_request_id", default=None)
_stats: ContextVar["RequestStats | None"] = ContextVar("explainify_request_stats", default=None)


def new_request_id() -> str:
    return secrets.token_hex(8)


def accept_request_id(value: str | None) -> str:
    """The client's id if it is well formed (so a caller can correlate), otherwise a new one.
    Never trusted for anything but correlation."""
    return value if value and _VALID_REQUEST_ID.fullmatch(value) else new_request_id()


def current_request_id() -> str | None:
    return _request_id.get()


@dataclass
class LlmCall:
    model: str
    prompt_tokens: int
    output_tokens: int
    ms: float


@dataclass
class RequestStats:
    started: float = field(default_factory=time.perf_counter)
    llm: list[LlmCall] = field(default_factory=list)

    def summary(self) -> dict[str, int | float]:
        return {
            "llm_calls": len(self.llm),
            "prompt_tokens": sum(c.prompt_tokens for c in self.llm),
            "output_tokens": sum(c.output_tokens for c in self.llm),
            "llm_ms": round(sum(c.ms for c in self.llm), 1),
        }


class RequestScope:
    """Binds a request id and fresh stats to the current task (HTTP request or MCP tool call)."""

    def __init__(self, request_id: str | None = None):
        self.request_id = request_id or new_request_id()
        self.stats = RequestStats()

    def __enter__(self) -> "RequestScope":
        self._tokens = (_request_id.set(self.request_id), _stats.set(self.stats))
        return self

    def __exit__(self, *exc: object) -> None:
        _request_id.reset(self._tokens[0])
        _stats.reset(self._tokens[1])


def current_stats() -> RequestStats | None:
    return _stats.get()


def record_llm_call(model: str, prompt_tokens: int, output_tokens: int, ms: float) -> None:
    stats = _stats.get()
    if stats is not None:
        stats.llm.append(LlmCall(model, prompt_tokens, output_tokens, ms))


# --- Events -------------------------------------------------------------------------------------


REDACTED = "<redacted>"


def unsafe_fields(fields: dict[str, Any], prefix: str = "") -> list[str]:
    """The names of fields that could carry free text: a string longer than 64 characters or
    containing a space, or a value that isn't a number, boolean, short string, list or dict."""
    found = []
    for key, value in fields.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            found += unsafe_fields(value, f"{name}.")
        elif isinstance(value, (list, tuple)):
            found += unsafe_fields({f"{key}[{i}]": v for i, v in enumerate(value)}, prefix)
        elif isinstance(value, str) and (len(value) > MAX_FIELD_CHARS or " " in value):
            found.append(name)
        elif value is not None and not isinstance(value, (str, int, float, bool)):
            found.append(name)
    return found


def _redact(fields: dict[str, Any], unsafe: set[str], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in fields.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out[key] = _redact(value, unsafe, f"{name}.")
        elif isinstance(value, (list, tuple)):
            out[key] = [REDACTED if f"{prefix}{key}[{i}]" in unsafe else v for i, v in enumerate(value)]
        else:
            out[key] = REDACTED if name in unsafe else value
    return out


def emit(logger: logging.Logger, event: str, level: int = logging.INFO, *, label: str | None = None,
         **fields: Any) -> None:
    """Log one structured event. Text format: `label k=v k=v` (label defaults to the event name,
    so existing log lines such as `MCP tool=… outcome=…` keep their wording); JSON format: the
    event name and the fields.

    A field that fails the free-text check is replaced by <redacted> and reported by name: logging
    must never fail a request, and must never write the text either."""
    unsafe = unsafe_fields(fields)
    if unsafe:
        fields = _redact(fields, set(unsafe))
        logging.getLogger(__name__).warning("event %s: field(s) %s redacted (possible free text)",
                                            event, ",".join(unsafe))
    logger.log(level, "%s %s", label or event, _render(fields), extra={"event": event, "fields": fields})


def _render(fields: dict[str, Any], prefix: str = "") -> str:
    parts = []
    for key, value in fields.items():
        if isinstance(value, dict):
            parts.append(_render(value, f"{prefix}{key}."))
        elif isinstance(value, (list, tuple)):
            parts.append(f"{prefix}{key}={','.join(str(v) for v in value) or '-'}")
        elif value is not None:
            parts.append(f"{prefix}{key}={'-' if value == '' else value}")
    return " ".join(p for p in parts if p)


# --- Logging setup ------------------------------------------------------------------------------


class RequestIdFilter(logging.Filter):
    """Adds the current request id to every record (on handlers, so third-party loggers get it too)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get() or "-"
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        body: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname.lower(),
            "logger": record.name,
            "request_id": getattr(record, "request_id", None),
        }
        if event := getattr(record, "event", None):
            body["event"] = event
            body.update(getattr(record, "fields", {}))
        else:
            body["message"] = record.getMessage()
        if record.exc_info:
            body["exception"] = self.formatException(record.exc_info)
        return json.dumps(body, default=str)


TEXT_FORMAT = "%(levelname)s %(name)s [req=%(request_id)s]: %(message)s"


def configure_logging(log_format: str = "text", stream: Any = None) -> None:
    """Root logging for the API and the MCP server. Idempotent: reconfiguring replaces the handler."""
    handler = logging.StreamHandler(stream)
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JsonFormatter() if log_format == "json" else logging.Formatter(TEXT_FORMAT))
    root = logging.getLogger()
    for old in [h for h in root.handlers if getattr(h, "_explainify", False)]:
        root.removeHandler(old)
    handler._explainify = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(logging.INFO)
