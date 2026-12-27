"""
Application errors. Every error carries its HTTP status and a stable machine-readable `code`;
one handler in main.py turns any AppError into {"error": {"code": ..., "message": ...}}, and the
Angular app shows `message` to the learner. So `message` must always be safe and actionable.
The MCP server (app/mcp_server) reports errors with the same codes and messages.
"""

from collections.abc import Sequence
from typing import Any

# Validation errors whose message is already written for end users (no field prefix needed).
FRIENDLY_ERRORS = {
    "topic_empty", "topic_too_short", "topic_too_long", "style_unsupported",
    "question_too_short", "question_too_long",
}


def validation_message(errors: Sequence[Any]) -> str:
    """Turn Pydantic's list of errors into one readable sentence (REST 422s and MCP tool errors)."""
    parts = []
    for err in errors:
        if err["type"] in FRIENDLY_ERRORS:
            parts.append(err["msg"])
            continue
        field = ".".join(str(p) for p in err["loc"] if p != "body") or "body"
        parts.append(f"{field}: {err['msg']}")
    return " ".join(parts) or "The request was invalid."


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


# --- Uploads ----------------------------------------------------------------------------------


class UnsupportedFileTypeError(AppError):
    status_code = 415  # Unsupported Media Type
    code = "unsupported_file_type"


class FileTooLargeError(AppError):
    status_code = 413  # Content Too Large
    code = "file_too_large"


class InvalidPdfError(AppError):
    status_code = 422  # the bytes arrived fine, but they aren't a usable PDF
    code = "invalid_pdf"


# --- Documents --------------------------------------------------------------------------------


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"


class DocumentNotReadyError(AppError):
    status_code = 409  # Conflict: the request is valid, but not in the document's current state
    code = "document_not_ready"


# --- Infrastructure ---------------------------------------------------------------------------


class DatabaseUnavailableError(AppError):
    status_code = 503
    code = "database_unavailable"


class SchemaMismatchError(AppError):
    status_code = 500
    code = "schema_mismatch"


class EmbeddingModelError(AppError):
    status_code = 503
    code = "embedding_unavailable"


class RerankerError(AppError):
    """The cross-encoder couldn't be loaded or failed. Retrieval falls back to hybrid order."""

    status_code = 503
    code = "reranker_unavailable"


# --- Memory (Phase 5, Stage 4) ----------------------------------------------------------------


class MemoryDisabledError(AppError):
    status_code = 409
    code = "memory_disabled"


class SessionNotFoundError(AppError):
    """No such learner session, or it expired. The client starts a new one."""
    status_code = 404
    code = "session_not_found"


class ConversationNotFoundError(AppError):
    """No such conversation, or not this session's: the same answer, so ids can't be probed."""
    status_code = 404
    code = "conversation_not_found"


class ConversationExpiredError(AppError):
    status_code = 410  # Gone: it existed, but its retention period has passed
    code = "conversation_expired"


class ConversationMismatchError(AppError):
    """An explanation conversation used for a document, or one document's conversation for another."""
    status_code = 409
    code = "conversation_mismatch"


class NothingToFollowUpError(AppError):
    """"Make it simpler" with no earlier explanation in the conversation."""
    status_code = 422
    code = "nothing_to_follow_up"


class InvalidPreferenceError(AppError):
    status_code = 422
    code = "invalid_preference"


class PreferenceNotFoundError(AppError):
    status_code = 404
    code = "preference_not_found"


class MemoryOffError(AppError):
    """Saving a preference while the learner has persistent memory turned off."""
    status_code = 409
    code = "memory_off"


class VerifierError(AppError):
    """The NLI verification model couldn't be loaded or failed. Answers are then marked unverified."""

    status_code = 503
    code = "verifier_unavailable"


# --- Execution traces (Part 2) ------------------------------------------------------------------


class TraceNotFoundError(AppError):
    """No such trace for this browser: never recorded, expired, evicted, or another session's.
    One error for all of these, so the answer reveals nothing about other traces."""

    status_code = 404
    code = "trace_not_found"
