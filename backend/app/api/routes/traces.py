"""Execution traces for "Under the Hood" (Part 2). Read-only; see app/core/tracing.py."""

from fastapi import APIRouter, Request, Response

from app.api.deps import SessionToken
from app.core.errors import TraceNotFoundError
from app.schemas.common import ErrorResponse
from app.schemas.traces import TraceOut
from app.services.memory.service import hash_token

router = APIRouter(tags=["traces"])


@router.get("/traces/{trace_id}", response_model=TraceOut, responses={404: {"model": ErrorResponse}})
async def get_trace(trace_id: str, request: Request, response: Response, session_token: SessionToken) -> dict:
    """What actually ran for a request that sent `X-Explainify-Trace: 1`, stage by stage.

    A trace id is not authentication: it is a hard-to-guess handle that lasts 30 minutes. A trace
    recorded with a learner session header can only be read with the same header. Traces hold no
    prompts, answers, passages, preferences or tokens: only stage names, timings, statuses, error
    codes and numbers."""
    trace = request.app.state.trace_store.get(trace_id, hash_token(session_token) if session_token else None)
    if trace is None:
        raise TraceNotFoundError("That trace isn't available. Traces last 30 minutes and only for the browser "
                                 "that made the request.")
    response.headers["Cache-Control"] = "no-store"
    return trace.to_public()
