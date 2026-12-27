from fastapi import APIRouter

from app.api.deps import LLM, AppSettings, Memory, SessionToken
from app.core import tracing
from app.schemas.common import ErrorResponse
from app.schemas.explanation import ExplainRequest, Explanation
from app.services.memory.explain import explain_with_memory

router = APIRouter(tags=["explanations"])

_ERRORS = {code: {"model": ErrorResponse} for code in (404, 409, 410, 422, 502, 503, 504)}


@router.post("/explain", response_model=Explanation, responses=_ERRORS)
async def explain(
    body: ExplainRequest, llm: LLM, memory: Memory, settings: AppSettings, session_token: SessionToken
) -> Explanation:
    """
    Explain a topic in the chosen style using the local LLM.

    By the time this function runs, FastAPI has already parsed the JSON body and validated it
    against `ExplainRequest`; invalid input never reaches this line (it gets a 422 instead).

    Stage 4: with `conversationId`, follow-ups ("make it simpler", "compare the two") refer to
    that conversation; with the X-Explainify-Session header and memory on, saved preferences shape
    the explanation. With neither, this is the request it always was.
    """
    # Reaching this line means FastAPI parsed and validated the body (traced requests only).
    tracing.record_since_start("request.validation", code_ref="app.schemas.explanation:ExplainRequest",
                               fields_provided=sorted(body.model_fields_set))
    return await explain_with_memory(llm, body, memory, settings, session_token)
