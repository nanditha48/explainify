from fastapi import APIRouter

from app.api.deps import LLM, Memory, SessionToken
from app.core import tracing
from app.schemas.common import ErrorResponse
from app.schemas.quiz import Quiz, QuizRequest
from app.services.explanation_service import generate_quiz
from app.services.memory.explain import soft_profile

router = APIRouter(tags=["quizzes"])

_ERRORS = {code: {"model": ErrorResponse} for code in (422, 502, 503, 504)}


@router.post("/quiz", response_model=Quiz, responses=_ERRORS)
async def quiz(body: QuizRequest, llm: LLM, memory: Memory, session_token: SessionToken) -> Quiz:
    """Generate a ~5-question multiple-choice quiz grounded in the given explanation.
    Without `difficulty`, a saved preferred difficulty is used (memory on), else none."""
    tracing.record_since_start("request.validation", code_ref="app.schemas.quiz:QuizRequest",
                               fields_provided=sorted(body.model_fields_set))
    if body.difficulty is None and session_token:
        _, profile = await soft_profile(memory, session_token)
        if profile and profile.difficulty:
            body = body.model_copy(update={"difficulty": profile.difficulty})
    return await generate_quiz(llm, body)
