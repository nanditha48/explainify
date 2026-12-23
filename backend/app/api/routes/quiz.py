from fastapi import APIRouter

from app.api.deps import LLM
from app.schemas.common import ErrorResponse
from app.schemas.quiz import Quiz, QuizRequest
from app.services.explanation_service import generate_quiz

router = APIRouter(tags=["quizzes"])

_ERRORS = {code: {"model": ErrorResponse} for code in (422, 502, 503, 504)}


@router.post("/quiz", response_model=Quiz, responses=_ERRORS)
async def quiz(body: QuizRequest, llm: LLM) -> Quiz:
    """Generate a ~5-question multiple-choice quiz grounded in the given explanation."""
    return await generate_quiz(llm, body)
