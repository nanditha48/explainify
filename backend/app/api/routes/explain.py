from fastapi import APIRouter

from app.api.deps import LLM
from app.schemas.common import ErrorResponse
from app.schemas.explanation import ExplainRequest, Explanation
from app.services.explanation_service import generate_explanation

router = APIRouter(tags=["explanations"])

_ERRORS = {code: {"model": ErrorResponse} for code in (422, 502, 503, 504)}


@router.post("/explain", response_model=Explanation, responses=_ERRORS)
async def explain(body: ExplainRequest, llm: LLM) -> Explanation:
    """
    Explain a topic in the chosen style using the local LLM.

    By the time this function runs, FastAPI has already parsed the JSON body and validated it
    against `ExplainRequest`; invalid input never reaches this line (it gets a 422 instead).
    """
    return await generate_explanation(llm, body)
