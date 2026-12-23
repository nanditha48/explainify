from fastapi import APIRouter
from pydantic import BaseModel

from app.api.deps import LLM
from app.services.llm_service import LLMError

router = APIRouter(tags=["health"])


class Health(BaseModel):
    status: str  # "ok" | "degraded"
    ollama_reachable: bool
    model: str
    model_available: bool
    detail: str | None = None


@router.get("/health", response_model=Health)
async def health(llm: LLM) -> Health:
    """Is the backend up, can it reach Ollama, and is the configured model pulled?"""
    try:
        available = await llm.is_model_available()
    except LLMError as exc:
        return Health(status="degraded", ollama_reachable=False, model=llm.model,
                      model_available=False, detail=exc.message)
    return Health(
        status="ok" if available else "degraded",
        ollama_reachable=True,
        model=llm.model,
        model_available=available,
        detail=None if available else f"Run: ollama pull {llm.model}",
    )
