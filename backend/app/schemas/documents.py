"""Schemas for /api/documents. Same pattern as Phase 2: API contracts plus one LLM contract."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from pydantic_core import PydanticCustomError

from app.schemas.common import ApiModel
from app.services.retrieval.types import RetrievalMode

QUESTION_MIN_LENGTH = 3
QUESTION_MAX_LENGTH = 500


class DocumentStatus(StrEnum):
    PROCESSING = "processing"  # uploaded; text extraction / chunking / embedding in progress
    READY = "ready"  # searchable
    FAILED = "failed"  # see `error`


class DocumentOut(ApiModel):
    id: int
    filename: str
    status: DocumentStatus
    error: str | None = None
    title: str | None = None
    size_bytes: int
    page_count: int
    pages_with_text: int | None = None
    chunk_count: int
    embedding_model: str
    uploaded_at: datetime
    processed_at: datetime | None = None


def _clean_question(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    question = " ".join(value.split())
    if len(question) < QUESTION_MIN_LENGTH:
        raise PydanticCustomError("question_too_short", "Type a question about the document.")
    if len(question) > QUESTION_MAX_LENGTH:
        raise PydanticCustomError(
            "question_too_long", f"Keep the question under {QUESTION_MAX_LENGTH} characters."
        )
    return question


class AskRequest(ApiModel):
    question: str
    retrieval_mode: RetrievalMode | None = Field(
        default=None, description="Override the server's default retrieval mode (for experiments)."
    )

    _question = field_validator("question", mode="before")(_clean_question)


class RetrievalScores(ApiModel):
    """Each method's score for a chunk, on that method's own scale (null = not scored by it)."""

    dense: float | None = Field(default=None, description="Cosine similarity, -1..1.")
    bm25: float | None = Field(default=None, description="BM25 score, 0..∞.")
    fusion: float | None = Field(default=None, description="RRF (or normalised) fused score.")
    rerank: float | None = Field(default=None, description="Cross-encoder logit.")


class RetrievalRanks(ApiModel):
    dense: int | None = None
    bm25: int | None = None
    fusion: int | None = None
    rerank: int | None = None


class SourceRef(ApiModel):
    """One retrieved chunk, as shown under the answer."""

    source_number: int = Field(description="The [n] the answer uses to cite this source.")
    chunk_id: int
    chunk_index: int
    page_number: int
    excerpt: str
    similarity: float | None = Field(description="Cosine similarity with the question, if computed.")
    cited: bool = Field(description="Whether the answer actually cites this source.")
    scores: RetrievalScores = Field(default_factory=RetrievalScores)


class RetrievalInfo(ApiModel):
    mode: RetrievalMode = Field(description="The mode actually used.")
    requested_mode: RetrievalMode
    fallback: str | None = Field(default=None, description="Why a simpler mode was used, if it was.")
    retrieved: int = Field(description="Chunks returned by retrieval.")
    relevant: int = Field(description="Of those, how many passed the relevance threshold.")
    dropped_duplicates: int = 0
    dropped_for_budget: int = 0
    timings_ms: dict[str, float] = Field(default_factory=dict)


class AskResponse(ApiModel):
    question: str
    answer: str
    supported: bool = Field(description="False when the document doesn't contain the answer.")
    general_knowledge: str | None = Field(
        default=None, description="Optional background NOT taken from the document."
    )
    document_id: int
    document_name: str
    pages: list[int] = Field(description="Pages the answer is based on, ascending.")
    sources: list[SourceRef]
    model: str | None = Field(default=None, description="None when no LLM call was needed.")
    retrieval: RetrievalInfo | None = None


# --- Retrieval-only search (Phase 4: the comparison panel) --------------------------------------

SEARCH_MAX_TOP_K = 10


class SearchRequest(ApiModel):
    question: str
    modes: list[RetrievalMode] = Field(
        default_factory=lambda: list(RetrievalMode), min_length=1, max_length=4
    )
    top_k: int | None = Field(default=None, ge=1, le=SEARCH_MAX_TOP_K)

    _question = field_validator("question", mode="before")(_clean_question)


class SearchHit(ApiModel):
    rank: int
    chunk_id: int
    chunk_index: int
    page_number: int
    excerpt: str
    relevant: bool = Field(description="Passed this mode's relevance threshold.")
    scores: RetrievalScores
    ranks: RetrievalRanks


class ModeResults(ApiModel):
    mode: RetrievalMode = Field(description="The mode actually used.")
    requested_mode: RetrievalMode
    fallback: str | None = None
    latency_ms: float
    timings_ms: dict[str, float]
    hits: list[SearchHit]


class SearchResponse(ApiModel):
    question: str
    document_id: int
    document_name: str
    results: list[ModeResults]


class RagAnswerDraft(BaseModel):
    """What the LLM must produce. No reasoning field: we never ask for or return chain-of-thought."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answer: Annotated[str, StringConstraints(min_length=1)] = Field(
        description="The answer, using only the sources, citing them like [1]."
    )
    cited_sources: list[int] = Field(
        default_factory=list, max_length=20, description="Numbers of the sources the answer uses."
    )
    supported: bool = Field(description="True only if the sources contain the needed information.")
    general_knowledge: str | None = Field(
        default=None, description="Optional helpful background NOT from the document, else null."
    )
