"""Schemas for /api/documents. Same pattern as Phase 2: API contracts plus one LLM contract."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator
from pydantic_core import PydanticCustomError

from app.schemas.common import ApiModel
from app.schemas.memory import ConversationRef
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


HISTORY_MAX_TURNS = 3
HISTORY_ANSWER_MAX_CHARS = 1500


class HistoryTurn(ApiModel):
    """An earlier question and answer in the same conversation, sent by the client so follow-ups
    can be rewritten. Untrusted: it is datamarked in the rewrite prompt, and the rewrite guard
    rejects anything it would add that the conversation doesn't contain."""

    question: str
    answer: str = ""

    _question = field_validator("question", mode="before")(_clean_question)

    @field_validator("answer", mode="before")
    @classmethod
    def _trim_answer(cls, value: Any) -> Any:
        # Long answers are cut rather than rejected: only their first part matters for references.
        return " ".join(value.split())[:HISTORY_ANSWER_MAX_CHARS] if isinstance(value, str) else value


class AskRequest(ApiModel):
    question: str
    retrieval_mode: RetrievalMode | None = Field(
        default=None, description="Override the server's default retrieval mode (for experiments)."
    )
    history: list[HistoryTurn] = Field(
        default_factory=list, max_length=HISTORY_MAX_TURNS,
        description="Up to 3 earlier turns, oldest first, for rewriting follow-up questions.",
    )
    diagnostics: bool = Field(default=False, description="Include the full trace (developer tools).")
    conversation_id: uuid.UUID | None = Field(
        default=None, description="Continue this conversation: the server supplies the earlier turns "
        "(instead of `history`) and stores this one.")

    _question = field_validator("question", mode="before")(_clean_question)

    @model_validator(mode="after")
    def _one_source_of_history(self) -> "AskRequest":
        if self.conversation_id is not None and self.history:
            raise ValueError("send either conversationId (the server keeps the history) or history, not both")
        return self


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


class VerificationStatus(StrEnum):
    SUPPORTED = "supported"  # every checked statement is stated by its sources
    PARTIAL = "partial"  # unsupported statements were removed; what's shown is supported
    ABSTAINED = "abstained"  # no answer: see `reason`
    UNVERIFIED = "unverified"  # the verification model was unavailable: only exact checks ran
    NOT_CHECKED = "not_checked"  # verification is turned off


class AbstentionReason(StrEnum):
    NO_RELEVANT_PASSAGES = "no_relevant_passages"  # retrieval found nothing related
    NOT_IN_DOCUMENT = "not_in_document"  # the question names something the document never mentions
    MODEL_ABSTAINED = "model_abstained"  # the LLM said the sources don't answer it
    FAILED_VERIFICATION = "failed_verification"  # its answers weren't supported, even after a retry


class VerificationInfo(ApiModel):
    status: VerificationStatus
    reason: AbstentionReason | None = None
    missing_terms: list[str] = Field(default_factory=list, description="For not_in_document.")
    retries: int = 0
    claims_checked: int = 0
    claims_supported: int = 0
    claims_removed: int = Field(default=0, description="Unsupported statements dropped from a partial answer.")


# --- Diagnostics trace (only when the request sets diagnostics=true) ---------------------------


class StageHit(ApiModel):
    chunk_id: int
    rank: int
    score: float


class CandidateTrace(ApiModel):
    chunk_id: int
    chunk_index: int
    page_number: int
    relevant: bool
    decision: str = Field(description="selected | not_relevant | duplicate | budget")
    scores: RetrievalScores
    ranks: RetrievalRanks


class RetrievalTrace(ApiModel):
    query: str = Field(description="The query retrieval actually used (rewritten, if it was).")
    mode: RetrievalMode
    requested_mode: RetrievalMode
    fallback: str | None = None
    stages: dict[str, list[StageHit]] = Field(
        default_factory=dict, description="Each method's own ranking before fusion and cut-off."
    )
    candidates: list[CandidateTrace] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class RewriteTrace(ApiModel):
    original: str
    rewritten: str | None = None
    decision: str
    trigger: str | None = None
    candidate: str | None = Field(default=None, description="The LLM's proposal, even if rejected.")
    rejected_for: str | None = Field(default=None, description="new_terms | dropped_terms | too_long")
    new_terms: list[str] = Field(default_factory=list, description="Words a rejected proposal added.")
    dropped_terms: list[str] = Field(default_factory=list, description="Exact terms a rejected proposal lost.")
    elapsed_ms: float = 0.0


class CoverageTrace(ApiModel):
    terms: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)


class ClaimTrace(ApiModel):
    text: str
    citations: list[int]
    evidence: list[int] = Field(description="Source numbers the claim was checked against.")
    evidence_from: str
    verdict: str
    entailment: float | None = None
    neutral: float | None = None
    contradiction: float | None = None
    fabricated: list[str] = Field(default_factory=list, description="Numbers/codes not in the evidence.")


class AttemptTrace(ApiModel):
    attempt: int
    answer: str
    model_supported: bool
    cited_sources: list[int]
    status: str = Field(description="Verification status of this draft, or model_abstained.")
    claims: list[ClaimTrace] = Field(default_factory=list)
    verifier_error: str | None = None
    generation_ms: float = 0.0
    verification_ms: float = 0.0


class StepTrace(ApiModel):
    """One node the answer workflow ran, in order (the path through the graph)."""
    node: str
    ms: float


class MemoryTrace(ApiModel):
    """Short-term memory for this answer (Phase 5, Stage 4)."""
    turns_loaded: int = Field(description="Earlier turns of the conversation used to resolve follow-ups.")
    saved: bool = Field(description="Whether this turn was stored.")


class LlmUsage(ApiModel):
    """As reported by Ollama for each call (prompt_eval_count, eval_count)."""
    calls: int
    prompt_tokens: int
    output_tokens: int
    ms: float


class AnswerTrace(ApiModel):
    original_question: str
    orchestrator: str = Field(default="graph", description="graph (LangGraph) | sequential (Stage 1 reference)")
    steps: list[StepTrace] = Field(default_factory=list, description="Nodes run, in order (graph only).")
    rewrite: RewriteTrace
    retrieval: RetrievalTrace
    coverage: CoverageTrace | None = None
    attempts: list[AttemptTrace] = Field(default_factory=list)
    retries: int = 0
    final_status: VerificationStatus
    final_sources: list[int] = Field(default_factory=list, description="Chunk ids shown as sources.")
    partial_rejected: str | None = Field(
        default=None, description="Why a partly verified draft was refused instead of trimmed: "
        "no_cited_support | too_little_left")
    timings_ms: dict[str, float] = Field(default_factory=dict)
    memory: MemoryTrace | None = Field(default=None, description="Only when asked within a conversation.")
    # Phase 5, Stage 5
    request_id: str | None = Field(default=None, description="The X-Request-ID of this request: find it in the log.")
    llm: LlmUsage | None = Field(default=None, description="LLM calls made for this answer, with token counts.")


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
    rewritten_question: str | None = Field(
        default=None, description="The standalone question used, when a follow-up was rewritten."
    )
    verification: VerificationInfo | None = None
    trace: AnswerTrace | None = Field(default=None, description="Only when diagnostics were requested.")
    conversation: ConversationRef | None = Field(default=None, description="When asked within a conversation.")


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
