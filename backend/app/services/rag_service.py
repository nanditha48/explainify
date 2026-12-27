"""
Retrieval-Augmented Generation for one document, with answer verification (Phase 5).

    question ─► rewrite if it's a follow-up (rewriter.py: only words from the conversation)
             ─► RetrievalService (dense | bm25 | hybrid | hybrid + reranking)
             ─► select_context (relevant only, no near-duplicates, within the size budget)
             ─► coverage: does the document mention what the question names?  (no → abstain)
             ─► Ollama drafts an answer from numbered sources (structured JSON)
             ─► verify every sentence against the passages it credits (NLI + exact checks)
                   supported            → return it
                   partial / unsupported / contradicted
                                        → ONE retry, told which statements failed
                                        → still failing: keep only the statements verified against
                                          the sources the answer credits (partial), if at least half
                                          of the answer survives; otherwise "not enough information"
             ─► answer + pages + sources + verification (+ the full trace, if asked for)

RETRIEVAL finds passages (no LLM); GENERATION writes the answer (the LLM); VERIFICATION checks the
answer against the passages (a separate local model, not the LLM grading itself).

ORCHESTRATION (Stage 2): the steps above run as a LangGraph state graph
(answering/graph.py). EXPLAINIFY_ANSWER_ORCHESTRATOR=sequential runs the Stage 1 straight-line
version instead (answering/sequential.py), kept as the reference the graph is tested against.
Both share every content decision (answering/common.py).
"""

from collections.abc import Sequence

from app.core import tracing
from app.core.config import Settings
from app.db.documents_repo import DocumentsRepository
from app.db.memory_repo import ConversationRow
from app.schemas.documents import (
    AskResponse,
    HistoryTurn,
    ModeResults,
    RetrievalRanks,
    SearchHit,
    SearchResponse,
)
from app.services.answering.common import (  # noqa: F401  (re-exported: existing imports keep working)
    document_terms,
    get_ready_document,
    question_fingerprint,
    scores_of,
)
from app.services.answering.graph import answer_with_graph
from app.services.answering.sequential import answer_sequential
from app.services.answering.verifier import AnswerVerifier
from app.services.llm_service import OllamaClient
from app.services.memory.service import MemoryService
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import RetrievalMode


async def answer_question(
    *,
    repo: DocumentsRepository,
    retrieval: RetrievalService,
    llm: OllamaClient,
    settings: Settings,
    document_id: int,
    question: str,
    mode: RetrievalMode | None = None,
    history: Sequence[HistoryTurn] = (),
    verifier: AnswerVerifier | None = None,
    diagnostics: bool = False,
    memory: MemoryService | None = None,
    conversation: ConversationRow | None = None,
) -> AskResponse:
    """With `conversation` (Stage 4), its stored turns replace `history`, and this turn is saved."""
    run = answer_sequential if settings.answer_orchestrator == "sequential" else answer_with_graph
    with tracing.span("answer.workflow", code_ref=f"{__name__}:answer_question",
                      orchestrator=settings.answer_orchestrator, diagnostics=diagnostics,
                      in_conversation=conversation is not None, verifier_configured=verifier is not None):
        return await run(
            repo=repo, retrieval=retrieval, llm=llm, settings=settings, document_id=document_id,
            question=question, mode=mode, history=history, verifier=verifier, diagnostics=diagnostics,
            memory=memory, conversation=conversation,
        )


async def compare_retrieval(
    *,
    repo: DocumentsRepository,
    retrieval: RetrievalService,
    settings: Settings,
    document_id: int,
    question: str,
    modes: list[RetrievalMode],
    top_k: int | None = None,
) -> SearchResponse:
    """Retrieval only, no LLM: what each mode would hand to the model. Modes run one after another
    so each latency is measured without the others competing for the CPU."""
    document = await get_ready_document(repo, document_id)
    top_k = top_k or settings.top_k
    results = []
    for requested in dict.fromkeys(modes):  # de-duplicate, keep order
        result = await retrieval.retrieve(document_id, question, requested, top_k)
        hits = [
            SearchHit(
                rank=rank, chunk_id=c.chunk_id, chunk_index=c.chunk_index, page_number=c.page_number,
                excerpt=c.content, relevant=ok, scores=scores_of(c), ranks=RetrievalRanks(**c.ranks),
            )
            for rank, (c, ok) in enumerate(zip(result.candidates, result.relevant, strict=True), start=1)
        ]
        results.append(ModeResults(
            mode=result.mode, requested_mode=requested, fallback=result.fallback,
            latency_ms=result.timings_ms.get("total", 0.0), timings_ms=result.timings_ms, hits=hits,
        ))
    return SearchResponse(
        question=question, document_id=document.id, document_name=document.filename, results=results
    )
