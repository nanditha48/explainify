"""
Retrieval-Augmented Generation for one document.

    question ─► RetrievalService (dense | bm25 | hybrid | hybrid + reranking)
             ─► select_context (relevant only, no near-duplicates, within the size budget)
             ─► numbered sources in the prompt ─► Ollama (structured JSON)
             ─► answer + the pages and excerpts it was based on

RETRIEVAL finds the passages (no LLM involved); GENERATION writes the answer from them (the LLM).
Keeping the two apart lets each be tested and measured on its own: if an answer is wrong, we can
check whether the right passage was retrieved (POST /api/documents/{id}/search shows exactly that).
Phase 4 changed only the retrieval half; the prompt, grounding rules and citation checks are the
same as in Phase 3.
"""

from app.core.config import Settings
from app.core.errors import DocumentNotFoundError, DocumentNotReadyError
from app.db.documents_repo import DocumentRow, DocumentsRepository
from app.prompts.rag_prompts import NOT_ENOUGH_INFORMATION, build_rag_prompt, unmark
from app.schemas.documents import (
    AskResponse,
    DocumentStatus,
    ModeResults,
    RagAnswerDraft,
    RetrievalInfo,
    RetrievalRanks,
    RetrievalScores,
    SearchHit,
    SearchResponse,
    SourceRef,
)
from app.services.llm_service import OllamaClient
from app.services.retrieval.context import select_context
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import Candidate, RetrievalMode


async def get_ready_document(repo: DocumentsRepository, document_id: int) -> DocumentRow:
    document = await repo.get(document_id)
    if document is None:
        raise DocumentNotFoundError("That document doesn't exist (it may have been deleted).")
    if document.status == DocumentStatus.PROCESSING:
        raise DocumentNotReadyError("This document is still being processed. Try again in a moment.")
    if document.status == DocumentStatus.FAILED:
        raise DocumentNotReadyError(f"This document couldn't be processed: {document.error}")
    return document


def scores_of(candidate: Candidate) -> RetrievalScores:
    return RetrievalScores(**{k: round(v, 4) for k, v in candidate.scores.items()})


async def answer_question(
    *,
    repo: DocumentsRepository,
    retrieval: RetrievalService,
    llm: OllamaClient,
    settings: Settings,
    document_id: int,
    question: str,
    mode: RetrievalMode | None = None,
) -> AskResponse:
    document = await get_ready_document(repo, document_id)
    requested = RetrievalMode(mode or settings.retrieval_mode)
    result = await retrieval.retrieve(document_id, question, requested, settings.top_k)
    context = select_context(
        result.candidates, result.relevant,
        max_chars=settings.context_max_chars, duplicate_threshold=settings.context_duplicate_threshold,
    )
    info = RetrievalInfo(
        mode=result.mode, requested_mode=requested, fallback=result.fallback,
        retrieved=len(result.candidates), relevant=sum(result.relevant),
        dropped_duplicates=context.dropped_duplicates, dropped_for_budget=context.dropped_for_budget,
        timings_ms=result.timings_ms,
    )
    relevant = context.passages
    if not relevant:
        # Nothing in the document is even close: answer honestly without spending an LLM call.
        return AskResponse(
            question=question, answer=NOT_ENOUGH_INFORMATION, supported=False,
            document_id=document.id, document_name=document.filename, pages=[], sources=[],
            retrieval=info,
        )

    draft = await llm.generate_structured(build_rag_prompt(document.filename, question, relevant), RagAnswerDraft)

    # Trust, but verify: keep only citations that point at sources we actually sent.
    cited = {n for n in draft.cited_sources if 1 <= n <= len(relevant)}
    sources = [
        SourceRef(
            source_number=n, chunk_id=c.chunk_id, chunk_index=c.chunk_index, page_number=c.page_number,
            excerpt=c.content, similarity=None if c.similarity is None else round(c.similarity, 4),
            cited=n in cited, scores=scores_of(c),
        )
        for n, c in enumerate(relevant, start=1)
    ]
    if not draft.supported:
        pages = []
    else:
        basis = [s for s in sources if s.cited] or sources  # uncited but supported: all were used
        pages = sorted({s.page_number for s in basis})

    # When the model itself says the sources don't support an answer, show the standard sentence
    # rather than its free text, which may still contain a guess ("it doesn't support X because the
    # document doesn't mention it"). Background stays available, labelled, in general_knowledge.
    answer = unmark(draft.answer) if draft.supported else NOT_ENOUGH_INFORMATION
    return AskResponse(
        question=question,
        answer=answer,
        supported=draft.supported,
        general_knowledge=unmark(draft.general_knowledge) if draft.general_knowledge else None,
        document_id=document.id,
        document_name=document.filename,
        pages=pages,
        sources=sources,
        model=llm.model,
        retrieval=info,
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
