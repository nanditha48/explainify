"""
The Stage 1 /ask pipeline as straight-line Python: the REFERENCE orchestrator.

Stage 2 moved orchestration to a LangGraph graph (graph.py). This version is kept, selected by
EXPLAINIFY_ANSWER_ORCHESTRATOR=sequential, for one reason: to prove the graph changed control
flow only. The same test suite runs against both, and the evaluation compares their latency.
Every content decision lives in common.py, so the two cannot disagree on what an answer contains;
they could only disagree on which step runs next, and that is what the tests pin down.
Planned removal: once Stage 2 is approved (it then only adds maintenance).
"""

import time
from collections.abc import Sequence

from app.core.config import Settings
from app.db.documents_repo import DocumentsRepository
from app.db.memory_repo import ConversationRow
from app.prompts.rag_prompts import unmark
from app.schemas.documents import (
    AbstentionReason,
    AskResponse,
    AttemptTrace,
    HistoryTurn,
    RagAnswerDraft,
    RetrievalInfo,
    VerificationStatus,
)
from app.services.answering import common
from app.services.answering.coverage import Coverage, check_coverage
from app.services.answering.rewriter import rewrite_question
from app.services.answering.verifier import AnswerVerifier, Verification
from app.services.llm_service import OllamaClient
from app.services.memory.service import MemoryService
from app.services.retrieval.context import select_context
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import RetrievalMode


async def answer_sequential(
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
    started_at = time.perf_counter()
    timings: dict[str, float] = {}
    attempts: list[AttemptTrace] = []
    coverage: Coverage | None = None
    partial_rejected: str | None = None

    document = await common.get_ready_document(repo, document_id)
    title = document.title or document.filename

    # 0. In a conversation, its stored turns are the history (Stage 4).
    memory_turns: int | None = None
    if conversation is not None:
        assert memory is not None
        history, timings["memory_load"] = await common.load_history(memory, conversation)
        memory_turns = len(history)

    # 1. Follow-ups become standalone questions (only from words the conversation contains).
    rewrite = await rewrite_question(
        llm, question, list(history)[-settings.rewrite_history_turns:], enabled=settings.rewrite_enabled
    )
    query = rewrite.query
    timings["rewrite"] = rewrite.elapsed_ms

    # 2. Retrieval and context selection (Phase 4, unchanged).
    requested = RetrievalMode(mode or settings.retrieval_mode)
    result = await retrieval.retrieve(document_id, query, requested, settings.top_k)
    timings["retrieval"] = result.timings_ms.get("total", 0.0)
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
    passages = context.passages

    async def finish(fields: dict) -> AskResponse:
        response = AskResponse(question=question, document_id=document.id, document_name=document.filename,
                               retrieval=info, rewritten_question=rewrite.rewritten, **fields)
        if conversation is not None:
            assert memory is not None
            response.conversation, timings["memory_save"] = await common.save_turn(
                memory, conversation, question, response)
        timings["total"] = round((time.perf_counter() - started_at) * 1000, 2)
        common.log_answer(settings, document.id, question, rewrite, result, response, timings["total"],
                          memory_turns=memory_turns, timings=timings)
        if diagnostics:
            response.trace = common.build_trace(
                question=question, rewrite=rewrite, query=query, requested=requested, result=result,
                context=context, coverage=coverage, attempts=attempts, timings=timings,
                partial_rejected=partial_rejected, response=response, orchestrator="sequential",
                memory_turns=memory_turns)
        return response

    async def abstain(reason: AbstentionReason, **kwargs) -> AskResponse:
        return await finish(common.abstention_fields(reason, coverage=coverage, **kwargs))

    # 3. Nothing in the document is even close: answer honestly without an LLM call.
    if not passages:
        return await abstain(AbstentionReason.NO_RELEVANT_PASSAGES)

    # 4. The question names something the document never mentions ("iPhone", "E-999").
    if settings.coverage_check_enabled:
        started = time.perf_counter()
        coverage = check_coverage(query, await common.document_terms(retrieval, document))
        timings["coverage"] = round((time.perf_counter() - started) * 1000, 2)
        if coverage.missing:
            return await abstain(AbstentionReason.NOT_IN_DOCUMENT)

    # 5. Generate, verify, and retry at most `verify_max_retries` times (≤ 1, enforced by Settings).
    rejected: list[str] = []
    best: tuple[RagAnswerDraft, Verification | None] | None = None
    for attempt in range(1, common.max_attempts(settings, verifier is not None) + 1):
        draft, generation_ms = await common.generate_draft(llm, document, query, passages, rejected,
                                                           settings.answer_prompt_version)
        timings[f"generation_{attempt}"] = generation_ms

        if not draft.supported:
            # The model says the sources don't answer it. Retrying wouldn't make them answer it.
            attempts.append(common.unverified_attempt(attempt, draft, generation_ms, "model_abstained"))
            if best is None:  # an earlier draft partly verified is still better than nothing
                return await abstain(AbstentionReason.MODEL_ABSTAINED, model=llm.model,
                               general=common.general_knowledge(draft),
                               sources=common.sources_for(passages, set()), retries=attempt - 1)
            break

        if verifier is None:
            attempts.append(common.unverified_attempt(attempt, draft, generation_ms, VerificationStatus.NOT_CHECKED))
            best = (draft, None)
            break

        verification = await common.verify_draft(verifier, draft, passages, title, query)
        timings[f"verification_{attempt}"] = verification.elapsed_ms
        attempts.append(common.attempt_trace(attempt, unmark(draft.answer), draft, verification, generation_ms))
        if common.better(verification, best):
            best = (draft, verification)
        if verification.status in common.ACCEPTED:
            break
        rejected = [c.claim.text for c in verification.problems]

    retries = len(attempts) - 1
    if best is None:
        return await abstain(AbstentionReason.FAILED_VERIFICATION, model=llm.model,
                       sources=common.sources_for(passages, set()), retries=retries)
    fields, partial_rejected = common.answer_fields(*best, passages, settings, llm.model, retries)
    if fields is None:
        return await abstain(AbstentionReason.FAILED_VERIFICATION, model=llm.model,
                       sources=common.sources_for(passages, set()), retries=retries)
    return await finish(fields)
