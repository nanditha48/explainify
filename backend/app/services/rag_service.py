"""
Retrieval-Augmented Generation for one document, with answer verification (Phase 5).

    question ─► rewrite if it's a follow-up (rewriter.py: only words from the conversation)
             ─► RetrievalService (dense | bm25 | hybrid | hybrid + reranking)
             ─► select_context (relevant only, no near-duplicates, within the size budget)
             ─► coverage: does the document mention what the question names?  (no → abstain)
             ─► Ollama drafts an answer from numbered sources (structured JSON)
             ─► verify every sentence against the passages it cites (NLI + exact checks)
                   supported            → return it
                   partial / unsupported / contradicted
                                        → ONE retry, told which statements failed
                                        → still failing: keep only the statements verified against
                                          the passage they cite (partial), if at least half of the
                                          answer survives; otherwise "not enough information"
             ─► answer + pages + sources + verification (+ the full trace, if asked for)

RETRIEVAL finds passages (no LLM); GENERATION writes the answer (the LLM); VERIFICATION checks the
answer against the passages (a separate local model, not the LLM grading itself). Each is tested
and measured on its own.
"""

import asyncio
import hashlib
import logging
import time
from collections.abc import Sequence

from app.core.config import Settings
from app.core.errors import DocumentNotFoundError, DocumentNotReadyError
from app.db.documents_repo import DocumentRow, DocumentsRepository
from app.prompts.rag_prompts import NOT_ENOUGH_INFORMATION, build_rag_prompt, unmark
from app.schemas.documents import (
    AbstentionReason,
    AnswerTrace,
    AskResponse,
    AttemptTrace,
    CandidateTrace,
    ClaimTrace,
    CoverageTrace,
    DocumentStatus,
    HistoryTurn,
    ModeResults,
    RagAnswerDraft,
    RetrievalInfo,
    RetrievalRanks,
    RetrievalScores,
    RetrievalTrace,
    RewriteTrace,
    SearchHit,
    SearchResponse,
    SourceRef,
    StageHit,
    VerificationInfo,
    VerificationStatus,
)
from app.services.answering.claims import cited_numbers, rebuild
from app.services.answering.coverage import Coverage, DocumentTerms, check_coverage
from app.services.answering.rewriter import Rewrite, rewrite_question
from app.services.answering.verifier import AnswerStatus, AnswerVerifier, ClaimCheck, Verdict, Verification
from app.services.llm_service import OllamaClient
from app.services.retrieval.context import ContextSelection, select_context
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import Candidate, RetrievalMode, RetrievalResult

logger = logging.getLogger(__name__)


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


def question_fingerprint(question: str) -> str:
    """A short, stable hash that lets logs correlate requests without storing what was asked."""
    return hashlib.sha256(question.encode()).hexdigest()[:12]


async def document_terms(retrieval: RetrievalService, document: DocumentRow) -> DocumentTerms:
    """The document's vocabulary for coverage checks, built once per cached BM25 index."""
    index = await retrieval.document_index(document.id)
    if index.coverage_terms is None:
        texts = [document.title or "", document.filename, *(c.content for c in index.chunks)]
        index.coverage_terms = await asyncio.to_thread(DocumentTerms.build, texts)
    return index.coverage_terms  # type: ignore[return-value]


class _Run:
    """Everything one /ask request does, recorded as it happens (becomes logs and the trace)."""

    def __init__(self, question: str):
        self.started = time.perf_counter()
        self.question = question
        self.timings: dict[str, float] = {}
        self.attempts: list[AttemptTrace] = []
        self.coverage: Coverage | None = None
        self.verification: Verification | None = None  # of the draft finally used
        self.partial_rejected: str | None = None

    def ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 2)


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
) -> AskResponse:
    run = _Run(question)
    document = await get_ready_document(repo, document_id)
    title = document.title or document.filename

    # 1. Follow-ups become standalone questions (only from words the conversation contains).
    rewrite = await rewrite_question(
        llm, question, list(history)[-settings.rewrite_history_turns:], enabled=settings.rewrite_enabled
    )
    query = rewrite.query
    run.timings["rewrite"] = rewrite.elapsed_ms

    # 2. Retrieval and context selection (Phase 4, unchanged).
    requested = RetrievalMode(mode or settings.retrieval_mode)
    result = await retrieval.retrieve(document_id, query, requested, settings.top_k)
    run.timings["retrieval"] = result.timings_ms.get("total", 0.0)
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

    def finish(**fields) -> AskResponse:
        response = AskResponse(
            question=question, document_id=document.id, document_name=document.filename,
            retrieval=info, rewritten_question=rewrite.rewritten, **fields,
        )
        run.timings["total"] = run.ms()
        _log(settings, document.id, question, rewrite, result, response, run)
        if diagnostics:
            response.trace = _trace(question, rewrite, query, requested, result, context, run, response)
        return response

    def abstain(reason: AbstentionReason, *, model: str | None = None, general: str | None = None,
                sources: list[SourceRef] | None = None, retries: int = 0) -> AskResponse:
        missing = run.coverage.missing if run.coverage and reason == AbstentionReason.NOT_IN_DOCUMENT else []
        return finish(
            answer=NOT_ENOUGH_INFORMATION, supported=False, general_knowledge=general, pages=[],
            sources=sources or [], model=model,
            verification=VerificationInfo(status=VerificationStatus.ABSTAINED, reason=reason,
                                          missing_terms=missing, retries=retries),
        )

    # 3. Nothing in the document is even close: answer honestly without an LLM call.
    if not passages:
        return abstain(AbstentionReason.NO_RELEVANT_PASSAGES)

    # 4. The question names something the document never mentions ("iPhone", "E-999"): the
    #    retrieved passages are about something else, however relevant they look.
    if settings.coverage_check_enabled:
        started = time.perf_counter()
        run.coverage = check_coverage(query, await document_terms(retrieval, document))
        run.timings["coverage"] = round((time.perf_counter() - started) * 1000, 2)
        if run.coverage.missing:
            return abstain(AbstentionReason.NOT_IN_DOCUMENT)

    # 5. Generate, verify, and retry at most `verify_max_retries` times (≤ 1, enforced by Settings).
    texts = [p.content for p in passages]
    rejected: list[str] = []
    best: tuple[RagAnswerDraft, Verification | None] | None = None
    max_attempts = 1 + (settings.verify_max_retries if verifier else 0)
    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        draft = await llm.generate_structured(
            build_rag_prompt(document.filename, query, passages, rejected_claims=rejected), RagAnswerDraft
        )
        generation_ms = round((time.perf_counter() - started) * 1000, 2)
        run.timings[f"generation_{attempt}"] = generation_ms
        answer_text = unmark(draft.answer)

        if not draft.supported:
            # The model says the sources don't answer it. Retrying wouldn't make them answer it.
            run.attempts.append(AttemptTrace(
                attempt=attempt, answer=answer_text, model_supported=False,
                cited_sources=draft.cited_sources, status="model_abstained", generation_ms=generation_ms,
            ))
            if best is None:  # an earlier draft partly verified is still better than nothing
                general = unmark(draft.general_knowledge) if draft.general_knowledge else None
                return abstain(AbstentionReason.MODEL_ABSTAINED, model=llm.model, general=general,
                               sources=_sources(passages, set()), retries=attempt - 1)
            break

        if verifier is None:
            run.attempts.append(AttemptTrace(
                attempt=attempt, answer=answer_text, model_supported=True,
                cited_sources=draft.cited_sources, status=VerificationStatus.NOT_CHECKED,
                generation_ms=generation_ms,
            ))
            best = (draft, None)
            break

        verification = await asyncio.to_thread(verifier.verify, answer_text, texts, document_title=title,
                                               listed_sources=draft.cited_sources)
        run.timings[f"verification_{attempt}"] = verification.elapsed_ms
        run.attempts.append(_attempt_trace(attempt, answer_text, draft, verification, generation_ms))

        if verification.status in (AnswerStatus.SUPPORTED, AnswerStatus.UNVERIFIED):
            best = (draft, verification)
            break
        if verification.status == AnswerStatus.PARTIAL and (
            best is None or _supported_count(verification) > _supported_count(best[1])
        ):
            best = (draft, verification)
        rejected = [c.claim.text for c in verification.problems]

    retries = len(run.attempts) - 1
    if best is None:
        return abstain(AbstentionReason.FAILED_VERIFICATION, model=llm.model,
                       sources=_sources(passages, set()), retries=retries)

    draft, verification = best
    run.verification = verification
    answer = unmark(draft.answer)
    status = VerificationStatus.NOT_CHECKED
    removed = 0
    kept: list[ClaimCheck] = []
    if verification is not None:
        status = VerificationStatus(verification.status) if verification.status in (
            AnswerStatus.SUPPORTED, AnswerStatus.UNVERIFIED) else VerificationStatus.PARTIAL
        if status == VerificationStatus.PARTIAL:
            kept, run.partial_rejected = _partial_claims(verification, settings.verify_partial_min_fraction)
            if run.partial_rejected:
                return abstain(AbstentionReason.FAILED_VERIFICATION, model=llm.model,
                               sources=_sources(passages, set()), retries=retries)
            removed = len(verification.checks) - len(kept) - sum(
                c.verdict == Verdict.SKIPPED for c in verification.checks)
            answer = rebuild([c.claim for c in kept])

    # A partial answer cites only the sources its kept sentences were verified against; a full
    # answer also counts the model's cited_sources list (it often lists sources without an [n]).
    cited = cited_numbers(answer)
    if status == VerificationStatus.PARTIAL:
        cited |= {n for c in kept for n in c.evidence}
    else:
        cited |= set(draft.cited_sources)
    cited = {n for n in cited if 1 <= n <= len(passages)}
    sources = _sources(passages, cited)
    basis = [s for s in sources if s.cited] or sources  # uncited but supported: all were used
    checks = verification.checks if verification else []
    return finish(
        answer=answer, supported=True,
        general_knowledge=unmark(draft.general_knowledge) if draft.general_knowledge else None,
        pages=sorted({s.page_number for s in basis}), sources=sources, model=llm.model,
        verification=VerificationInfo(
            status=status, retries=retries,
            claims_checked=sum(c.verdict not in (Verdict.SKIPPED,) for c in checks),
            claims_supported=sum(c.verdict == Verdict.SUPPORTED for c in checks),
            claims_removed=removed,
        ),
    )


def _partial_claims(verification: Verification, min_fraction: float) -> tuple[list[ClaimCheck], str | None]:
    """
    The statements a partial answer may keep, or why it can't be given at all.

    Kept: statements the NLI model found entailed by a source the answer itself credits (the
    statement's own [n], the answer's other [n], or the sources the model listed as used). A
    statement checked against EVERY source (the answer credited none) is not kept: nothing ties
    it to the source it will be shown with.
    Refused: when less than `min_fraction` of the checked statements survive, what's left is a
    fragment (an introduction and one step of five), not an answer to the question.
    """
    checked = [c for c in verification.checks if c.verdict != Verdict.SKIPPED]
    kept = [c for c in checked if c.verdict == Verdict.SUPPORTED and c.evidence_from != "all_sources"]
    if not kept:
        return [], "no_cited_support"
    if len(kept) < min_fraction * len(checked):
        return [], "too_little_left"
    return kept, None


def _supported_count(verification: Verification | None) -> int:
    return len(verification.claims(Verdict.SUPPORTED)) if verification else 0


def _sources(passages: list[Candidate], cited: set[int]) -> list[SourceRef]:
    return [
        SourceRef(
            source_number=n, chunk_id=c.chunk_id, chunk_index=c.chunk_index, page_number=c.page_number,
            excerpt=c.content, similarity=None if c.similarity is None else round(c.similarity, 4),
            cited=n in cited, scores=scores_of(c),
        )
        for n, c in enumerate(passages, start=1)
    ]


def _attempt_trace(attempt: int, answer: str, draft: RagAnswerDraft, v: Verification,
                   generation_ms: float) -> AttemptTrace:
    return AttemptTrace(
        attempt=attempt, answer=answer, model_supported=draft.supported, cited_sources=draft.cited_sources,
        status=v.status, verifier_error=v.model_error, generation_ms=generation_ms,
        verification_ms=v.elapsed_ms,
        claims=[
            ClaimTrace(text=c.claim.text, citations=c.claim.citations, evidence=c.evidence,
                       evidence_from=c.evidence_from, verdict=c.verdict, entailment=c.entailment,
                       neutral=c.neutral, contradiction=c.contradiction, fabricated=c.fabricated)
            for c in v.checks
        ],
    )


def _trace(question: str, rewrite: Rewrite, query: str, requested: RetrievalMode, result: RetrievalResult,
           context: ContextSelection, run: _Run, response: AskResponse) -> AnswerTrace:
    return AnswerTrace(
        original_question=question,
        rewrite=RewriteTrace(original=question, rewritten=rewrite.rewritten, decision=rewrite.decision,
                             trigger=rewrite.trigger, candidate=rewrite.candidate,
                             rejected_for=rewrite.rejected_for, new_terms=rewrite.new_terms,
                             dropped_terms=rewrite.dropped_terms, elapsed_ms=rewrite.elapsed_ms),
        retrieval=RetrievalTrace(
            query=query, mode=result.mode, requested_mode=requested, fallback=result.fallback,
            stages={m: [StageHit(chunk_id=i, rank=r, score=sc) for i, r, sc in hits]
                    for m, hits in result.stages.items()},
            candidates=[
                CandidateTrace(chunk_id=c.chunk_id, chunk_index=c.chunk_index, page_number=c.page_number,
                               relevant=ok, decision=d, scores=scores_of(c), ranks=RetrievalRanks(**c.ranks))
                for c, ok, d in zip(result.candidates, result.relevant, context.decisions, strict=True)
            ],
            timings_ms=result.timings_ms,
        ),
        coverage=CoverageTrace(terms=run.coverage.terms, missing=run.coverage.missing) if run.coverage else None,
        attempts=run.attempts,
        retries=max(len(run.attempts) - 1, 0),
        final_status=response.verification.status if response.verification else VerificationStatus.NOT_CHECKED,
        final_sources=[s.chunk_id for s in response.sources],
        partial_rejected=run.partial_rejected,
        timings_ms=run.timings,
    )


def _log(settings: Settings, document_id: int, question: str, rewrite: Rewrite, result: RetrievalResult,
         response: AskResponse, run: _Run) -> None:
    """One line per question. The question itself is logged only as a fingerprint and length,
    unless EXPLAINIFY_LOG_QUESTION_TEXT is on (local debugging)."""
    v = response.verification
    logger.info(
        "ask document=%d question=%s chars=%d rewrite=%s mode=%s relevant=%d/%d status=%s reason=%s "
        "retries=%d total_ms=%.0f",
        document_id, question_fingerprint(question), len(question), rewrite.decision, result.mode,
        sum(result.relevant), len(result.candidates), v.status if v else "-", (v.reason if v else None) or "-",
        v.retries if v else 0, run.ms(),
    )
    if settings.log_question_text:
        logger.info("ask question=%s text=%r", question_fingerprint(question), question)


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
