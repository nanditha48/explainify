"""
Pieces of the /ask pipeline shared by both orchestrators (graph.py: LangGraph, the default;
sequential.py: the Stage 1 straight-line version, kept as the reference). They differ only in
control flow: every decision about content (which sources are cited, when a partial answer may be
shown, what the trace and logs contain) lives here, once.
"""

import asyncio
import hashlib
import logging
import time
from collections.abc import Sequence

from app.core import tracing
from app.core.config import Settings
from app.core.errors import DatabaseUnavailableError, DocumentNotFoundError, DocumentNotReadyError
from app.core.observability import current_request_id, current_stats, emit
from app.db.documents_repo import DocumentRow, DocumentsRepository
from app.db.memory_repo import ConversationRow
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
    LlmUsage,
    MemoryTrace,
    RagAnswerDraft,
    RetrievalRanks,
    RetrievalScores,
    RetrievalTrace,
    RewriteTrace,
    SourceRef,
    StageHit,
    StepTrace,
    VerificationInfo,
    VerificationStatus,
)
from app.schemas.memory import ConversationRef
from app.services.answering.claims import cited_numbers, rebuild
from app.services.answering.coverage import Coverage, DocumentTerms
from app.services.answering.rewriter import Rewrite
from app.services.answering.verifier import AnswerStatus, AnswerVerifier, ClaimCheck, Verdict, Verification
from app.services.llm_service import OllamaClient
from app.services.memory.service import MemoryService, fingerprint
from app.services.retrieval.context import ContextSelection
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import Candidate, RetrievalMode, RetrievalResult

logger = logging.getLogger("app.services.rag_service")  # one logger name for /ask, whichever orchestrator


async def get_ready_document(repo: DocumentsRepository, document_id: int) -> DocumentRow:
    document = await repo.get(document_id)
    if document is None:
        raise DocumentNotFoundError("That document doesn't exist (it may have been deleted).")
    if document.status == DocumentStatus.PROCESSING:
        raise DocumentNotReadyError("This document is still being processed. Try again in a moment.")
    if document.status == DocumentStatus.FAILED:
        raise DocumentNotReadyError(f"This document couldn't be processed: {document.error}")
    return document


# --- Short-term memory (Phase 5, Stage 4) ---------------------------------------------------------


async def load_history(memory: MemoryService, conversation: ConversationRow) -> tuple[list[HistoryTurn], float]:
    """The conversation's last turns as rewrite history: each earlier question as it was
    understood (its rewrite, if any), with the answer that was shown."""
    started = time.perf_counter()
    with tracing.span("memory.turns.read", code_ref="app.services.memory.service:MemoryService.recent_turns") as read:
        turns = await memory.recent_turns(conversation)
        read.annotate(turns_loaded=len(turns))
    history = [HistoryTurn(question=t.standalone, answer=t.answer) for t in turns]
    return history, round((time.perf_counter() - started) * 1000, 2)


async def save_turn(memory: MemoryService, conversation: ConversationRow, question: str,
                    response: AskResponse) -> tuple[ConversationRef, float]:
    """Store this turn. A failure here doesn't take the answer away: it is returned with
    saved=false (and the next follow-up has one turn less to go on)."""
    started = time.perf_counter()
    with tracing.span("memory.turn.save", code_ref="app.services.memory.service:MemoryService.save_turn") as saving:
        try:
            count = await memory.save_turn(conversation, question=question, resolved=response.rewritten_question,
                                           answer=response.answer)
            saving.annotate(saved=count > 0, turns=count)
        except DatabaseUnavailableError as exc:
            logger.warning("memory save failed conversation=%s", fingerprint(conversation.id))
            saving.fail(exc.code, saved=False)
            count = 0
    ref = ConversationRef(id=conversation.id, turns=count, saved=count > 0)
    return ref, round((time.perf_counter() - started) * 1000, 2)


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


def max_attempts(settings: Settings, has_verifier: bool) -> int:
    """1 generation, plus at most `verify_max_retries` (≤ 1, enforced by Settings) when verifying."""
    return 1 + (settings.verify_max_retries if has_verifier else 0)


# --- Generation and verification (one attempt) --------------------------------------------------

ACCEPTED = (AnswerStatus.SUPPORTED, AnswerStatus.UNVERIFIED)  # no retry: verified, or can't be checked


async def generate_draft(llm: OllamaClient, document: DocumentRow, query: str, passages: list[Candidate],
                         rejected_claims: Sequence[str], prompt_version: str = "v1") -> tuple[RagAnswerDraft, float]:
    started = time.perf_counter()
    with tracing.span("answer.generate", code_ref=f"{__name__}:generate_draft", passages=len(passages),
                      is_retry=bool(rejected_claims)) as stage:
        with tracing.span("prompt.construction", code_ref="app.prompts.rag_prompts:build_rag_prompt", template="rag",
                          prompt_version=prompt_version, passages=len(passages),
                          rejected_claims=len(rejected_claims), datamarked=True) as built:
            prompt = build_rag_prompt(document.filename, query, passages, rejected_claims=rejected_claims,
                                      version=prompt_version)
            built.annotate(system_chars=len(prompt.system), user_chars=len(prompt.user),
                           temperature=prompt.options.temperature, top_p=prompt.options.top_p)
        draft = await llm.generate_structured(prompt, RagAnswerDraft)
        stage.annotate(model_supported=draft.supported, cited_sources=list(draft.cited_sources)[:20],
                       adds_general_knowledge=draft.general_knowledge is not None)
    return draft, round((time.perf_counter() - started) * 1000, 2)


async def verify_draft(verifier: AnswerVerifier, draft: RagAnswerDraft, passages: list[Candidate],
                       title: str, question: str = "") -> Verification:
    """`question`: the query the draft answers (used by the verifier only to expand fragments)."""
    with tracing.span("answer.verify", code_ref="app.services.answering.verifier:AnswerVerifier.verify",
                      entailment_threshold=verifier.entailment_threshold,
                      contradiction_threshold=verifier.contradiction_threshold,
                      premise_window=verifier.premise_window, sources=len(passages)) as stage:
        verification = await asyncio.to_thread(verifier.verify, unmark(draft.answer), [p.content for p in passages],
                                               document_title=title, listed_sources=draft.cited_sources,
                                               question=question)
        stage.annotate(**_claim_outcomes(verification))
        return verification


def _claim_outcomes(v: Verification) -> dict:
    """Claim-level results for a trace, one list entry per claim in answer order: the verdict, the
    NLI scores and where its evidence came from. Never the claim text (it is the answer)."""
    checks = v.checks[:50]
    return {
        "status": str(v.status), "claims": len(v.checks), "verifier_error": v.model_error is not None,
        "supported": sum(c.verdict == Verdict.SUPPORTED for c in v.checks),
        "verdicts": [str(c.verdict) for c in checks],
        "entailment": [None if c.entailment is None else round(c.entailment, 4) for c in checks],
        "contradiction": [None if c.contradiction is None else round(c.contradiction, 4) for c in checks],
        "evidence_from": [c.evidence_from for c in checks],
        "citations": [len(c.claim.citations) for c in checks],
        "fabricated": [len(c.fabricated) for c in checks],
    }


def unverified_attempt(attempt: int, draft: RagAnswerDraft, generation_ms: float, status: str) -> AttemptTrace:
    """An attempt that wasn't verified: the model abstained, or no verifier is configured."""
    return AttemptTrace(attempt=attempt, answer=unmark(draft.answer), model_supported=draft.supported,
                        cited_sources=draft.cited_sources, status=status, generation_ms=generation_ms)


def better(verification: Verification, best: tuple[RagAnswerDraft, Verification | None] | None) -> bool:
    """Is this draft the one to keep? Accepted drafts always; partial ones if they verify more."""
    if verification.status in ACCEPTED:
        return True
    return verification.status == AnswerStatus.PARTIAL and (
        best is None or supported_count(verification) > supported_count(best[1])
    )


# --- Response fields ----------------------------------------------------------------------------


def abstention_fields(reason: AbstentionReason, *, coverage: Coverage | None, model: str | None = None,
                      general: str | None = None, sources: list[SourceRef] | None = None,
                      retries: int = 0) -> dict:
    missing = coverage.missing if coverage and reason == AbstentionReason.NOT_IN_DOCUMENT else []
    tracing.mark("answer.abstain", code_ref=f"{__name__}:abstention_fields", reason=str(reason),
                 missing_terms=len(missing), retries=retries, model_called=model is not None)
    return dict(
        answer=NOT_ENOUGH_INFORMATION, supported=False, general_knowledge=general, pages=[],
        sources=sources or [], model=model,
        verification=VerificationInfo(status=VerificationStatus.ABSTAINED, reason=reason,
                                      missing_terms=missing, retries=retries),
    )


def answer_fields(draft: RagAnswerDraft, verification: Verification | None, passages: list[Candidate],
                  settings: Settings, model: str, retries: int) -> tuple[dict | None, str | None]:
    """
    The response for the draft finally used: (fields, None), or (None, why) when it is partial and
    the partial rule refuses it (the caller then abstains with failed_verification).
    """
    with tracing.span("answer.compose", code_ref=f"{__name__}:answer_fields", retries=retries) as stage:
        fields, rejected = _answer_fields(draft, verification, passages, settings, model, retries)
        if fields is None:
            stage.annotate(partial_refused=rejected)
        else:
            info = fields["verification"]
            stage.annotate(status=str(info.status), claims_checked=info.claims_checked,
                           claims_supported=info.claims_supported, claims_removed=info.claims_removed,
                           sources=len(fields["sources"]), cited=sum(s.cited for s in fields["sources"]),
                           pages=fields["pages"])
        return fields, rejected


def _answer_fields(draft: RagAnswerDraft, verification: Verification | None, passages: list[Candidate],
                   settings: Settings, model: str, retries: int) -> tuple[dict | None, str | None]:
    answer = unmark(draft.answer)
    status = VerificationStatus.NOT_CHECKED
    removed = 0
    kept: list[ClaimCheck] = []
    if verification is not None:
        status = VerificationStatus(verification.status) if verification.status in ACCEPTED \
            else VerificationStatus.PARTIAL
        if status == VerificationStatus.PARTIAL:
            kept, rejected = partial_claims(verification, settings.verify_partial_min_fraction)
            if rejected:
                return None, rejected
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
    sources = sources_for(passages, cited)
    basis = [s for s in sources if s.cited] or sources  # uncited but supported: all were used
    checks = verification.checks if verification else []
    return dict(
        answer=answer, supported=True, general_knowledge=general_knowledge(draft),
        pages=sorted({s.page_number for s in basis}), sources=sources, model=model,
        verification=VerificationInfo(
            status=status, retries=retries,
            claims_checked=sum(c.verdict != Verdict.SKIPPED for c in checks),
            claims_supported=sum(c.verdict == Verdict.SUPPORTED for c in checks),
            claims_removed=removed,
        ),
    ), None


def supported_count(verification: Verification | None) -> int:
    return len(verification.claims(Verdict.SUPPORTED)) if verification else 0


def partial_claims(verification: Verification, min_fraction: float) -> tuple[list[ClaimCheck], str | None]:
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


def sources_for(passages: list[Candidate], cited: set[int]) -> list[SourceRef]:
    return [
        SourceRef(
            source_number=n, chunk_id=c.chunk_id, chunk_index=c.chunk_index, page_number=c.page_number,
            excerpt=c.content, similarity=None if c.similarity is None else round(c.similarity, 4),
            cited=n in cited, scores=scores_of(c),
        )
        for n, c in enumerate(passages, start=1)
    ]


def general_knowledge(draft: RagAnswerDraft) -> str | None:
    return unmark(draft.general_knowledge) if draft.general_knowledge else None


def attempt_trace(attempt: int, answer: str, draft: RagAnswerDraft, v: Verification,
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


def build_trace(*, question: str, rewrite: Rewrite, query: str, requested: RetrievalMode, result: RetrievalResult,
                context: ContextSelection, coverage: Coverage | None, attempts: Sequence[AttemptTrace],
                timings: dict[str, float], partial_rejected: str | None, response: AskResponse,
                orchestrator: str, steps: Sequence[StepTrace] = (),
                memory_turns: int | None = None) -> AnswerTrace:
    return AnswerTrace(
        original_question=question,
        orchestrator=orchestrator,
        steps=list(steps),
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
        coverage=CoverageTrace(terms=coverage.terms, missing=coverage.missing) if coverage else None,
        attempts=list(attempts),
        retries=max(len(attempts) - 1, 0),
        final_status=response.verification.status if response.verification else VerificationStatus.NOT_CHECKED,
        final_sources=[s.chunk_id for s in response.sources],
        partial_rejected=partial_rejected,
        timings_ms=timings,
        memory=MemoryTrace(turns_loaded=memory_turns, saved=bool(response.conversation and response.conversation.saved))
        if memory_turns is not None else None,
        request_id=current_request_id(),
        llm=_llm_usage(),
    )


def _value(member: object) -> str:
    """An enum's value ('hybrid'), not its repr ('RetrievalMode.HYBRID'), for a log field."""
    return str(getattr(member, "value", member))


def _llm_usage() -> LlmUsage | None:
    stats = current_stats()
    if stats is None:
        return None
    s = stats.summary()
    return LlmUsage(calls=s["llm_calls"], prompt_tokens=s["prompt_tokens"], output_tokens=s["output_tokens"],
                    ms=s["llm_ms"])


def log_answer(settings: Settings, document_id: int, question: str, rewrite: Rewrite, result: RetrievalResult,
               response: AskResponse, total_ms: float, memory_turns: int | None = None,
               timings: dict[str, float] | None = None, steps: Sequence[StepTrace] = ()) -> None:
    """One structured `ask` event per question (Stage 5): the path and timings, what retrieval
    found, what verification decided, whether memory was used, and the LLM's token counts. The
    question is a fingerprint and a length, unless EXPLAINIFY_LOG_QUESTION_TEXT is on (local
    debugging); chunk ids and scores are numbers; no passage or answer text."""
    v = response.verification
    top = result.candidates[0] if result.candidates else None
    stats = current_stats()
    conversation = response.conversation
    emit(
        logger, "ask",
        document=document_id, question=question_fingerprint(question), chars=len(question),
        orchestrator=settings.answer_orchestrator, path=[s.node for s in steps] or None,
        rewrite=_value(rewrite.decision), mode=_value(result.mode), fallback=bool(result.fallback),
        relevant=f"{sum(result.relevant)}/{len(result.candidates)}",
        top={k: round(val, 3) for k, val in top.scores.items()} if top else None,
        sources=len(response.sources),
        status=_value(v.status) if v else "-", reason=(_value(v.reason) if v and v.reason else "-"),
        retries=v.retries if v else 0,
        claims=f"{v.claims_supported}/{v.claims_checked}" if v else None,
        model=response.model or "-",
        total_ms=round(total_ms), stages={k: round(val) for k, val in (timings or {}).items() if k != "total"},
        **(stats.summary() if stats else {}),
        **({"conversation": fingerprint(conversation.id), "memory_turns": memory_turns,
            "memory_saved": conversation.saved} if memory_turns is not None and conversation else {}),
    )
    if settings.log_question_text:
        logger.info("ask question=%s text=%r", question_fingerprint(question), question)
