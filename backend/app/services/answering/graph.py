"""
The /ask workflow as a LangGraph state graph (Phase 5, Stage 2).

    START → prepare ─┬─(in a conversation)──► load_memory ─┐            (Stage 4)
                     └────────────────────────────────────┴► classify
    classify ─┬─(follow-up)──► rewrite ─┐
                                └─(standalone)────────────┴► retrieve → select_context
    select_context ─┬─(no passages)──────────────────────────────────────────► abstain → END
                    ├─(coverage on)──► check_coverage ─┬─(term missing)──────► abstain
                    │                                  └──────────────┐
                    └─(coverage off)──────────────────────────────────┴► generate
    generate ─┬─(model: sources don't answer, nothing kept)────────────────► abstain
              ├─(model abstained on the retry, earlier partial kept)───────► respond → END
              ├─(no verifier configured)───────────────────────────────────► respond
              └─────────────────────────────────────────────────────────────► verify
    verify   ─┬─(no attempts left, nothing verified)───────────────────────► abstain
              ├─(supported / unverified)───────────────────────────────────► respond
              ├─(attempts left)────────────────────────────────────────────► generate   (the only cycle)
              └─(no attempts left, a partial draft kept)───────────────────► respond
    respond, abstain ─┬─(in a conversation)──► save_turn → END                         (Stage 4)
                      └──────────────────────► END

WHY A GRAPH (and why only here). Retrieval, coverage, rewriting and verification are each a
function with no branching worth drawing; they stay plain functions. What /ask has is CONTROL
FLOW: four exits to "not enough information", a generate ⇄ verify cycle that must stop after one
retry, and a partial-answer rule that turns a "kept" draft into an abstention. In Stage 1 that
lived in one 160-line function with early returns inside a for-loop. As a graph:
  * every decision is a named router you can read and unit-test on its own (route_after_verify
    decides retry vs respond vs abstain, given a state dict, nothing else);
  * the path taken is recorded (trace.steps: prepare → classify → … → verify → generate → verify
    → respond), so "why did it retry?" is answered by the trace, not by re-reading code;
  * the cycle is bounded twice: by the attempt counter in state (max_attempts ≤ 2) and by
    LangGraph's recursion_limit, so a routing bug raises instead of looping;
  * Stage 3 (MCP) and Stage 4 (memory) add nodes and edges instead of more early returns.
MEMORY (Stage 4) is two nodes at the edges, and only when the request is part of a conversation:
load_memory supplies the history the rewrite step reads (instead of the client sending it), and
save_turn stores the question and the answer shown. Who may use which conversation is decided
before the graph runs (the route opens it through MemoryService), so nodes never see another
session's memory. Everything between them is unchanged.
What it costs: one dependency (langgraph, MIT, in-process: no server, no account) and about
0.33 ms of orchestration per node run, 1.8–3.6 ms per request (experiments/06_langgraph_overhead.py;
docs/phase5-stage2-langgraph.md), against a request that takes seconds in the LLM.

STATE vs CONTEXT. The state (AnswerState) is what one request knows so far; each node returns
only the keys it changes. Dependencies (database, retrieval, LLM, verifier, settings) are not
state: they reach nodes as the typed runtime context (AnswerContext), so state stays the data of
one request and tests swap dependencies without touching the graph.

Content decisions (sources, citations, the partial rule, abstention fields, trace, logs) are in
common.py, shared with sequential.py (the Stage 1 reference orchestrator).
"""

import functools
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.core import tracing
from app.core.config import Settings
from app.core.errors import AppError
from app.db.documents_repo import DocumentRow, DocumentsRepository
from app.db.memory_repo import ConversationRow
from app.prompts.rag_prompts import unmark
from app.schemas.documents import (
    AbstentionReason,
    AskResponse,
    AttemptTrace,
    HistoryTurn,
    RagAnswerDraft,
    RetrievalInfo,
    StepTrace,
    VerificationStatus,
)
from app.services.answering import common
from app.services.answering.coverage import Coverage, check_coverage
from app.services.answering.rewriter import Rewrite, rewrite_question, skip_rewrite
from app.services.answering.verifier import AnswerVerifier, Verification
from app.services.llm_service import OllamaClient
from app.services.memory.service import MemoryService
from app.services.retrieval.context import ContextSelection, select_context
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import Candidate, RetrievalMode, RetrievalResult


class WorkflowError(AppError):
    """The answer workflow took more steps than any valid path can: a routing bug, never a user error."""
    status_code = 500
    code = "workflow_error"


@dataclass(frozen=True)
class AnswerContext:
    """Dependencies of one request. Passed to nodes as runtime.context, never stored in state."""
    repo: DocumentsRepository
    retrieval: RetrievalService
    llm: OllamaClient
    settings: Settings
    verifier: AnswerVerifier | None
    memory: MemoryService | None = None


class AnswerState(TypedDict, total=False):
    # Input (set by answer_with_graph)
    document_id: int
    question: str
    history: Sequence[HistoryTurn]
    mode: RetrievalMode | None
    conversation: ConversationRow | None  # already opened (owner, kind, document checked) by the caller
    # load_memory
    memory_turns: int | None  # earlier turns loaded; None = not in a conversation
    # prepare
    document: DocumentRow
    title: str
    requested_mode: RetrievalMode
    coverage_enabled: bool
    verify_enabled: bool
    max_attempts: int  # 1 generation + at most 1 retry
    # classify / rewrite
    rewrite: Rewrite | None  # None after classify = "looks like a follow-up: try the LLM rewrite"
    query: str  # what retrieval and generation use (the rewrite, or the question as asked)
    # retrieve / select_context / check_coverage
    retrieval: RetrievalResult
    context: ContextSelection
    info: RetrievalInfo
    passages: list[Candidate]
    coverage: Coverage | None
    # generate ⇄ verify
    attempts: list[AttemptTrace]
    draft: RagAnswerDraft
    verification: Verification | None  # of the latest draft
    best: tuple[RagAnswerDraft, Verification | None] | None  # the draft to answer with, if any
    rejected_claims: list[str]  # named in the retry prompt
    general_knowledge: str | None
    # outcome
    abstain_reason: AbstentionReason | None  # set by the node that found there is no answer
    partial_rejected: str | None
    response: AskResponse
    # tracing
    timings: dict[str, float]
    steps: list[StepTrace]


Node = Callable[[AnswerState, Runtime[AnswerContext]], Awaitable[dict]]


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def _history(state: AnswerState, settings: Settings) -> list[HistoryTurn]:
    return list(state.get("history") or ())[-settings.rewrite_history_turns:]


# --- Nodes: each does one job and returns only the state keys it changes ------------------------


async def prepare(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """Load the document (404/409 errors propagate as before) and fix the request's limits."""
    ctx = runtime.context
    document = await common.get_ready_document(ctx.repo, state["document_id"])
    return {
        "document": document, "title": document.title or document.filename,
        "requested_mode": RetrievalMode(state.get("mode") or ctx.settings.retrieval_mode),
        "coverage_enabled": ctx.settings.coverage_check_enabled,
        "verify_enabled": ctx.verifier is not None,
        "max_attempts": common.max_attempts(ctx.settings, ctx.verifier is not None),
        "attempts": [], "rejected_claims": [], "best": None, "coverage": None,
        "abstain_reason": None, "partial_rejected": None, "timings": {},
    }


async def load_memory(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """The conversation's last turns become the history the rewrite step reads (Stage 4)."""
    ctx = runtime.context
    assert ctx.memory is not None and state["conversation"] is not None
    history, ms = await common.load_history(ctx.memory, state["conversation"])
    return {"history": history, "memory_turns": len(history), "timings": {**state["timings"], "memory_load": ms}}


async def classify(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """Is this a follow-up that needs rewriting? (Code only: no LLM call for standalone questions.)"""
    s = runtime.context.settings
    skipped = skip_rewrite(state["question"], _history(state, s), enabled=s.rewrite_enabled)
    tracing.annotate(rewrite_decision=skipped.decision if skipped else "needs_rewrite")
    if skipped is None:
        return {"rewrite": None}
    return {"rewrite": skipped, "query": state["question"], "timings": {**state["timings"], "rewrite": 0.0}}


async def rewrite(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """LLM proposes a standalone question; the guard in rewriter.py accepts it or keeps the original."""
    ctx = runtime.context
    result = await rewrite_question(ctx.llm, state["question"], _history(state, ctx.settings),
                                    enabled=ctx.settings.rewrite_enabled)
    return {"rewrite": result, "query": result.query,
            "timings": {**state["timings"], "rewrite": result.elapsed_ms}}


async def retrieve(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """Phase 4 retrieval, unchanged: dense + BM25 → RRF → cross-encoder reranking (with its own
    fallback to hybrid order if the reranker fails). One node, because RetrievalService is shared
    with /search and the evaluation harness; its internal stages are in trace.retrieval."""
    ctx = runtime.context
    result = await ctx.retrieval.retrieve(state["document_id"], state["query"], state["requested_mode"],
                                          ctx.settings.top_k)
    return {"retrieval": result, "timings": {**state["timings"], "retrieval": result.timings_ms.get("total", 0.0)}}


async def select_passages(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """Relevant passages only, no near-duplicates, within the context budget (Phase 4)."""
    s = runtime.context.settings
    result = state["retrieval"]
    context = select_context(result.candidates, result.relevant, max_chars=s.context_max_chars,
                             duplicate_threshold=s.context_duplicate_threshold)
    info = RetrievalInfo(
        mode=result.mode, requested_mode=state["requested_mode"], fallback=result.fallback,
        retrieved=len(result.candidates), relevant=sum(result.relevant),
        dropped_duplicates=context.dropped_duplicates, dropped_for_budget=context.dropped_for_budget,
        timings_ms=result.timings_ms,
    )
    update: dict = {"context": context, "info": info, "passages": context.passages}
    if not context.passages:
        update["abstain_reason"] = AbstentionReason.NO_RELEVANT_PASSAGES
    return update


async def coverage_check(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """Does the document mention every specific term the question names ("iPhone", "E-999")?"""
    ctx = runtime.context
    started = time.perf_counter()
    coverage = check_coverage(state["query"], await common.document_terms(ctx.retrieval, state["document"]))
    update: dict = {"coverage": coverage, "timings": {**state["timings"], "coverage": _ms(started)}}
    if coverage.missing:
        update["abstain_reason"] = AbstentionReason.NOT_IN_DOCUMENT
    return update


async def generate(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """One llama3.1 draft from the numbered sources (the retry prompt names rejected statements)."""
    ctx = runtime.context
    attempt = len(state["attempts"]) + 1
    draft, generation_ms = await common.generate_draft(ctx.llm, state["document"], state["query"],
                                                       state["passages"], state["rejected_claims"],
                                                       ctx.settings.answer_prompt_version)
    update: dict = {"draft": draft, "timings": {**state["timings"], f"generation_{attempt}": generation_ms}}
    if not draft.supported:
        # The model says the sources don't answer it; a retry wouldn't make them answer it.
        update["attempts"] = [*state["attempts"],
                              common.unverified_attempt(attempt, draft, generation_ms, "model_abstained")]
        if state["best"] is None:  # an earlier, partly verified draft is still better than nothing
            update["abstain_reason"] = AbstentionReason.MODEL_ABSTAINED
            update["general_knowledge"] = common.general_knowledge(draft)
    elif ctx.verifier is None:
        update["attempts"] = [*state["attempts"], common.unverified_attempt(
            attempt, draft, generation_ms, VerificationStatus.NOT_CHECKED)]
        update["best"] = (draft, None)
    return update


async def verify(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """Every sentence against the sources it credits: NLI model + exact number/code checks."""
    ctx = runtime.context
    draft, attempt = state["draft"], len(state["attempts"]) + 1
    verification = await common.verify_draft(ctx.verifier, draft, state["passages"], state["title"],  # type: ignore[arg-type]
                                             state["query"])
    attempts = [*state["attempts"], common.attempt_trace(attempt, unmark(draft.answer), draft, verification,
                                                         state["timings"][f"generation_{attempt}"])]
    best = (draft, verification) if common.better(verification, state["best"]) else state["best"]
    update: dict = {
        "verification": verification, "attempts": attempts, "best": best,
        "timings": {**state["timings"], f"verification_{attempt}": verification.elapsed_ms},
    }
    if verification.status not in common.ACCEPTED:
        update["rejected_claims"] = [c.claim.text for c in verification.problems]
        if len(attempts) >= state["max_attempts"] and best is None:
            update["abstain_reason"] = AbstentionReason.FAILED_VERIFICATION
    return update


async def respond(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """The kept draft as the answer, trimmed if partial; or an abstention if the partial rule refuses it."""
    ctx = runtime.context
    retries = len(state["attempts"]) - 1
    best = state["best"]
    assert best is not None  # routers only come here with a kept draft
    fields, partial_rejected = common.answer_fields(*best, state["passages"], ctx.settings, ctx.llm.model, retries)
    if fields is None:
        fields = common.abstention_fields(
            AbstentionReason.FAILED_VERIFICATION, coverage=state["coverage"], model=ctx.llm.model,
            sources=common.sources_for(state["passages"], set()), retries=retries)
    return {"response": _response(state, fields), "partial_rejected": partial_rejected}


async def abstain(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """"Not enough information", with the reason the node that stopped the workflow recorded."""
    ctx = runtime.context
    reason = state["abstain_reason"]
    assert reason is not None
    kwargs: dict = {}
    if reason in (AbstentionReason.MODEL_ABSTAINED, AbstentionReason.FAILED_VERIFICATION):
        # The LLM ran: say which model, show the passages it was given, count the retry.
        kwargs = {"model": ctx.llm.model, "sources": common.sources_for(state["passages"], set()),
                  "retries": max(len(state["attempts"]) - 1, 0)}
        if reason == AbstentionReason.MODEL_ABSTAINED:
            kwargs["general"] = state.get("general_knowledge")
    fields = common.abstention_fields(reason, coverage=state["coverage"], **kwargs)
    return {"response": _response(state, fields)}


async def save_turn(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    """Store the question as asked and the answer shown, abstentions included (Stage 4)."""
    ctx = runtime.context
    assert ctx.memory is not None and state["conversation"] is not None
    ref, ms = await common.save_turn(ctx.memory, state["conversation"], state["question"], state["response"])
    return {"response": state["response"].model_copy(update={"conversation": ref}),
            "timings": {**state["timings"], "memory_save": ms}}


def _response(state: AnswerState, fields: dict) -> AskResponse:
    document, rewrite_ = state["document"], state["rewrite"]
    return AskResponse(question=state["question"], document_id=document.id, document_name=document.filename,
                       retrieval=state["info"], rewritten_question=rewrite_.rewritten if rewrite_ else None,
                       **fields)


# --- Routers: pure functions of the state, so each decision is testable on its own --------------


def route_after_prepare(state: AnswerState) -> str:
    return "load_memory" if state.get("conversation") is not None else "classify"


def route_after_answer(state: AnswerState) -> str:
    return "save_turn" if state.get("conversation") is not None else END


def route_after_classify(state: AnswerState) -> str:
    return "rewrite" if state["rewrite"] is None else "retrieve"


def route_after_context(state: AnswerState) -> str:
    if state.get("abstain_reason"):
        return "abstain"
    return "check_coverage" if state["coverage_enabled"] else "generate"


def route_after_coverage(state: AnswerState) -> str:
    return "abstain" if state.get("abstain_reason") else "generate"


def route_after_generate(state: AnswerState) -> str:
    if state.get("abstain_reason"):
        return "abstain"
    if not state["draft"].supported or not state["verify_enabled"]:
        return "respond"  # model abstained on the retry (an earlier partial is kept), or nothing to verify with
    return "verify"


def route_after_verify(state: AnswerState) -> str:
    if state.get("abstain_reason"):
        return "abstain"
    verification = state["verification"]
    if verification is not None and verification.status in common.ACCEPTED:
        return "respond"
    if len(state["attempts"]) < state["max_attempts"]:
        return "generate"  # the bounded retry
    return "respond"  # out of attempts, but a partial draft was kept


NODES: dict[str, Node] = {
    "prepare": prepare, "load_memory": load_memory, "classify": classify, "rewrite": rewrite, "retrieve": retrieve,
    "select_context": select_passages, "check_coverage": coverage_check, "generate": generate,
    "verify": verify, "respond": respond, "abstain": abstain, "save_turn": save_turn,
}


def _traced(name: str, node: Node) -> Node:
    """Record each node's name and duration in state["steps"]: the path through the graph. A traced
    request (core/tracing.py) also gets one span per node run, with the stages it ran inside it."""
    async def run(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
        started = time.perf_counter()
        with tracing.span(f"graph.{name}", code_ref=f"{__name__}:{node.__name__}", node=name,
                          run=sum(s.node == name for s in state.get("steps", [])) + 1):
            update = await node(state, runtime)
        return {**update, "steps": [*state.get("steps", []), StepTrace(node=name, ms=_ms(started))]}
    run.__name__ = name
    return run


Router = Callable[[AnswerState], str]


def _routed(source: str, router: Router) -> Router:
    """The router, unchanged; a traced request also records the decision (graph.route) with the
    state it was made from: the abstention reason, the verification status and the attempt count."""
    def route(state: AnswerState) -> str:
        target = router(state)
        verification = state.get("verification")
        draft = state.get("draft")
        tracing.mark(
            "graph.route", code_ref=f"{__name__}:{router.__name__}", from_node=source,
            to_node="__end__" if target == END else target,
            abstain_reason=str(state["abstain_reason"]) if state.get("abstain_reason") else None,
            verification_status=str(verification.status) if verification is not None else None,
            model_supported=draft.supported if draft is not None else None,
            attempts=len(state.get("attempts") or []), max_attempts=state.get("max_attempts"),
            retry=source == "verify" and target == "generate",
        )
        return target
    route.__name__ = router.__name__
    return route


@functools.cache
def answer_graph():
    """Built and compiled once; the compiled graph holds no per-request data, so requests share it."""
    g = StateGraph(AnswerState, context_schema=AnswerContext)
    for name, node in NODES.items():
        g.add_node(name, _traced(name, node))
    g.add_edge(START, "prepare")
    g.add_conditional_edges("prepare", _routed("prepare", route_after_prepare), ["load_memory", "classify"])
    g.add_edge("load_memory", "classify")
    g.add_conditional_edges("classify", _routed("classify", route_after_classify), ["rewrite", "retrieve"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "select_context")
    g.add_conditional_edges("select_context", _routed("select_context", route_after_context),
                            ["abstain", "check_coverage", "generate"])
    g.add_conditional_edges("check_coverage", _routed("check_coverage", route_after_coverage), ["abstain", "generate"])
    g.add_conditional_edges("generate", _routed("generate", route_after_generate), ["abstain", "respond", "verify"])
    g.add_conditional_edges("verify", _routed("verify", route_after_verify), ["abstain", "respond", "generate"])
    g.add_conditional_edges("respond", _routed("respond", route_after_answer), ["save_turn", END])
    g.add_conditional_edges("abstain", _routed("abstain", route_after_answer), ["save_turn", END])
    g.add_edge("save_turn", END)
    return g.compile()


def recursion_limit(max_attempts: int, memory: bool = False) -> int:
    """Longest valid path: prepare, classify, rewrite, retrieve, select_context, check_coverage,
    respond (7) + generate & verify per attempt, + load_memory and save_turn in a conversation;
    +1 so the limit is never the path itself. Without a conversation the limit is exactly what it
    was in Stage 2, so a runaway loop still costs no more LLM calls."""
    return 7 + 2 * max_attempts + (2 if memory else 0) + 1


async def answer_with_graph(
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
    started = time.perf_counter()
    context = AnswerContext(repo=repo, retrieval=retrieval, llm=llm, settings=settings, verifier=verifier,
                            memory=memory)
    initial: AnswerState = {"document_id": document_id, "question": question, "history": history, "mode": mode,
                            "conversation": conversation, "memory_turns": None, "steps": []}
    limit = recursion_limit(common.max_attempts(settings, verifier is not None), memory=conversation is not None)
    with tracing.span("graph.run", code_ref=f"{__name__}:answer_graph", recursion_limit=limit,
                      max_attempts=common.max_attempts(settings, verifier is not None),
                      in_conversation=conversation is not None) as run:
        try:
            state: AnswerState = await answer_graph().ainvoke(initial, context=context,
                                                              config={"recursion_limit": limit})
        except GraphRecursionError as exc:
            run.fail("workflow_error")
            raise WorkflowError("The answer workflow ran more steps than allowed.") from exc
        run.annotate(path=[s.node for s in state["steps"]], steps=len(state["steps"]))

    response = state["response"]
    timings = {**state["timings"], "total": _ms(started)}
    common.log_answer(settings, document_id, question, state["rewrite"], state["retrieval"], response,  # type: ignore[arg-type]
                      timings["total"], memory_turns=state["memory_turns"], timings=timings, steps=state["steps"])
    if diagnostics:
        response.trace = common.build_trace(
            question=question, rewrite=state["rewrite"], query=state["query"],  # type: ignore[arg-type]
            requested=state["requested_mode"], result=state["retrieval"], context=state["context"],
            coverage=state["coverage"], attempts=state["attempts"], timings=timings,
            partial_rejected=state["partial_rejected"], response=response, orchestrator="graph",
            steps=state["steps"], memory_turns=state["memory_turns"])
    return response
