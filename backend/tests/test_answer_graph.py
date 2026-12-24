"""
Stage 2: the /ask workflow as a LangGraph graph.

* Routers: each conditional edge is a pure function of the state, tested on its own.
* Paths: the nodes a request actually runs (trace.steps), for every route through the graph.
* Equivalence: the graph returns exactly what the Stage 1 sequential orchestrator returns.
* Safety: the generate ⇄ verify cycle is bounded even if a router were wrong; errors propagate.
(test_answer_pipeline.py additionally runs its whole suite against both orchestrators.)
"""

import asyncio

import httpx
import pytest

from app.core.config import Settings
from app.core.errors import DocumentNotFoundError
from app.schemas.documents import AbstentionReason, HistoryTurn, RagAnswerDraft
from app.services.answering import graph
from app.services.answering.verifier import AnswerStatus, Verification
from app.services.llm_service import LLMUnavailableError
from app.services.rag_service import answer_question
from app.services.retrieval.types import RetrievalMode
from tests.conftest import FakeNli, FakeOllama, FakeReranker, chat_reply
from tests.test_answer_pipeline import ABSTAIN, BAD, CHUNKS, CONTRADICTED, GOOD, MIXED, THREE_PARTS, ask, make_verifier
from tests.test_rag import FakeRepo, document, retrieval_for

pytestmark = pytest.mark.anyio

FRONT = ["prepare", "classify", "retrieve", "select_context"]


def steps(response) -> list[str]:
    return [s.node for s in response.trace.steps]


# --- Routers ------------------------------------------------------------------------------------


def _verification(status: AnswerStatus) -> Verification:
    return Verification(status=status, checks=[])


def test_route_after_classify():
    assert graph.route_after_classify({"rewrite": None}) == "rewrite"
    assert graph.route_after_classify({"rewrite": object()}) == "retrieve"


def test_route_after_context():
    assert graph.route_after_context({"abstain_reason": AbstentionReason.NO_RELEVANT_PASSAGES,
                                      "coverage_enabled": True}) == "abstain"
    assert graph.route_after_context({"abstain_reason": None, "coverage_enabled": True}) == "check_coverage"
    assert graph.route_after_context({"abstain_reason": None, "coverage_enabled": False}) == "generate"


def test_route_after_coverage():
    assert graph.route_after_coverage({"abstain_reason": AbstentionReason.NOT_IN_DOCUMENT}) == "abstain"
    assert graph.route_after_coverage({"abstain_reason": None}) == "generate"


def test_route_after_generate():
    supported = RagAnswerDraft(answer="x", cited_sources=[1], supported=True)
    refused = RagAnswerDraft(answer="x", cited_sources=[], supported=False)
    base = {"abstain_reason": None, "verify_enabled": True}
    assert graph.route_after_generate({**base, "draft": supported}) == "verify"
    assert graph.route_after_generate({**base, "draft": supported, "verify_enabled": False}) == "respond"
    assert graph.route_after_generate({**base, "draft": refused}) == "respond"  # earlier partial kept
    assert graph.route_after_generate({**base, "draft": refused,
                                       "abstain_reason": AbstentionReason.MODEL_ABSTAINED}) == "abstain"


@pytest.mark.parametrize(
    ("status", "attempts", "reason", "expected"),
    [
        (AnswerStatus.SUPPORTED, 1, None, "respond"),
        (AnswerStatus.UNVERIFIED, 1, None, "respond"),  # can't be checked: no retry
        (AnswerStatus.PARTIAL, 1, None, "generate"),  # the retry
        (AnswerStatus.UNSUPPORTED, 1, None, "generate"),
        (AnswerStatus.CONTRADICTED, 1, None, "generate"),
        (AnswerStatus.PARTIAL, 2, None, "respond"),  # out of attempts, partial kept
        (AnswerStatus.UNSUPPORTED, 2, AbstentionReason.FAILED_VERIFICATION, "abstain"),
    ],
)
def test_route_after_verify(status, attempts, reason, expected):
    state = {"verification": _verification(status), "attempts": [object()] * attempts, "max_attempts": 2,
             "abstain_reason": reason}
    assert graph.route_after_verify(state) == expected


def test_route_after_verify_never_retries_past_the_limit():
    for max_attempts in (1, 2):
        state = {"verification": _verification(AnswerStatus.UNSUPPORTED), "attempts": [object()] * max_attempts,
                 "max_attempts": max_attempts, "abstain_reason": None}
        assert graph.route_after_verify(state) != "generate"


# --- Paths through the graph --------------------------------------------------------------------


async def test_path_supported_first_time():
    r, _ = await ask(GOOD, diagnostics=True)
    assert steps(r) == [*FRONT, "check_coverage", "generate", "verify", "respond"]
    assert r.trace.orchestrator == "graph" and all(s.ms >= 0 for s in r.trace.steps)


async def test_path_retry_then_supported():
    r, _ = await ask(BAD, GOOD, diagnostics=True)
    assert steps(r) == [*FRONT, "check_coverage", "generate", "verify", "generate", "verify", "respond"]
    assert r.verification.status == "supported" and r.verification.retries == 1


async def test_path_retry_then_abstain():
    r, llm = await ask(BAD, BAD, GOOD, diagnostics=True)
    assert steps(r)[-5:] == ["generate", "verify", "generate", "verify", "abstain"]
    assert r.verification.reason == "failed_verification" and len(llm.chat_requests) == 2


async def test_path_partial_kept_after_retry():
    r, _ = await ask(MIXED, MIXED, diagnostics=True)
    assert steps(r)[-3:] == ["generate", "verify", "respond"] and r.verification.status == "partial"


async def test_path_partial_refused_by_the_partial_rule_ends_in_respond_with_an_abstention():
    r, _ = await ask(THREE_PARTS, THREE_PARTS, diagnostics=True)
    assert steps(r)[-1] == "respond" and r.trace.partial_rejected == "too_little_left"
    assert r.verification.reason == "failed_verification"


async def test_path_model_abstains():
    r, _ = await ask(ABSTAIN, diagnostics=True)
    assert steps(r)[-3:] == ["check_coverage", "generate", "abstain"]
    assert r.verification.reason == "model_abstained" and r.general_knowledge == "Light bends near mass."


async def test_path_partial_then_model_abstains_keeps_the_partial():
    r, _ = await ask(MIXED, ABSTAIN, diagnostics=True)
    assert steps(r)[-3:] == ["verify", "generate", "respond"]
    assert r.verification.status == "partial"


async def test_path_no_relevant_passages_skips_generation():
    r, llm = await ask(GOOD, chunks=CHUNKS[2:], diagnostics=True)
    assert steps(r) == [*FRONT, "abstain"] and llm.chat_requests == []


async def test_path_coverage_abstains_before_generation():
    r, llm = await ask(GOOD, question="How do I reset my iPhone?", diagnostics=True)
    assert steps(r) == [*FRONT, "check_coverage", "abstain"] and llm.chat_requests == []
    assert r.verification.missing_terms == ["iPhone"]


async def test_path_coverage_off_goes_straight_to_generation():
    r, _ = await ask(GOOD, coverage_check_enabled=False, diagnostics=True)
    assert steps(r) == [*FRONT, "generate", "verify", "respond"]


async def test_path_without_a_verifier():
    r, _ = await ask(GOOD, verifier=None, diagnostics=True)
    assert steps(r) == [*FRONT, "check_coverage", "generate", "respond"]
    assert r.verification.status == "not_checked"


async def test_path_follow_up_goes_through_rewrite():
    history = [HistoryTurn(question="What do black holes do?", answer="Black holes trap light [1].")]
    r, llm = await ask({"question": "How do black holes trap light?"}, GOOD, question="How do they do it?",
                       history=history, diagnostics=True)
    assert steps(r)[:3] == ["prepare", "classify", "rewrite"]
    assert r.rewritten_question == "How do black holes trap light?" and len(llm.chat_requests) == 2


async def test_path_standalone_question_with_history_skips_rewrite():
    history = [HistoryTurn(question="What do black holes do?", answer="Black holes trap light [1].")]
    r, llm = await ask(GOOD, question="What traps light?", history=history, diagnostics=True)
    assert "rewrite" not in steps(r) and r.trace.rewrite.decision == "not_needed"
    assert len(llm.chat_requests) == 1


async def test_trace_timings_match_the_sequential_keys():
    graph_r, _ = await ask(BAD, GOOD, diagnostics=True)
    seq_r, _ = await ask(BAD, GOOD, diagnostics=True, answer_orchestrator="sequential")
    assert set(graph_r.trace.timings_ms) == set(seq_r.trace.timings_ms)
    assert seq_r.trace.orchestrator == "sequential" and seq_r.trace.steps == []


# --- Equivalence with the Stage 1 orchestrator ---------------------------------------------------

SCENARIOS = {
    "supported": ((GOOD,), {}),
    "retry_supported": ((BAD, GOOD), {}),
    "retry_failed": ((BAD, BAD), {}),
    "partial": ((MIXED, MIXED), {}),
    "partial_refused": ((THREE_PARTS, THREE_PARTS), {}),
    "contradicted": ((CONTRADICTED, CONTRADICTED), {}),
    "model_abstained": ((ABSTAIN,), {}),
    "partial_then_abstain": ((MIXED, ABSTAIN), {}),
    "no_passages": ((GOOD,), {"chunks": CHUNKS[2:]}),
    "coverage": ((GOOD,), {"question": "How do I reset my iPhone?"}),
    "no_verifier": ((GOOD,), {"verifier": None}),
    "no_retries": ((BAD, GOOD), {"verify_max_retries": 0}),
    "rewrite": (({"question": "How do black holes trap light?"}, GOOD),
                {"question": "How do they do it?",
                 "history": [HistoryTurn(question="What do black holes do?", answer="Black holes trap light [1].")]}),
    "hybrid": ((GOOD,), {"mode": RetrievalMode.HYBRID}),
    "reranked": ((GOOD,), {"mode": RetrievalMode.HYBRID_WITH_RERANKING}),
    "reranker_down_falls_back": ((GOOD,), {"mode": RetrievalMode.HYBRID_WITH_RERANKING,
                                           "reranker": FakeReranker(fail=True)}),
    "verifier_down_unverified": ((GOOD,), {"verifier": make_verifier(FakeNli(fail=True))}),
    "fabricated_number_then_fixed": (({"answer": "Black holes trap light within 12 seconds [1].",
                                       "cited_sources": [1], "supported": True}, GOOD), {}),
    "contradicted_then_partial": ((CONTRADICTED, MIXED), {}),
}


@pytest.mark.parametrize("name", SCENARIOS)
async def test_graph_and_sequential_return_the_same_response(name):
    replies, kwargs = SCENARIOS[name]
    graph_r, graph_llm = await ask(*replies, diagnostics=True, **kwargs)
    seq_r, seq_llm = await ask(*replies, diagnostics=True, answer_orchestrator="sequential", **kwargs)

    def comparable(r):
        body = r.model_dump()
        trace = body.pop("trace")
        for key in ("timings_ms",):
            body["retrieval"].pop(key)
        for key in ("orchestrator", "steps", "timings_ms"):
            trace.pop(key)
        trace["retrieval"].pop("timings_ms")
        trace["rewrite"].pop("elapsed_ms")
        for a in trace["attempts"]:
            a.pop("generation_ms"), a.pop("verification_ms")
        return body, trace

    assert comparable(graph_r) == comparable(seq_r)
    assert graph_llm.chat_requests == seq_llm.chat_requests  # same prompts, in the same order


async def _error_of(orchestrator: str, *, doc="ready", replies=(GOOD,)):
    settings = Settings(top_k=3, min_similarity=0.25, answer_orchestrator=orchestrator)
    llm = FakeOllama(*[r if isinstance(r, type) else chat_reply(r) for r in replies])
    repo = FakeRepo(None if doc is None else document(doc, "it was empty" if doc == "failed" else None), CHUNKS)
    try:
        await answer_question(repo=repo, retrieval=retrieval_for(repo, settings), llm=llm.client(),
                              settings=settings, document_id=1, question="What traps light?",
                              mode=RetrievalMode.DENSE, verifier=make_verifier())
    except Exception as exc:  # noqa: BLE001 - the point is to compare whatever is raised
        return type(exc), getattr(exc, "status_code", None), getattr(exc, "code", None), str(exc)
    return None


@pytest.mark.parametrize(
    "case",
    [
        {"doc": None},  # 404 document_not_found
        {"doc": "processing"},  # 409 document_not_ready
        {"doc": "failed"},  # 409, with the processing error
        {"replies": (httpx.ConnectError,)},  # 503 llm_unavailable
        {"replies": (httpx.ReadTimeout,)},  # 504 llm_timeout
        {"replies": ("not json", "still not json")},  # invalid model output after its own retry
    ],
    ids=["not_found", "processing", "failed", "llm_down", "llm_timeout", "llm_garbage"],
)
async def test_errors_are_identical_under_both_orchestrators(case):
    graph_error = await _error_of("graph", **case)
    sequential_error = await _error_of("sequential", **case)
    assert graph_error is not None and graph_error == sequential_error


# --- Safety and errors --------------------------------------------------------------------------


async def test_one_wrong_router_is_contained_by_the_recorded_abstain_reason(monkeypatch):
    # The verify router always retries; the generate router still sees the reason the verify node
    # recorded once attempts ran out, and ends the request: a third draft is requested, no more.
    monkeypatch.setattr(graph, "route_after_verify", lambda state: "generate")
    graph.answer_graph.cache_clear()
    try:
        r, llm = await ask(*([BAD] * 20), diagnostics=True)
    finally:
        monkeypatch.undo()
        graph.answer_graph.cache_clear()
    assert r.verification.reason == "failed_verification" and len(llm.chat_requests) == 3


async def test_a_real_loop_is_stopped_by_the_recursion_limit(monkeypatch):
    # Both routers of the cycle forced to loop: only LangGraph's recursion limit can stop it.
    monkeypatch.setattr(graph, "route_after_verify", lambda state: "generate")
    monkeypatch.setattr(graph, "route_after_generate", lambda state: "verify")
    graph.answer_graph.cache_clear()
    try:
        with pytest.raises(graph.WorkflowError) as error:
            await ask(*([BAD] * 20))
    finally:
        monkeypatch.undo()
        graph.answer_graph.cache_clear()
    assert error.value.status_code == 500 and error.value.code == "workflow_error"
    assert graph.recursion_limit(2) == 12  # unchanged by Stage 4 without a conversation
    # In a conversation: + load_memory and save_turn
    assert graph.recursion_limit(2, memory=True) == 14


async def test_the_recursion_limit_bounds_llm_calls(monkeypatch):
    monkeypatch.setattr(graph, "route_after_verify", lambda state: "generate")
    monkeypatch.setattr(graph, "route_after_generate", lambda state: "verify")
    graph.answer_graph.cache_clear()
    fake = FakeOllama(*[chat_reply(BAD)] * 20)
    settings = Settings(top_k=3, min_similarity=0.25)
    repo = FakeRepo(document(), CHUNKS)
    try:
        with pytest.raises(graph.WorkflowError):
            await answer_question(repo=repo, retrieval=retrieval_for(repo, settings), llm=fake.client(),
                                  settings=settings, document_id=1, question="What traps light?",
                                  mode=RetrievalMode.DENSE, verifier=make_verifier())
    finally:
        monkeypatch.undo()
        graph.answer_graph.cache_clear()
    # 12 steps: prepare, classify, retrieve, select_context, check_coverage, then generate/verify
    # alternating: 4 generations at most, never the 20 available.
    assert len(fake.chat_requests) == 4


async def test_the_recursion_limit_allows_the_longest_valid_path():
    history = [HistoryTurn(question="What do black holes do?", answer="Black holes trap light [1].")]
    r, _ = await ask({"question": "How do black holes trap light?"}, BAD, GOOD, question="How do they do it?",
                     history=history, diagnostics=True)
    assert len(r.trace.steps) == 11 < graph.recursion_limit(2)
    assert r.verification.status == "supported"


async def test_llm_unavailable_propagates_as_before():
    with pytest.raises(LLMUnavailableError):
        await ask(httpx.ConnectError)


async def test_missing_document_propagates_as_before():
    settings = Settings()
    repo = FakeRepo(None, CHUNKS)
    with pytest.raises(DocumentNotFoundError):
        await answer_question(repo=repo, retrieval=retrieval_for(repo, settings), llm=FakeOllama().client(),
                              settings=settings, document_id=1, question="What traps light?")


async def test_concurrent_requests_share_the_compiled_graph_without_mixing_state():
    settings = Settings(top_k=3, min_similarity=0.25)

    async def one(question, reply):
        llm = FakeOllama(chat_reply(reply))
        repo = FakeRepo(document(), CHUNKS)
        return await answer_question(repo=repo, retrieval=retrieval_for(repo, settings), llm=llm.client(),
                                     settings=settings, document_id=1, question=question,
                                     mode=RetrievalMode.DENSE, verifier=make_verifier(), diagnostics=True)

    a, b = await asyncio.gather(one("What traps light?", GOOD), one("What causes earthquakes?", ABSTAIN))
    assert a.question == "What traps light?" and a.verification.status == "supported"
    assert b.question == "What causes earthquakes?" and b.verification.reason == "model_abstained"
    assert a.trace.steps[-1].node == "respond" and b.trace.steps[-1].node == "abstain"
