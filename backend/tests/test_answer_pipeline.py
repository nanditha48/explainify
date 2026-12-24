"""
Service tests for the Phase 5 /ask pipeline: rewrite → retrieve → coverage → generate → verify →
retry (at most once) → answer, partial answer or abstention. Fakes for the database, embedder,
reranker, LLM and NLI model; every exit path and the retry bound are covered.

Stage 2: every test here runs twice, against the LangGraph orchestrator (the default) and the
Stage 1 sequential one (the reference). Identical results on every path are the evidence that the
graph changed control flow only.
"""

import logging

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.prompts.rag_prompts import NOT_ENOUGH_INFORMATION
from app.schemas.documents import HistoryTurn
from app.services.answering.verifier import AnswerVerifier
from app.services.llm_service import LLMUnavailableError
from app.services.rag_service import answer_question, question_fingerprint
from app.services.retrieval.types import RetrievalMode
from tests.conftest import FakeNli, FakeOllama, FakeReranker, chat_reply
from tests.test_rag import CHUNKS, FakeRepo, document, retrieval_for

pytestmark = pytest.mark.anyio
ORCHESTRATOR = {"value": "graph"}


@pytest.fixture(autouse=True, params=["graph", "sequential"])
def orchestrator(request):
    ORCHESTRATOR["value"] = request.param
    yield request.param
    ORCHESTRATOR["value"] = "graph"

GOOD = {"answer": "Black holes trap light [1].", "cited_sources": [1], "supported": True}
BAD = {"answer": "Black holes are purple [1].", "cited_sources": [1], "supported": True}
MIXED = {"answer": "Black holes trap light [1]. Black holes are purple [1].", "cited_sources": [1],
         "supported": True}
CONTRADICTED = {"answer": "Black holes never trap light [1].", "cited_sources": [1], "supported": True}
ABSTAIN = {"answer": NOT_ENOUGH_INFORMATION, "cited_sources": [], "supported": False,
           "general_knowledge": "Light bends near mass."}


def make_verifier(nli=None) -> AnswerVerifier:
    return AnswerVerifier(nli or FakeNli(), entailment_threshold=0.88, contradiction_threshold=0.97,
                          premise_window=3, title_prefix=True)


async def ask(*replies, question="What traps light?", verifier="default", history=(), diagnostics=False,
              mode=RetrievalMode.DENSE, reranker=None, chunks=CHUNKS, **overrides):
    llm = FakeOllama(*[r if isinstance(r, type) else chat_reply(r) for r in replies])
    settings = Settings(top_k=3, min_similarity=0.25, **{"answer_orchestrator": ORCHESTRATOR["value"], **overrides})
    repo = FakeRepo(document(), chunks)
    response = await answer_question(
        repo=repo, retrieval=retrieval_for(repo, settings, reranker), llm=llm.client(), settings=settings,
        document_id=1, question=question, mode=mode, history=history,
        verifier=make_verifier() if verifier == "default" else verifier, diagnostics=diagnostics,
    )
    return response, llm


def prompts(llm: FakeOllama) -> list[str]:
    return [r["messages"][1]["content"] for r in llm.chat_requests]


# --- Verified outcomes ------------------------------------------------------------------------


async def test_a_supported_answer_is_returned_after_one_call():
    r, llm = await ask(GOOD)
    assert r.answer == "Black holes trap light [1]." and r.supported
    assert r.verification.status == "supported" and r.verification.retries == 0
    assert (r.verification.claims_checked, r.verification.claims_supported) == (1, 1)
    assert r.pages == [4] and len(llm.chat_requests) == 1


async def test_an_unsupported_answer_is_retried_once_with_the_failed_statement_named():
    r, llm = await ask(BAD, GOOD)
    assert r.verification.status == "supported" and r.verification.retries == 1
    assert r.answer == "Black holes trap light [1]."
    first, second = prompts(llm)
    assert "<review>" not in first
    assert "<review>" in second and '"Black holes are purple."' in second


async def test_still_unsupported_after_the_retry_abstains_and_never_calls_a_third_time():
    r, llm = await ask(BAD, BAD, GOOD)  # a third reply exists, but must never be requested
    assert len(llm.chat_requests) == 2
    assert r.answer == NOT_ENOUGH_INFORMATION and not r.supported and r.pages == []
    assert (r.verification.status, r.verification.reason) == ("abstained", "failed_verification")
    assert r.verification.retries == 1
    assert not any(s.cited for s in r.sources)


async def test_retries_can_be_turned_off_but_not_raised_above_one():
    r, llm = await ask(BAD, GOOD, verify_max_retries=0)
    assert len(llm.chat_requests) == 1 and r.verification.reason == "failed_verification"
    with pytest.raises(ValidationError):
        Settings(verify_max_retries=2)


async def test_partial_after_the_retry_keeps_only_the_verified_statements():
    r, llm = await ask(MIXED, MIXED)
    assert len(llm.chat_requests) == 2
    assert r.answer == "Black holes trap light [1]."  # the purple sentence was removed
    assert r.supported and r.verification.status == "partial" and r.verification.claims_removed == 1
    assert [s.cited for s in r.sources] == [True, False] and r.pages == [4]


THREE_PARTS = {"answer": "Black holes trap light [1]. Black holes are purple [1]. Black holes sing loudly [1].",
               "cited_sources": [1], "supported": True}
UNATTRIBUTED = {"answer": "Black holes trap light. Black holes are purple.", "cited_sources": [],
                "supported": True}


async def test_a_partial_with_too_little_left_is_refused_not_trimmed():
    # 1 of 3 statements verified: "Black holes trap light." alone isn't the answer that was drafted.
    r, llm = await ask(THREE_PARTS, THREE_PARTS, diagnostics=True)
    assert len(llm.chat_requests) == 2
    assert (r.verification.status, r.verification.reason) == ("abstained", "failed_verification")
    assert r.answer == NOT_ENOUGH_INFORMATION and not r.supported
    assert r.trace.partial_rejected == "too_little_left" and r.trace.final_status == "abstained"


async def test_the_partial_threshold_is_a_setting():
    r, _ = await ask(THREE_PARTS, THREE_PARTS, verify_partial_min_fraction=0.3)
    assert r.verification.status == "partial" and r.answer == "Black holes trap light [1]."
    assert r.verification.claims_removed == 2
    with pytest.raises(ValidationError):
        Settings(verify_partial_min_fraction=1.5)


async def test_a_partial_needs_statements_tied_to_a_source_the_answer_credits():
    # The answer credits no source (no [n], empty cited_sources): its sentences were checked against
    # every passage, so nothing ties the kept sentence to the source it would be shown with.
    r, _ = await ask(UNATTRIBUTED, UNATTRIBUTED, diagnostics=True)
    assert r.verification.reason == "failed_verification"
    assert r.trace.partial_rejected == "no_cited_support"
    assert r.trace.attempts[0].claims[0].evidence_from == "all_sources"


async def test_a_partial_from_listed_sources_cites_what_it_was_verified_against():
    listed = {"answer": "Black holes trap light. Black holes are purple.", "cited_sources": [1], "supported": True}
    r, _ = await ask(listed, listed, diagnostics=True)
    assert r.verification.status == "partial" and r.answer == "Black holes trap light."
    assert r.trace.attempts[0].claims[0].evidence_from == "listed"
    assert [s.cited for s in r.sources] == [True, False] and r.pages == [4]


async def test_regression_without_inline_citations_claims_are_checked_against_the_listed_source():
    # Stage 1 eval: llama3.1 usually lists cited_sources without writing [n]. The verifier then
    # checked each sentence against EVERY passage, so a sentence crediting the wrong source passed.
    wrong_source = {"answer": "Black holes trap light.", "cited_sources": [2], "supported": True}
    r, llm = await ask(wrong_source, wrong_source, diagnostics=True)
    claim = r.trace.attempts[0].claims[0]
    assert (claim.evidence_from, claim.evidence) == ("listed", [2])  # source 2 is about earthquakes
    assert claim.verdict == "unsupported" and len(llm.chat_requests) == 2
    assert r.verification.reason == "failed_verification"


async def test_partial_then_supported_uses_the_supported_draft():
    r, _ = await ask(MIXED, GOOD)
    assert r.verification.status == "supported" and r.verification.claims_removed == 0


async def test_partial_then_model_abstaining_keeps_the_partial_answer():
    r, _ = await ask(MIXED, ABSTAIN)
    assert r.verification.status == "partial" and r.answer == "Black holes trap light [1]."


async def test_contradicted_twice_abstains():
    r, _ = await ask(CONTRADICTED, CONTRADICTED)
    assert r.verification.reason == "failed_verification" and not r.supported


async def test_a_fabricated_number_triggers_the_retry():
    fabricated = {"answer": "Black holes trap light within 12 seconds [1].", "cited_sources": [1], "supported": True}
    r, llm = await ask(fabricated, GOOD)
    assert len(llm.chat_requests) == 2 and r.verification.status == "supported"


# --- Abstention paths -------------------------------------------------------------------------


async def test_when_the_model_abstains_there_is_no_retry():
    r, llm = await ask(ABSTAIN, GOOD)
    assert len(llm.chat_requests) == 1
    assert (r.verification.status, r.verification.reason) == ("abstained", "model_abstained")
    assert r.general_knowledge == "Light bends near mass."  # still offered, labelled as not from the doc


async def test_a_question_naming_something_absent_from_the_document_skips_the_llm():
    r, llm = await ask(GOOD, question="What traps light in an iPhone?")
    assert llm.chat_requests == []
    assert r.verification.reason == "not_in_document" and r.verification.missing_terms == ["iPhone"]
    assert r.answer == NOT_ENOUGH_INFORMATION and r.model is None
    assert r.retrieval.relevant > 0  # retrieval DID find related passages: this is what coverage catches


async def test_the_coverage_check_can_be_turned_off():
    r, llm = await ask(GOOD, question="What traps light in an iPhone?", coverage_check_enabled=False)
    assert len(llm.chat_requests) == 1 and r.supported


async def test_no_relevant_passages_still_skips_the_llm():
    r, llm = await ask(GOOD, chunks=CHUNKS[2:])  # only the 0.10-similarity chunk
    assert llm.chat_requests == [] and r.verification.reason == "no_relevant_passages"


# --- Degraded modes ---------------------------------------------------------------------------


async def test_verifier_failure_returns_the_answer_marked_unverified():
    r, llm = await ask(GOOD, verifier=make_verifier(FakeNli(fail=True)))
    assert r.supported and r.answer == "Black holes trap light [1]."
    assert r.verification.status == "unverified" and len(llm.chat_requests) == 1


async def test_without_a_verifier_answers_are_marked_not_checked():
    r, llm = await ask(BAD, verifier=None)
    assert r.verification.status == "not_checked" and len(llm.chat_requests) == 1


async def test_llm_unavailable_is_a_clear_error_not_an_abstention():
    with pytest.raises(LLMUnavailableError):
        await ask(httpx.ConnectError)


# --- Follow-ups -------------------------------------------------------------------------------

HISTORY = [HistoryTurn(question="What do black holes do?", answer="Black holes trap light [1].")]


async def test_a_follow_up_is_rewritten_and_the_original_question_is_preserved():
    r, llm = await ask({"question": "How do black holes trap light?"}, GOOD,
                       question="How do they do it?", history=HISTORY, diagnostics=True)
    assert r.question == "How do they do it?"
    assert r.rewritten_question == "How do black holes trap light?"
    assert "<question>How do black holes trap light?</question>" in prompts(llm)[1]
    assert r.trace.retrieval.query == "How do black holes trap light?"
    assert (r.trace.rewrite.original, r.trace.rewrite.decision) == ("How do they do it?", "rewritten")


async def test_a_rejected_rewrite_falls_back_to_the_original_question():
    r, llm = await ask({"question": "How do quasars trap light?"}, GOOD,
                       question="How do they do it?", history=HISTORY, diagnostics=True)
    assert r.rewritten_question is None
    assert "<question>How do they do it?</question>" in prompts(llm)[1]
    assert r.trace.rewrite.decision == "rejected" and r.trace.rewrite.new_terms == ["quasars"]


async def test_regression_a_rewrite_changing_a_code_falls_back_and_then_abstains_honestly():
    # Stage 1 eval: "What about E-521?" was rewritten to "…E-512?" and answered about E-512.
    history = [HistoryTurn(question="What does error E-512 mean?", answer="Error E-512 means black holes trap light [1].")]
    r, llm = await ask({"question": "What about error E-512?"}, GOOD, question="What about E-521?",
                       history=history, diagnostics=True)
    rw = r.trace.rewrite
    assert (rw.decision, rw.rejected_for, rw.dropped_terms) == ("rejected", "dropped_terms", ["E-521"])
    assert r.rewritten_question is None and r.trace.retrieval.query == "What about E-521?"
    # The question as asked names E-521, which the document doesn't contain: no answer about E-512.
    assert (r.verification.reason, r.verification.missing_terms) == ("not_in_document", ["E-521"])
    assert len(llm.chat_requests) == 1  # the rewrite only; no generation


async def test_coverage_time_is_traced():
    r, _ = await ask(GOOD, diagnostics=True)
    assert {"rewrite", "retrieval", "coverage", "generation_1", "verification_1", "total"} <= set(r.trace.timings_ms)


async def test_only_the_configured_number_of_turns_is_used():
    history = [HistoryTurn(question=f"Old question number {n}?", answer="x") for n in range(3)]
    _, llm = await ask({"question": "How do black holes trap light?"}, GOOD, question="And that?",
                       history=history, rewrite_history_turns=1)
    rewrite_prompt = prompts(llm)[0]
    assert "number 2" in rewrite_prompt and "number 0" not in rewrite_prompt


# --- Tracing ----------------------------------------------------------------------------------


async def test_trace_is_only_returned_when_asked_for():
    r, _ = await ask(GOOD)
    assert r.trace is None


async def test_trace_preserves_every_retrieval_and_verification_step():
    r, _ = await ask(BAD, GOOD, diagnostics=True, mode=RetrievalMode.HYBRID_WITH_RERANKING,
                     reranker=FakeReranker())
    t = r.trace
    assert t.original_question == "What traps light?"
    assert set(t.retrieval.stages) == {"dense", "bm25", "fusion", "rerank"}
    assert all(h.rank >= 1 for hits in t.retrieval.stages.values() for h in hits)
    assert {c.decision for c in t.retrieval.candidates} <= {"selected", "not_relevant", "duplicate", "budget"}
    assert [c.chunk_id for c in t.retrieval.candidates if c.decision == "selected"] == [
        s.chunk_id for s in r.sources]
    assert [a.status for a in t.attempts] == ["unsupported", "supported"] and t.retries == 1
    claim = t.attempts[0].claims[0]
    assert (claim.text, claim.verdict, claim.evidence) == ("Black holes are purple.", "unsupported", [1])
    assert claim.entailment is not None and claim.contradiction is not None
    assert t.final_status == "supported" and t.final_sources == [s.chunk_id for s in r.sources]
    assert {"rewrite", "retrieval", "generation_1", "verification_1", "generation_2", "total"} <= set(t.timings_ms)
    assert t.coverage.missing == []


# --- Logging ----------------------------------------------------------------------------------

SECRET = "What traps light for zanzibarquux?"


@pytest.mark.parametrize("replies", [(GOOD,), (BAD, BAD), (MIXED, MIXED), (ABSTAIN,), (chat_reply("not json"),)])
async def test_question_text_never_reaches_the_logs(caplog, replies):
    caplog.set_level(logging.DEBUG)
    try:
        await ask(*replies, question=SECRET)
    except Exception:  # the malformed-JSON case ends in an LLM error: that path must be clean too
        pass
    assert "zanzibarquux" not in caplog.text
    if "ask document=" in caplog.text:
        assert question_fingerprint(SECRET) in caplog.text


async def test_question_text_is_logged_only_when_explicitly_enabled(caplog):
    caplog.set_level(logging.INFO)
    await ask(GOOD, question=SECRET, log_question_text=True)
    assert "zanzibarquux" in caplog.text
