"""Execution traces of document questions (Part 2, Milestone 2): POST /api/documents/{id}/ask and
/search with X-Explainify-Trace: 1, against the real test database, retrieval, LangGraph workflow
and verifier logic (the LLM, embedder, reranker and NLI model are the suite's fakes).

What these tests pin down:
* the trace follows the path the graph actually took: every node that ran has a span, every
  conditional edge taken has a `graph.route` mark, and nothing that did not run appears;
* dense and BM25 retrieval run concurrently, and each records its own timing;
* retries, abstentions, the reranker fallback and errors are recorded as they happened;
* memory stages appear only when a conversation's memory was used;
* the scores and chunk ids in a trace are the ones retrieval returned;
* no question, passage, answer, title, token or URL reaches a trace;
* the existing `diagnostics` trace in the response is unchanged.
"""

import importlib
import json

import pytest

from app.core.config import get_settings
from app.core.errors import EmbeddingModelError
from tests.conftest import FakeEmbedder, FakeOllama, chat_reply
from tests.test_documents_api import guide_bytes, ready_doc  # noqa: F401  (fixtures)
from tests.test_trace_api import HEADER, TRACE, by_name, children, get_trace, names, new_session, traced_post

QUESTION = "Why do bacteria survive antibiotics?"
UNANSWERABLE = "How do I reset my iPhone passcode?"
SUPPORTED = {"answer": "Bacteria with mutations survive and multiply [1].", "cited_sources": [1], "supported": True}
MADE_UP = {"answer": "Bacteria survive antibiotics by turning invisible [1].", "cited_sources": [1], "supported": True}
NODES = {"prepare", "load_memory", "classify", "rewrite", "retrieve", "select_context", "check_coverage",
         "generate", "verify", "respond", "abstain", "save_turn"}


def ask(client, doc_id, body, *replies, headers=None):
    client.app.state.fake_ollama = FakeOllama(*(chat_reply(r) for r in replies or (SUPPORTED,)))
    r, trace_id = traced_post(client, f"/api/documents/{doc_id}/ask", body, headers=headers)
    return r, get_trace(client, trace_id, headers=headers)


def one(trace: dict, name: str) -> dict:
    found = by_name(trace, name)
    assert len(found) == 1, (name, len(found))
    return found[0]


def graph_path(trace: dict) -> list[str]:
    return [s["name"].removeprefix("graph.") for s in trace["spans"]
            if s["name"].startswith("graph.") and s["name"].removeprefix("graph.") in NODES]


def routes(trace: dict) -> list[tuple[str, str]]:
    return [(s["meta"]["from_node"], s["meta"]["to_node"]) for s in by_name(trace, "graph.route")]


def assert_well_formed(trace: dict, *, root_status: str = "ok") -> None:
    ids = {s["id"] for s in trace["spans"]}
    root = trace["spans"][0]
    assert root["name"] == "request" and root["parentId"] is None and root["status"] == root_status
    for s in trace["spans"]:
        assert s["status"] in ("ok", "error"), s  # nothing left running or incomplete
        assert s["parentId"] is None or s["parentId"] in ids
        assert 0 <= s["startMs"] <= s["endMs"] <= trace["durationMs"] + 0.01


def assert_path_matches_routes(trace: dict) -> None:
    """Each conditional edge the graph took leads to the next node that ran: no node and no edge
    is shown that did not execute."""
    path = graph_path(trace)
    assert one(trace, "graph.run")["meta"]["path"] == path
    unconditional = {("prepare", "classify"): False, ("load_memory", "classify"): True,
                     ("retrieve", "select_context"): True, ("rewrite", "retrieve"): True,
                     ("save_turn", "__end__"): True}
    taken = iter(routes(trace))
    for here, nxt in zip(path, [*path[1:], "__end__"]):
        if unconditional.get((here, nxt)):
            continue
        assert next(taken) == (here, nxt)
    assert next(taken, None) is None


def without_timings(value):
    """Everything but what is measured (timings) or minted per request (the request id)."""
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items()
                if not (k.endswith("Ms") or k in ("ms", "requestId"))}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


@pytest.fixture
def doc(ready_doc):
    return ready_doc["id"]


# --- The path that ran --------------------------------------------------------------------------------


def test_a_question_without_the_header_is_not_traced(documents_client, doc):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(SUPPORTED))
    r = documents_client.post(f"/api/documents/{doc}/ask", json={"question": QUESTION})
    assert r.status_code == 200 and r.json()["verification"]["status"] == "supported"
    assert "X-Explainify-Trace-Id" not in r.headers
    assert len(documents_client.app.state.trace_store) == 0


def test_a_supported_answer_traces_each_stage_that_ran(documents_client, doc):
    r, trace = ask(documents_client, doc, {"question": QUESTION})
    assert r.status_code == 200 and r.json()["verification"]["status"] == "supported"
    assert_well_formed(trace)
    assert trace["operation"] == "ask"
    assert trace["spans"][0]["meta"]["route"] == "/api/documents/{document_id}/ask"
    assert graph_path(trace) == ["prepare", "classify", "retrieve", "select_context", "check_coverage",
                                 "generate", "verify", "respond"]
    assert_path_matches_routes(trace)
    retrieval = one(trace, "retrieval")
    assert [s["name"] for s in children(trace, retrieval)] == [
        "retrieval.embed_query", "retrieval.dense", "retrieval.bm25", "retrieval.fusion", "retrieval.rerank"]
    assert retrieval["meta"]["mode"] == "hybrid_with_reranking" and retrieval["meta"]["fallback"] is False
    assert one(trace, "answer.verify")["meta"]["status"] == "supported"
    assert one(trace, "answer.compose")["meta"]["status"] == "supported"
    assert one(trace, "graph.classify")["meta"]["rewrite_decision"] == "no_history"
    # Not run: no rewrite, no abstention, no memory, no fallback, no retry.
    for absent in ("graph.rewrite", "rewrite", "graph.abstain", "answer.abstain", "graph.load_memory",
                   "graph.save_turn", "memory.turns.read", "memory.turn.save", "memory.conversation.open",
                   "retrieval.fallback", "mcp.tool_call"):
        assert absent not in names(trace), absent
    assert [s["meta"]["is_retry"] for s in by_name(trace, "answer.generate")] == [False]


def test_stages_nest_under_the_node_that_ran_them(documents_client, doc):
    _, trace = ask(documents_client, doc, {"question": QUESTION})
    parent = {s["id"]: s["name"] for s in trace["spans"]}
    expected = {"retrieval": "graph.retrieve", "context.selection": "graph.select_context",
                "coverage.check": "graph.check_coverage", "answer.generate": "graph.generate",
                "answer.verify": "graph.verify", "answer.compose": "graph.respond",
                "graph.run": "answer.workflow", "answer.workflow": "request"}
    for name, parent_name in expected.items():
        assert parent[one(trace, name)["parentId"]] == parent_name, name
    for route in by_name(trace, "graph.route"):
        assert parent[route["parentId"]] == "graph.run"
    generate = one(trace, "answer.generate")
    assert [s["name"] for s in children(trace, generate)] == ["prompt.construction", "llm.generate_structured"]


def test_scores_and_ids_are_the_ones_retrieval_returned(documents_client, doc):
    r, trace = ask(documents_client, doc, {"question": QUESTION, "diagnostics": True})
    diagnostics = r.json()["trace"]["retrieval"]
    shown = diagnostics["candidates"]
    retrieval = one(trace, "retrieval")["meta"]
    assert retrieval["chunk_ids"] == [c["chunkId"] for c in shown]
    assert retrieval["relevant_flags"] == [c["relevant"] for c in shown]
    for stage, name in (("dense", "retrieval.dense"), ("bm25", "retrieval.bm25"), ("fusion", "retrieval.fusion"),
                        ("rerank", "retrieval.rerank")):
        meta, hits = one(trace, name)["meta"], diagnostics["stages"][stage]
        assert meta["chunk_ids"][: len(hits)] == [h["chunkId"] for h in hits], stage
        assert meta["scores"][: len(hits)] == pytest.approx([h["score"] for h in hits], abs=1e-4), stage
    for c in shown:  # the per-candidate scores the response shows, at the same chunk in the trace
        rerank = one(trace, "retrieval.rerank")["meta"]
        assert rerank["scores"][rerank["chunk_ids"].index(c["chunkId"])] == pytest.approx(c["scores"]["rerank"], abs=1e-4)
    selection = one(trace, "context.selection")["meta"]
    assert selection["decisions"] == [c["decision"] for c in shown]
    rerank = one(trace, "retrieval.rerank")["meta"]
    # The fake reranker scores shared terms - 5, so its scores are whole numbers.
    assert all(float(s).is_integer() for s in rerank["scores"])


def test_dense_and_bm25_run_concurrently_and_are_timed_separately(documents_client, doc):
    _, trace = ask(documents_client, doc, {"question": QUESTION})
    dense, bm25 = one(trace, "retrieval.dense"), one(trace, "retrieval.bm25")
    assert dense["parentId"] == bm25["parentId"] == one(trace, "retrieval")["id"]
    # Both started before either finished: they overlapped, as asyncio.gather runs them.
    assert max(dense["startMs"], bm25["startMs"]) < min(dense["endMs"], bm25["endMs"])
    fusion = one(trace, "retrieval.fusion")
    assert fusion["startMs"] >= max(dense["endMs"], bm25["endMs"])  # fusion waits for both
    assert dense["durationMs"] != bm25["durationMs"]  # each measured on its own
    assert fusion["meta"]["dense_in"] == dense["meta"]["hits"] and fusion["meta"]["bm25_in"] == bm25["meta"]["hits"]


def test_dense_only_mode_runs_no_bm25_fusion_or_reranking(documents_client, doc):
    _, trace = ask(documents_client, doc, {"question": QUESTION, "retrievalMode": "dense"})
    stages = [s["name"] for s in children(trace, one(trace, "retrieval"))]
    assert stages == ["retrieval.embed_query", "retrieval.dense"]
    assert one(trace, "retrieval")["meta"]["mode"] == "dense"


def test_the_sequential_orchestrator_has_no_graph_stages(documents_client, doc, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_ANSWER_ORCHESTRATOR", "sequential")
    get_settings.cache_clear()
    r, trace = ask(documents_client, doc, {"question": QUESTION})
    assert r.status_code == 200
    assert_well_formed(trace)
    assert one(trace, "answer.workflow")["meta"]["orchestrator"] == "sequential"
    assert not [n for n in names(trace) if n.startswith("graph.")]
    for stage in ("retrieval", "context.selection", "answer.generate", "answer.verify", "answer.compose"):
        assert stage in names(trace)


# --- Abstention, retries, fallback and errors ------------------------------------------------------------


def test_an_unanswerable_question_abstains_without_calling_the_model(documents_client, doc):
    r, trace = ask(documents_client, doc, {"question": UNANSWERABLE})
    reason = r.json()["verification"]["reason"]
    assert r.status_code == 200 and r.json()["verification"]["status"] == "abstained"
    assert_well_formed(trace)
    assert graph_path(trace)[-1] == "abstain"
    assert_path_matches_routes(trace)
    assert by_name(trace, "graph.route")[-2]["meta"]["abstain_reason"] == reason
    abstain = one(trace, "answer.abstain")["meta"]
    assert set(abstain) == {"reason", "missing_terms", "retries", "model_called"}
    assert abstain["reason"] == reason and abstain["retries"] == 0 and abstain["model_called"] is False
    assert isinstance(abstain["missing_terms"], int)  # a count: the terms themselves are the question's words
    for absent in ("graph.generate", "graph.verify", "graph.respond", "answer.generate", "answer.verify",
                   "answer.compose", "llm.generate_structured", "llm.inference", "prompt.construction"):
        assert absent not in names(trace), absent
    assert documents_client.app.state.fake_ollama.chat_requests == []


def test_a_failed_verification_is_retried_and_the_retry_is_recorded(documents_client, doc):
    r, trace = ask(documents_client, doc, {"question": QUESTION}, MADE_UP, SUPPORTED)
    assert r.json()["verification"]["status"] == "supported" and r.json()["verification"]["retries"] == 1
    assert_well_formed(trace)
    assert graph_path(trace) == ["prepare", "classify", "retrieve", "select_context", "check_coverage",
                                 "generate", "verify", "generate", "verify", "respond"]
    assert_path_matches_routes(trace)
    assert [s["meta"]["run"] for s in by_name(trace, "graph.generate")] == [1, 2]
    generations = by_name(trace, "answer.generate")
    assert [g["meta"]["is_retry"] for g in generations] == [False, True]
    prompts = by_name(trace, "prompt.construction")
    assert [p["meta"]["rejected_claims"] for p in prompts] == [0, 1]  # the retry names what was rejected
    assert prompts[1]["meta"]["user_chars"] > prompts[0]["meta"]["user_chars"]
    verdicts = [v["meta"] for v in by_name(trace, "answer.verify")]
    assert [v["status"] for v in verdicts] == ["unsupported", "supported"]
    assert verdicts[0]["verdicts"] == ["unsupported"] and verdicts[1]["verdicts"] == ["supported"]
    retry = [s["meta"] for s in by_name(trace, "graph.route") if s["meta"]["from_node"] == "verify"]
    assert [(m["to_node"], m["retry"], m["attempts"]) for m in retry] == [("generate", True, 1), ("respond", False, 2)]
    assert one(trace, "answer.compose")["meta"]["retries"] == 1


def test_when_the_retry_also_fails_the_graph_abstains(documents_client, doc):
    r, trace = ask(documents_client, doc, {"question": QUESTION}, MADE_UP, MADE_UP)
    assert r.json()["verification"]["status"] == "abstained"
    assert_well_formed(trace)
    assert graph_path(trace)[-3:] == ["generate", "verify", "abstain"]
    assert_path_matches_routes(trace)
    last = [s["meta"] for s in by_name(trace, "graph.route") if s["meta"]["from_node"] == "verify"][-1]
    assert last["to_node"] == "abstain" and last["abstain_reason"] == "failed_verification"
    abstain = one(trace, "answer.abstain")["meta"]
    assert abstain["reason"] == "failed_verification" and abstain["retries"] == 1 and abstain["model_called"] is True
    assert [v["meta"]["status"] for v in by_name(trace, "answer.verify")] == ["unsupported", "unsupported"]
    assert "answer.compose" not in names(trace)


def test_an_unusable_model_reply_is_a_failed_attempt_inside_generate(documents_client, doc):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply("not json"), chat_reply(SUPPORTED))
    r, trace_id = traced_post(documents_client, f"/api/documents/{doc}/ask", {"question": QUESTION})
    trace = get_trace(documents_client, trace_id)
    assert r.status_code == 200
    attempts = by_name(trace, "llm.attempt")
    assert [(a["status"], (a["error"] or {}).get("code")) for a in attempts] == [("error", "invalid_output"), ("ok", None)]
    assert len(by_name(trace, "answer.generate")) == 1  # an LLM retry is not a verification retry


def test_a_failed_reranker_falls_back_and_the_trace_says_so(documents_client, doc):
    documents_client.app.state.fake_reranker.fail = True
    r, trace = ask(documents_client, doc, {"question": QUESTION, "diagnostics": True})
    assert r.status_code == 200
    assert_well_formed(trace)
    rerank = one(trace, "retrieval.rerank")
    assert rerank["status"] == "error" and rerank["error"]["code"] == "reranker_unavailable"
    assert "chunk_ids" not in rerank["meta"]  # no ranking: it never produced one
    fallback = one(trace, "retrieval.fallback")
    assert fallback["meta"] == {"from_mode": "hybrid_with_reranking", "to_mode": "hybrid",
                                "reason": "reranker_unavailable"}
    meta = one(trace, "retrieval")["meta"]
    assert meta["fallback"] is True and meta["mode"] == r.json()["trace"]["retrieval"]["mode"]
    assert one(trace, "retrieval")["status"] == "ok"  # the request recovered


def test_a_retrieval_error_ends_the_trace_where_it_happened(documents_client, doc, monkeypatch):
    def broken(self, text):
        raise EmbeddingModelError("The embedding model couldn't be loaded.")

    monkeypatch.setattr(FakeEmbedder, "embed_query", broken)
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(SUPPORTED))
    r, trace_id = traced_post(documents_client, f"/api/documents/{doc}/ask", {"question": QUESTION})
    trace = get_trace(documents_client, trace_id)
    assert r.status_code == 503
    assert_well_formed(trace, root_status="error")
    assert trace["outcome"]["errorCode"] == "embedding_unavailable" and trace["outcome"]["httpStatus"] == 503
    for failed in ("retrieval.embed_query", "retrieval", "graph.retrieve", "graph.run", "answer.workflow"):
        assert one(trace, failed)["error"]["code"] == "embedding_unavailable", failed
    for absent in ("retrieval.dense", "retrieval.bm25", "retrieval.fusion", "graph.select_context",
                   "answer.generate", "llm.inference"):
        assert absent not in names(trace), absent
    assert graph_path(trace) == ["prepare", "classify", "retrieve"]
    assert documents_client.app.state.fake_ollama.chat_requests == []


def test_an_unknown_document_is_a_404_with_no_workflow(documents_client):
    r, trace_id = traced_post(documents_client, "/api/documents/999999/ask", {"question": QUESTION})
    trace = get_trace(documents_client, trace_id)
    assert r.status_code == 404
    assert_well_formed(trace, root_status="error")
    # The document is looked up in the graph's first node: it fails there, and nothing after it ran.
    assert names(trace) == ["request", "request.validation", "answer.workflow", "graph.run", "graph.prepare"]
    assert all(s["error"]["code"] == "document_not_found" for s in trace["spans"] if s["name"] != "request.validation")


# --- Memory -----------------------------------------------------------------------------------------------


def test_memory_stages_appear_only_in_a_conversation(documents_client, doc):
    headers = new_session(documents_client)
    _, plain = ask(documents_client, doc, {"question": QUESTION}, headers=headers)
    assert not [n for n in names(plain) if n.startswith("memory.") or n in ("graph.load_memory", "graph.save_turn")]

    conversation = documents_client.post("/api/conversations", json={"kind": "document", "documentId": doc},
                                         headers=headers).json()["id"]
    body = {"question": QUESTION, "conversationId": conversation}
    _, first = ask(documents_client, doc, body, headers=headers)
    assert_well_formed(first)
    assert graph_path(first)[:3] == ["prepare", "load_memory", "classify"] and graph_path(first)[-1] == "save_turn"
    assert_path_matches_routes(first)
    assert one(first, "memory.conversation.open")["status"] == "ok"
    assert one(first, "memory.turns.read")["meta"]["turns_loaded"] == 0
    assert one(first, "memory.turn.save")["meta"]["saved"] is True

    _, second = ask(documents_client, doc, {"question": "Why does that happen?", "conversationId": conversation},
                    headers=headers)
    assert one(second, "memory.turns.read")["meta"]["turns_loaded"] == 1
    assert one(second, "graph.classify")["meta"]["rewrite_decision"] != "no_history"
    text = json.dumps(second)
    assert conversation not in text and "that happen" not in text and "bacteria" not in text.lower()


def test_with_memory_off_on_the_server_a_conversation_is_refused_before_any_work(documents_client, doc, monkeypatch):
    """Conversations are short-term memory, switched by the server's EXPLAINIFY_MEMORY_ENABLED (a
    learner's own memoryEnabled covers saved preferences, which document answers never read)."""
    headers = new_session(documents_client)
    conversation = documents_client.post("/api/conversations", json={"kind": "document", "documentId": doc},
                                         headers=headers).json()["id"]
    monkeypatch.setenv("EXPLAINIFY_MEMORY_ENABLED", "false")
    get_settings.cache_clear()
    r, trace = ask(documents_client, doc, {"question": QUESTION, "conversationId": conversation}, headers=headers)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "memory_disabled"
    assert_well_formed(trace, root_status="error")
    assert names(trace) == ["request", "request.validation", "memory.conversation.open"]
    assert one(trace, "memory.conversation.open")["error"]["code"] == "memory_disabled"
    assert documents_client.app.state.fake_ollama.chat_requests == []


def test_a_learners_own_memory_switch_does_not_change_a_document_answers_stages(documents_client, doc):
    headers = new_session(documents_client)
    assert documents_client.put("/api/memory/settings", json={"memoryEnabled": False},
                                headers=headers).status_code == 200
    _, trace = ask(documents_client, doc, {"question": QUESTION}, headers=headers)
    assert_well_formed(trace)
    assert not [n for n in names(trace) if n.startswith("memory.") or n in ("graph.load_memory", "graph.save_turn")]
    assert "memory.preferences.read" not in names(trace)  # document answers never read preferences


# --- Search, diagnostics, code references, sessions --------------------------------------------------------


def test_a_search_trace_is_retrieval_only(documents_client, doc):
    r, trace_id = traced_post(documents_client, f"/api/documents/{doc}/search",
                              {"question": QUESTION, "modes": ["dense", "hybrid_with_reranking"]})
    trace = get_trace(documents_client, trace_id)
    assert r.status_code == 200 and trace["operation"] == "search"
    assert_well_formed(trace)
    assert [s["meta"]["requested_mode"] for s in by_name(trace, "retrieval")] == ["dense", "hybrid_with_reranking"]
    assert not [n for n in names(trace) if n.startswith(("graph.", "answer.", "llm.", "memory."))]
    assert "bacteria" not in json.dumps(trace).lower()


def test_the_diagnostics_trace_in_the_response_is_unchanged(documents_client, doc):
    body = {"question": QUESTION, "diagnostics": True}
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(SUPPORTED))
    plain = documents_client.post(f"/api/documents/{doc}/ask", json=body).json()
    traced, _ = ask(documents_client, doc, body)
    traced = traced.json()
    assert without_timings(traced) == without_timings(plain)


def test_every_code_reference_points_at_real_code(documents_client, doc):
    _, trace = ask(documents_client, doc, {"question": QUESTION}, MADE_UP, SUPPORTED)
    documents_client.app.state.fake_reranker.fail = True
    _, fallback = ask(documents_client, doc, {"question": UNANSWERABLE})
    refs = {s["codeRef"] for t in (trace, fallback) for s in t["spans"] if s["codeRef"]}
    assert len(refs) >= 15
    for ref in refs:
        module, _, attr = ref.partition(":")
        target = importlib.import_module(module)
        for part in attr.split("."):
            target = getattr(target, part)


def test_an_ask_trace_is_bound_to_its_session(documents_client, doc):
    mine, theirs = new_session(documents_client), new_session(documents_client)
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(SUPPORTED))
    _, trace_id = traced_post(documents_client, f"/api/documents/{doc}/ask", {"question": QUESTION}, headers=mine)
    assert get_trace(documents_client, trace_id, headers=mine)["operation"] == "ask"
    for headers in ({}, theirs):
        assert documents_client.get(f"/api/traces/{trace_id}", headers=headers).status_code == 404


# --- Leaks ------------------------------------------------------------------------------------------------


def test_no_question_passage_answer_title_token_or_url_reaches_a_trace(documents_client, doc):
    headers = new_session(documents_client)
    conversation = documents_client.post("/api/conversations", json={"kind": "document", "documentId": doc},
                                         headers=headers).json()["id"]
    question = "Why do bacteria survive antibiotics, asked by Quokka Zebedee?"
    r1, t1 = ask(documents_client, doc, {"question": question, "conversationId": conversation, "diagnostics": True},
                 MADE_UP, SUPPORTED, headers=headers)
    r2, t2 = ask(documents_client, doc, {"question": "And what about Zebedee's viruses?",
                                         "conversationId": conversation}, headers=headers)
    search = documents_client.post(f"/api/documents/{doc}/search", json={"question": question},
                                   headers={**TRACE, **headers})
    t3 = get_trace(documents_client, search.headers["X-Explainify-Trace-Id"], headers=headers)
    settings = get_settings()
    document = documents_client.get(f"/api/documents/{doc}").json()
    excerpts = [s["excerpt"] for r in (r1, r2) for s in r.json()["sources"]]
    prompts = [m["content"] for m in documents_client.app.state.fake_ollama.chat_requests[0]["messages"]]
    forbidden = [
        question, "Quokka", "Zebedee", "viruses", headers[HEADER], conversation, document["title"],
        document["filename"], SUPPORTED["answer"], MADE_UP["answer"], "invisible", "mutations",
        r1.json()["answer"], settings.database_url, settings.ollama_url,
    ] + [e[:40] for e in excerpts] + [p[:60] for p in prompts]
    for trace in (t1, t2, t3):
        text = json.dumps(trace)
        for value in forbidden:
            assert value and value not in text, f"{value[:40]!r} leaked into a {trace['operation']} trace"
        assert "://" not in text
        for span in trace["spans"]:
            for key, value in span["meta"].items():
                assert not isinstance(value, str) or (" " not in value and len(value) <= 64), (key, value)
