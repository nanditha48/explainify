"""
Observability (Phase 5, Stage 5): request ids, structured events, and the privacy rule that
events carry no user text.

The privacy tests search REAL log output (the handler configure_logging installs, in both text
and JSON format) for distinctive words that only appear in what the test sent: a question, a
topic, a preference, a conversation id and a session token. They fail if any of them is logged.
"""

import io
import json
import logging

import pytest

from app.core.observability import (
    REDACTED,
    REQUEST_ID_HEADER,
    JsonFormatter,
    RequestScope,
    accept_request_id,
    configure_logging,
    current_request_id,
    current_stats,
    emit,
    record_llm_call,
    unsafe_fields,
)
from app.services.retrieval.types import RetrievalMode
from tests.conftest import VALID_EXPLANATION, FakeOllama, chat_reply
from tests.test_documents_api import guide_bytes, ready_doc, upload  # noqa: F401  (fixtures)

QUESTION_WORD = "quokkaflux"
TOPIC_WORD = "zebrafrond"
PREFERENCE_WORD = "marmalith"
RESISTANCE = {"answer": "Resistant survivors multiply [1].", "cited_sources": [1], "supported": True}


class _AppLog:
    """The captured lines, minus those of the TEST client (logger httpx2), which logs the URLs the
    test requests: that is the test's own output, not the server's."""

    def __init__(self, buf: io.StringIO):
        self.buf = buf

    def getvalue(self) -> str:
        return "\n".join(line for line in self.buf.getvalue().splitlines()
                         if not line.startswith("INFO httpx2 ") and '"logger": "httpx2"' not in line)


@pytest.fixture
def captured_log():
    """Swap the app's log handler for one writing to a buffer; returns a function that switches
    the format and returns the buffer. Restores the default (text, stderr) afterwards."""
    buffers = []

    def _capture(log_format: str = "text") -> io.StringIO:
        buf = io.StringIO()
        configure_logging(log_format, stream=buf)
        buffers.append(buf)
        return _AppLog(buf)

    yield _capture
    configure_logging("text")


# --- Unit: the guard rail, ids and stats -------------------------------------------------------


def test_free_text_fields_are_found():
    fields = {"ok": "hybrid", "n": 3, "flag": True, "none": None, "sentence": "what is light",
              "long": "x" * 65, "nested": {"ok": 0.5, "bad": "two words"}, "path": ["a", "b c"],
              "obj": object()}
    assert sorted(unsafe_fields(fields)) == ["long", "nested.bad", "obj", "path[1]", "sentence"]


def test_emit_redacts_free_text_instead_of_logging_or_failing(caplog):
    caplog.set_level(logging.INFO)
    log = logging.getLogger("test.obs")
    emit(log, "ask", document=1, question="What is the speed of light", path=["retrieve", "x y"])
    record = next(r for r in caplog.records if r.name == "test.obs")
    assert "speed" not in caplog.text
    assert record.fields == {"document": 1, "question": REDACTED, "path": ["retrieve", REDACTED]}
    assert "redacted" in caplog.text and "question" in caplog.text  # the warning names the field


def test_request_ids_are_accepted_only_when_well_formed():
    assert accept_request_id("abcdef12") == "abcdef12"
    for bad in (None, "", "short", "has space here", "x" * 65, "semi;colon1", "new\nline12"):
        generated = accept_request_id(bad)
        assert generated != bad and len(generated) == 16


def test_scope_binds_an_id_and_counts_llm_calls_and_resets():
    assert current_request_id() is None and current_stats() is None
    record_llm_call("m", 10, 5, 3.0)  # outside a scope: ignored, not an error
    with RequestScope("req-12345678") as scope:
        assert current_request_id() == "req-12345678"
        record_llm_call("m", 100, 50, 1000.0)
        record_llm_call("m", 20, 10, 250.5)
        assert scope.stats.summary() == {"llm_calls": 2, "prompt_tokens": 120, "output_tokens": 60,
                                         "llm_ms": 1250.5}
    assert current_request_id() is None and current_stats() is None


def test_json_formatter_writes_the_event_and_fields():
    record = logging.LogRecord("app", logging.INFO, __file__, 1, "ask document=1", (), None)
    record.request_id, record.event, record.fields = "abcdef1234", "ask", {"document": 1, "top": {"bm25": 0.4}}
    line = json.loads(JsonFormatter().format(record))
    assert line["event"] == "ask" and line["request_id"] == "abcdef1234"
    assert line["document"] == 1 and line["top"] == {"bm25": 0.4} and line["level"] == "info"


# --- HTTP: request ids and request events ---------------------------------------------------------


def test_every_response_carries_a_request_id(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    generated = client.get("/api/health").headers[REQUEST_ID_HEADER]
    assert len(generated) == 16
    assert client.get("/api/health", headers={REQUEST_ID_HEADER: "client-req-0001"}).headers[
        REQUEST_ID_HEADER] == "client-req-0001"
    replaced = client.get("/api/health", headers={REQUEST_ID_HEADER: "not valid!"}).headers[REQUEST_ID_HEADER]
    assert replaced != "not valid!" and len(replaced) == 16


def test_the_request_id_header_is_exposed_to_the_browser(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r = client.get("/api/health", headers={"Origin": "http://localhost:4200"})
    assert REQUEST_ID_HEADER.lower() in r.headers.get("access-control-expose-headers", "").lower()


@pytest.mark.parametrize("log_format", ["text", "json"])
def test_explain_logs_events_without_the_topic(make_client, captured_log, log_format):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    buf = captured_log(log_format)
    r = client.post("/api/explain", json={"topic": f"How do {TOPIC_WORD} plants grow", "style": "eli5"},
                    headers={REQUEST_ID_HEADER: "trace-explain-01"})
    assert r.status_code == 200
    out = buf.getvalue()
    assert TOPIC_WORD not in out
    assert "trace-explain-01" in out
    if log_format == "json":
        events = {e["event"]: e for e in map(json.loads, out.splitlines()) if "event" in e}
        assert events["explain"]["style"] == "eli5" and events["explain"]["llm_calls"] == 1
        assert events["explain"]["prompt_tokens"] == 100 and events["explain"]["output_tokens"] == 50
        assert events["request"]["route"] == "/api/explain" and events["request"]["status"] == 200
        assert events["request"]["llm_calls"] == 1
    else:
        assert "explain style=eli5" in out and "request method=POST route=/api/explain status=200" in out


def test_error_events_carry_the_code_not_the_message(make_client, captured_log):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    buf = captured_log("json")
    r = client.post("/api/explain", json={"topic": f"Explain {TOPIC_WORD}", "style": f"{TOPIC_WORD}-style"})
    assert r.status_code in (400, 422)
    out = buf.getvalue()
    assert TOPIC_WORD not in out
    error = [e for e in map(json.loads, out.splitlines()) if e.get("event") == "error"]
    assert error and set(error[0]) >= {"code", "status"} and "message" not in error[0]


# --- Documents and memory: real routes, real database -------------------------------------------


@pytest.mark.parametrize("log_format", ["text", "json"])
def test_ask_logs_a_structured_event_without_the_question(documents_client, ready_doc, captured_log, log_format):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(RESISTANCE))
    buf = captured_log(log_format)
    body = documents_client.post(f"/api/documents/{ready_doc['id']}/ask", json={
        "question": f"Why do {QUESTION_WORD} bacteria survive antibiotics?", "diagnostics": True},
        headers={REQUEST_ID_HEADER: "trace-ask-0001"}).json()
    out = buf.getvalue()
    assert QUESTION_WORD not in out
    # The trace links to the log line and reports the LLM work of this request.
    assert body["trace"]["requestId"] == "trace-ask-0001"
    assert body["trace"]["llm"] == {"calls": 1, "promptTokens": 100, "outputTokens": 50,
                                    "ms": body["trace"]["llm"]["ms"]}
    if log_format == "json":
        events = [json.loads(line) for line in out.splitlines()]
        ask = next(e for e in events if e.get("event") == "ask")
        assert ask["request_id"] == "trace-ask-0001" and ask["document"] == ready_doc["id"]
        assert ask["status"] == "supported" and ask["retries"] == 0 and ask["llm_calls"] == 1
        assert ask["path"][0] == "prepare" and ask["path"][-1] == "respond"  # graph is the default
        assert ask["mode"] in {m.value for m in RetrievalMode} and "total_ms" in ask
        request = next(e for e in events if e.get("event") == "request")
        assert request["route"] == "/api/documents/{document_id}/ask"  # the template, not the path
    else:
        assert f"ask document={ready_doc['id']}" in out and "status=supported" in out


def test_memory_routes_log_no_preference_topic_token_or_conversation_id(documents_client, captured_log):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(VALID_EXPLANATION))
    buf = captured_log("json")
    session = documents_client.post("/api/memory/session").json()
    token = session["sessionToken"]
    headers = {"X-Explainify-Session": token}
    assert documents_client.put("/api/memory/settings", json={"memoryEnabled": True},
                                headers=headers).status_code == 200
    assert documents_client.post("/api/memory/preferences", json={"kind": "studying", "value": PREFERENCE_WORD},
                                 headers=headers).status_code in (200, 201)
    conversation = documents_client.post("/api/conversations", json={"kind": "explain"}, headers=headers).json()["id"]
    for topic in (f"{TOPIC_WORD} migration", "explain it more simply"):
        r = documents_client.post("/api/explain", json={"topic": topic, "conversationId": conversation},
                                  headers=headers)
        assert r.status_code == 200, r.text
    documents_client.get(f"/api/conversations/{conversation}", headers=headers)
    out = buf.getvalue()
    for secret in (PREFERENCE_WORD, TOPIC_WORD, token, conversation):
        assert secret not in out, f"{secret!r} was logged"
    explains = [e for e in map(json.loads, out.splitlines()) if e.get("event") == "explain"]
    assert [e["intent"] for e in explains] == ["new", "simpler"] and all(e["conversation"] for e in explains)
    assert all(e["profile"] for e in explains)
