"""Execution traces over HTTP (Part 2, Milestone 1): explanation and quiz requests with
X-Explainify-Trace: 1, read back from GET /api/traces/{id}.

What these tests pin down:
* only stages that ran appear (no memory without a session, no retrieval or verification ever,
  no parsing after a timeout, no assembly after a failure);
* failed and retried LLM attempts are recorded as such, with the reason as a code;
* traces carry no prompts, answers, topics, explanation text, preferences, tokens or credentials;
* a trace made with a learner session can only be read with that session;
* without the header nothing changes and nothing is stored.
"""

import importlib
import json

import httpx
import pytest

from tests.conftest import VALID_EXPLANATION, VALID_QUIZ, FakeOllama, chat_reply

TRACE = {"X-Explainify-Trace": "1"}
HEADER = "X-Explainify-Session"


def traced_post(client, path, body, headers=None):
    r = client.post(path, json=body, headers={**TRACE, **(headers or {})})
    trace_id = r.headers.get("X-Explainify-Trace-Id")
    assert trace_id, "a traced request must return its trace id"
    return r, trace_id


def get_trace(client, trace_id, headers=None) -> dict:
    r = client.get(f"/api/traces/{trace_id}", headers=headers or {})
    assert r.status_code == 200, r.text
    assert r.headers["Cache-Control"] == "no-store"
    return r.json()


def names(trace: dict) -> list[str]:
    return [s["name"] for s in trace["spans"]]


def by_name(trace: dict, name: str) -> list[dict]:
    return [s for s in trace["spans"] if s["name"] == name]


def children(trace: dict, span: dict) -> list[dict]:
    return [s for s in trace["spans"] if s["parentId"] == span["id"]]


NEVER_IN_THESE_PATHS = ("retrieval", "rerank", "verify", "verification", "mcp", "embedding", "bm25", "graph")


def assert_well_formed(trace: dict) -> None:
    ids = {s["id"] for s in trace["spans"]}
    root = trace["spans"][0]
    assert root["name"] == "request" and root["parentId"] is None
    for s in trace["spans"]:
        assert s["status"] in ("ok", "error")  # nothing left running or incomplete
        assert s["parentId"] is None or s["parentId"] in ids
        assert 0 <= s["startMs"] <= s["endMs"] <= trace["durationMs"] + 0.01
        assert not any(word in s["name"] for word in NEVER_IN_THESE_PATHS), s["name"]
        assert set(s) == {"id", "parentId", "name", "status", "startedAt", "startMs", "endMs", "durationMs",
                          "meta", "error", "codeRef"}


# --- Opt-in ---------------------------------------------------------------------------------------


def test_without_the_header_nothing_is_traced_and_the_response_is_unchanged(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    plain = client.post("/api/explain", json={"topic": "Gravity"})
    assert "X-Explainify-Trace-Id" not in plain.headers
    assert len(client.app.state.trace_store) == 0
    traced, _ = traced_post(client, "/api/explain", {"topic": "Gravity"})
    assert traced.json() == plain.json()


def test_a_quiz_without_the_header_is_not_traced(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_QUIZ)))
    r = client.post("/api/quiz", json={"topic": "Gravity", "explanation": "Gravity pulls things down."})
    assert r.status_code == 200 and "X-Explainify-Trace-Id" not in r.headers
    assert len(client.app.state.trace_store) == 0


@pytest.mark.parametrize("value", ["0", "true", "yes", ""])
def test_only_the_value_1_turns_tracing_on(make_client, value):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r = client.post("/api/explain", json={"topic": "Gravity"}, headers={"X-Explainify-Trace": value})
    assert r.status_code == 200 and "X-Explainify-Trace-Id" not in r.headers


def test_routes_outside_milestone_1_ignore_the_header(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r = client.get("/api/health", headers=TRACE)
    assert "X-Explainify-Trace-Id" not in r.headers and len(client.app.state.trace_store) == 0


def test_tracing_can_be_switched_off_server_side(make_client, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_TRACING_ENABLED", "false")
    from app.core.config import get_settings
    get_settings.cache_clear()
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r = client.post("/api/explain", json={"topic": "Gravity"}, headers=TRACE)
    assert r.status_code == 200 and "X-Explainify-Trace-Id" not in r.headers


def test_cors_lets_the_browser_ask_for_a_trace_and_read_its_id(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    preflight = client.options("/api/explain", headers={
        "Origin": "http://localhost:4200", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-explainify-trace"})
    assert "x-explainify-trace" in preflight.headers["access-control-allow-headers"].lower()
    r = client.post("/api/explain", json={"topic": "Gravity"},
                    headers={**TRACE, "Origin": "http://localhost:4200"})
    assert "x-explainify-trace-id" in r.headers["access-control-expose-headers"].lower()


# --- Explanation traces ---------------------------------------------------------------------------


def test_an_explanation_trace_shows_exactly_the_stages_that_ran(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r, trace_id = traced_post(client, "/api/explain", {"topic": "Quantum computing", "style": "eli5"})
    trace = get_trace(client, trace_id)
    assert_well_formed(trace)
    assert trace["operation"] == "explain" and trace["outcome"] == {"status": "ok", "httpStatus": 200,
                                                                     "errorCode": None}
    assert r.headers["X-Request-ID"] == trace["requestId"]
    assert names(trace) == [
        "request", "request.validation", "style.selection", "prompt.construction", "model.selection",
        "llm.generate_structured", "llm.attempt", "llm.inference", "response.parsing", "output.validation",
        "response.assembly",
    ]  # no memory: no session header and no conversation
    inference = by_name(trace, "llm.inference")[0]["meta"]
    assert inference["prompt_tokens"] == 100  # meta keys are measurement names, kept snake_case
    assert inference["output_tokens"] == 50 and inference["tokens_per_second"] == 50.0
    assert inference["structured_output"] is True and inference["temperature"] == 0.6
    model = by_name(trace, "model.selection")[0]["meta"]
    assert model == {"model": "test-model", "production_default": "llama3.1", "is_production_default": False}
    assert by_name(trace, "style.selection")[0]["meta"] == {"source": "request", "style": "eli5"}
    validation = by_name(trace, "request.validation")[0]
    assert validation["startMs"] == 0.0 and validation["meta"] == {"fields_provided": ["style", "topic"]}


def test_stages_nest_under_the_call_that_ran_them(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    _, trace_id = traced_post(client, "/api/explain", {"topic": "Gravity"})
    trace = get_trace(client, trace_id)
    call = by_name(trace, "llm.generate_structured")[0]
    [attempt] = children(trace, call)
    assert [c["name"] for c in children(trace, attempt)] == ["llm.inference", "response.parsing", "output.validation"]
    for child in children(trace, attempt):
        assert attempt["startMs"] <= child["startMs"] <= child["endMs"] <= attempt["endMs"]


def test_a_reply_that_is_not_json_is_a_failed_attempt_then_a_retry(make_client):
    client = make_client(FakeOllama(chat_reply("{not json"), chat_reply(VALID_EXPLANATION)))
    r, trace_id = traced_post(client, "/api/explain", {"topic": "Gravity"})
    assert r.status_code == 200
    trace = get_trace(client, trace_id)
    first, second = by_name(trace, "llm.attempt")
    assert first["status"] == "error" and first["error"] == {"code": "invalid_output"}
    assert first["meta"] == {"attempt": 1, "of": 2, "retried": True}
    assert [(c["name"], c["status"], c["error"]) for c in children(trace, first)] == [
        ("llm.inference", "ok", None), ("response.parsing", "error", {"code": "json_invalid"})]
    assert second["status"] == "ok" and second["meta"] == {"attempt": 2, "of": 2}
    assert [c["name"] for c in children(trace, second)] == ["llm.inference", "response.parsing", "output.validation"]
    assert by_name(trace, "llm.generate_structured")[0]["meta"]["attempts_used"] == 2


def test_json_that_breaks_the_contract_fails_validation_not_parsing(make_client):
    broken = {k: v for k, v in VALID_EXPLANATION.items() if k != "summary"}
    client = make_client(FakeOllama(chat_reply(broken), chat_reply(VALID_EXPLANATION)))
    _, trace_id = traced_post(client, "/api/explain", {"topic": "Gravity"})
    trace = get_trace(client, trace_id)
    first = by_name(trace, "llm.attempt")[0]
    parsing, validation = children(trace, first)[1:]
    assert parsing["status"] == "ok"
    assert validation["status"] == "error" and validation["error"] == {"code": "invalid_output"}
    assert validation["meta"]["error_types"] == ["missing"] and validation["meta"]["error_count"] == 1


def test_a_cut_off_reply_is_recorded_with_its_reason(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION, done_reason="length"), chat_reply(VALID_EXPLANATION)))
    _, trace_id = traced_post(client, "/api/explain", {"topic": "Gravity"})
    trace = get_trace(client, trace_id)
    first = by_name(trace, "llm.attempt")[0]
    [inference] = children(trace, first)  # nothing to parse: the reply was refused first
    assert first["error"] == {"code": "llm_bad_response"}
    assert inference["status"] == "error" and inference["meta"]["failure"] == "cut_off"
    assert inference["meta"]["done_reason"] == "length"


def test_when_every_attempt_fails_the_trace_ends_in_the_error_and_nothing_is_assembled(make_client):
    client = make_client(FakeOllama(chat_reply("not json at all")))
    r, trace_id = traced_post(client, "/api/explain", {"topic": "Gravity"})
    assert r.status_code == 502
    trace = get_trace(client, trace_id)
    assert_well_formed(trace)
    assert trace["outcome"] == {"status": "error", "httpStatus": 502, "errorCode": "llm_bad_response"}
    assert [a["status"] for a in by_name(trace, "llm.attempt")] == ["error", "error"]
    assert by_name(trace, "llm.attempt")[1]["meta"]["retried"] is False
    assert by_name(trace, "llm.generate_structured")[0]["error"] == {"code": "llm_bad_response"}
    assert trace["spans"][0]["error"] == {"code": "llm_bad_response"}
    assert "response.assembly" not in names(trace) and "output.validation" not in names(trace)


@pytest.mark.parametrize("failure, code", [(httpx.ReadTimeout, "llm_timeout"), (httpx.ConnectError, "llm_unavailable")])
def test_timeouts_and_outages_are_not_retried_and_nothing_after_them_ran(make_client, failure, code):
    client = make_client(FakeOllama(failure))
    r, trace_id = traced_post(client, "/api/explain", {"topic": "Gravity"})
    trace = get_trace(client, trace_id)
    assert trace["outcome"]["errorCode"] == code
    [attempt] = by_name(trace, "llm.attempt")  # one attempt: these errors are not retried
    [inference] = children(trace, attempt)
    assert attempt["error"] == inference["error"] == {"code": code}
    assert "response.parsing" not in names(trace) and "response.assembly" not in names(trace)


def test_an_invalid_request_is_traced_as_failed_validation_and_nothing_else(make_client):
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    client = make_client(fake)
    r, trace_id = traced_post(client, "/api/explain", {"topic": "   ", "style": "pirate"})
    assert r.status_code == 422 and fake.chat_requests == []
    trace = get_trace(client, trace_id)
    assert names(trace) == ["request", "request.validation"]
    validation = trace["spans"][1]
    assert validation["status"] == "error" and validation["error"] == {"code": "invalid_request"}
    assert validation["meta"]["error_count"] == 2
    assert "pirate" not in json.dumps(trace)


# --- Quiz traces ------------------------------------------------------------------------------------


def test_a_quiz_trace_records_the_prompt_the_attempt_and_the_shuffle(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_QUIZ)))
    r, trace_id = traced_post(client, "/api/quiz", {"topic": "Gravity", "explanation": "Gravity pulls things down."})
    assert r.status_code == 200
    trace = get_trace(client, trace_id)
    assert_well_formed(trace)
    assert trace["operation"] == "quiz"
    assert names(trace) == [
        "request", "request.validation", "prompt.construction", "model.selection", "llm.generate_structured",
        "llm.attempt", "llm.inference", "response.parsing", "output.validation", "quiz.shuffle", "response.assembly",
    ]
    prompt = by_name(trace, "prompt.construction")[0]["meta"]
    assert prompt["template"] == "quiz" and prompt["question_count"] == 5 and prompt["difficulty_set"] is False
    assert prompt["source_chars"] == len("Gravity pulls things down.")
    shuffle = by_name(trace, "quiz.shuffle")[0]["meta"]
    assert shuffle["correct_before"] == [0] * 5  # where the model put every right answer
    assert shuffle["correct_after"] == [q["correctIndex"] for q in r.json()["questions"]]


def test_a_failed_quiz_is_traced_too(make_client):
    client = make_client(FakeOllama(httpx.ReadTimeout))
    r, trace_id = traced_post(client, "/api/quiz", {"topic": "Gravity", "explanation": "Gravity pulls things down."})
    trace = get_trace(client, trace_id)
    assert r.status_code == 504 and trace["outcome"]["errorCode"] == "llm_timeout"
    assert "quiz.shuffle" not in names(trace)


# --- Reading traces ---------------------------------------------------------------------------------


@pytest.mark.parametrize("trace_id", ["0" * 32, "not-a-trace", "A" * 32])
def test_unknown_or_malformed_ids_are_404(make_client, trace_id):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r = client.get(f"/api/traces/{trace_id}")
    assert r.status_code == 404 and r.json()["error"]["code"] == "trace_not_found"


def test_expired_traces_are_gone(make_client, monkeypatch):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    _, trace_id = traced_post(client, "/api/explain", {"topic": "Gravity"})
    store = client.app.state.trace_store
    real = store._clock
    monkeypatch.setattr(store, "_clock", lambda: real() + 31 * 60)
    assert client.get(f"/api/traces/{trace_id}").status_code == 404


def test_the_store_uses_the_configured_limits(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    store = client.app.state.trace_store
    assert store.max_traces == 200 and store.ttl_seconds == 30 * 60


def test_code_references_point_at_real_code(make_client):
    client = make_client(FakeOllama(chat_reply("{bad"), chat_reply(VALID_EXPLANATION)))
    refs = set()
    _, t1 = traced_post(client, "/api/explain", {"topic": "Gravity"})
    refs |= {s["codeRef"] for s in get_trace(client, t1)["spans"]}
    client2 = make_client(FakeOllama(chat_reply(VALID_QUIZ)))
    _, t2 = traced_post(client2, "/api/quiz", {"topic": "Gravity", "explanation": "Gravity pulls."})
    refs |= {s["codeRef"] for s in get_trace(client2, t2)["spans"]}
    refs.discard(None)
    assert refs
    for ref in refs:
        module, _, qualname = ref.partition(":")
        target = importlib.import_module(module)
        for part in qualname.split("."):
            target = getattr(target, part)
        assert callable(target), ref


# --- Sessions, memory and leaks (real test database) -------------------------------------------------


@pytest.fixture
def db_client(documents_client):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(VALID_EXPLANATION))
    return documents_client


def new_session(client) -> dict:
    token = client.post("/api/memory/session").json()["sessionToken"]
    headers = {HEADER: token}
    assert client.put("/api/memory/settings", json={"memoryEnabled": True}, headers=headers).status_code == 200
    return headers


def test_a_trace_made_with_a_session_is_readable_only_by_that_session(db_client):
    mine, theirs = new_session(db_client), new_session(db_client)
    _, trace_id = traced_post(db_client, "/api/explain", {"topic": "Gravity"}, headers=mine)
    assert get_trace(db_client, trace_id, headers=mine)["operation"] == "explain"
    for headers in ({}, theirs, {HEADER: "not-a-real-session"}):
        r = db_client.get(f"/api/traces/{trace_id}", headers=headers)
        assert r.status_code == 404 and r.json()["error"]["code"] == "trace_not_found"


def test_memory_stages_appear_only_when_memory_was_used_and_carry_categories_not_values(db_client):
    headers = new_session(db_client)
    for kind, value in (("studying", "Zorblax thermodynamics finals"), ("style", "technical")):
        r = db_client.post("/api/memory/preferences", json={"kind": kind, "value": value}, headers=headers)
        assert r.status_code == 201, r.text
    r, trace_id = traced_post(db_client, "/api/explain", {"topic": "Zorblax entropy"}, headers=headers)
    assert r.status_code == 200 and r.json()["personalised"] is True
    trace = get_trace(db_client, trace_id, headers=headers)
    assert_well_formed(trace)
    read = by_name(trace, "memory.preferences.read")[0]["meta"]
    assert read == {"found": True, "categories": ["style", "studying"]}
    assert by_name(trace, "style.selection")[0]["meta"] == {"source": "saved", "style": None}
    # The saved "studying" item shares a word with the topic, so the profile adds prompt lines.
    assert by_name(trace, "memory.personalisation")[0]["meta"]["prompt_lines_added"] >= 1
    text = json.dumps(trace)
    assert "Zorblax" not in text and "thermodynamics" not in text and '"technical"' not in text


def test_a_follow_up_in_a_conversation_shows_the_memory_it_used(db_client):
    headers = new_session(db_client)
    conversation = db_client.post("/api/conversations", json={"kind": "explain"}, headers=headers).json()["id"]
    assert db_client.post("/api/explain", json={"topic": "Photosynthesis", "conversationId": conversation},
                          headers=headers).status_code == 200
    r, trace_id = traced_post(db_client, "/api/explain", {"topic": "make it simpler", "conversationId": conversation},
                              headers=headers)
    assert r.status_code == 200
    trace = get_trace(db_client, trace_id, headers=headers)
    assert_well_formed(trace)
    assert names(trace)[:6] == ["request", "request.validation", "memory.conversation.open",
                                "memory.preferences.read", "memory.turns.read", "follow_up.resolve"]
    assert by_name(trace, "memory.turns.read")[0]["meta"] == {"turns_loaded": 1}
    assert by_name(trace, "follow_up.resolve")[0]["meta"] == {"intent": "simpler", "based_on_turns": 1,
                                                              "adds_instruction": False}
    assert by_name(trace, "memory.turn.save")[0]["meta"] == {"saved": True, "turns": 2}
    text = json.dumps(trace)
    assert conversation not in text and "Photosynthesis" not in text and "make it" not in text


def test_nothing_sensitive_ever_reaches_a_trace(db_client, monkeypatch):
    """Everything sent, saved or generated in these requests, searched for in the traces."""
    headers = new_session(db_client)
    token = headers[HEADER]
    secret_topic = "Quokkas of Rottnest"
    secret_text = "Marsupial photosynthesis is a mnemonic for exam seven."
    db_client.post("/api/memory/preferences", json={"kind": "knowledge_gap", "value": "fermented lemur maths"},
                   headers=headers)
    db_client.post("/api/memory/preferences", json={"kind": "difficulty", "value": "hard"}, headers=headers)
    db_client.app.state.fake_ollama = FakeOllama(chat_reply(VALID_EXPLANATION), chat_reply(VALID_QUIZ))
    _, t1 = traced_post(db_client, "/api/explain", {"topic": secret_topic, "style": "eli5"}, headers=headers)
    _, t2 = traced_post(db_client, "/api/quiz", {"topic": secret_topic, "explanation": secret_text}, headers=headers)
    sent_prompts = [m["content"] for req in db_client.app.state.fake_ollama.chat_requests for m in req["messages"]]
    from app.core.config import get_settings
    settings = get_settings()

    for trace_id in (t1, t2):
        r = db_client.get(f"/api/traces/{trace_id}", headers=headers)
        text = r.text
        forbidden = [
            secret_topic, "Quokka", "Rottnest", secret_text, "Marsupial", "lemur", '"hard"', token,
            settings.database_url, settings.database_url.split("@")[0], settings.ollama_url,
            VALID_EXPLANATION["summary"], VALID_EXPLANATION["title"], VALID_QUIZ["questions"][0]["question"],
            "right 0", "Because.",
        ] + [p[:60] for p in sent_prompts]  # any prompt, system or user
        for value in forbidden:
            assert value not in text, f"{value[:40]!r} leaked into a trace"
        assert "://" not in text  # no URL of any kind (database, Ollama)
        for span in r.json()["spans"]:
            for key, value in span["meta"].items():
                assert not isinstance(value, str) or (" " not in value and len(value) <= 64), (key, value)


# --- The workflow's structure (Milestone 3: drawn by Under the Hood) ---------------------------------


def test_the_answer_graph_is_served_from_the_compiled_workflow(make_client):
    from app.services.answering.graph import NODES

    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r = client.get("/api/workflows/answer-graph")
    assert r.status_code == 200
    body = r.json()
    assert set(body["nodes"]) == {*NODES, "__start__", "__end__"}
    edges = {(e["source"], e["target"]): e["conditional"] for e in body["edges"]}
    assert edges[("__start__", "prepare")] is False
    assert edges[("verify", "generate")] is True  # the retry loop
    assert edges[("retrieve", "select_context")] is False
    assert all(e["source"] in body["nodes"] and e["target"] in body["nodes"] for e in body["edges"])
