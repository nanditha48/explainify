"""
Stage 4 memory over HTTP, against the real test database (fake LLM and models):
sessions, preferences, conversations, follow-ups, isolation between sessions, expiry, memory
turned off, and database failures.
"""

import uuid

import psycopg
import pytest

from app.core.config import get_settings
from app.core.errors import DatabaseUnavailableError
from app.db.memory_repo import MemoryRepository
from tests.conftest import VALID_EXPLANATION, VALID_QUIZ, FakeOllama, chat_reply
from tests.test_documents_api import guide_bytes, ready_doc, upload  # noqa: F401  (fixtures)

SUPPORTED = {"answer": "Resistant survivors multiply [1].", "cited_sources": [1], "supported": True}
HEADER = "X-Explainify-Session"


def new_session(client, enable: bool = False) -> dict:
    r = client.post("/api/memory/session")
    assert r.status_code == 201, r.text
    headers = {HEADER: r.json()["sessionToken"]}
    if enable:
        assert client.put("/api/memory/settings", json={"memoryEnabled": True}, headers=headers).status_code == 200
    return headers


def start(client, headers=None, kind="explain", document_id=None) -> str:
    body = {"kind": kind} | ({"documentId": document_id} if document_id else {})
    r = client.post("/api/conversations", json=body, headers=headers or {})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def explain(client, topic, headers=None, conversation=None, **extra):
    body = {"topic": topic, **extra} | ({"conversationId": conversation} if conversation else {})
    return client.post("/api/explain", json=body, headers=headers or {})


def last_prompt(client) -> str:
    return client.app.state.fake_ollama.chat_requests[-1]["messages"][1]["content"]


def sql(statement: str, *params) -> None:
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute(statement, params)


@pytest.fixture
def client(documents_client):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(VALID_EXPLANATION))
    return documents_client


# --- Sessions and preferences -----------------------------------------------------------------


def test_a_new_session_has_memory_off_and_nothing_saved(client):
    r = client.post("/api/memory/session")
    body = r.json()
    assert r.status_code == 201 and body["memoryEnabled"] is False and len(body["sessionToken"]) >= 40
    memory = client.get("/api/memory", headers={HEADER: body["sessionToken"]}).json()
    assert memory["memoryEnabled"] is False and memory["preferences"] == []
    assert memory["retention"] == {"conversationHours": 24.0, "sessionDays": 90.0}


def test_the_token_is_stored_only_as_a_hash(client):
    token = new_session(client)[HEADER]
    with psycopg.connect(get_settings().database_url) as conn:
        stored = [row[0] for row in conn.execute("SELECT token_hash FROM learner_sessions")]
    assert token not in stored and len(stored) == 1 and len(stored[0]) == 64


@pytest.mark.parametrize("headers", [{}, {HEADER: "not-a-real-session"}])
def test_missing_or_unknown_sessions(client, headers):
    r = client.get("/api/memory", headers=headers)
    assert r.status_code == 404 and r.json()["error"]["code"] == "session_not_found"


def test_nothing_is_saved_while_memory_is_off(client):
    headers = new_session(client)
    r = client.post("/api/memory/preferences", json={"kind": "style", "value": "eli5"}, headers=headers)
    assert r.status_code == 409 and r.json()["error"]["code"] == "memory_off"
    assert client.get("/api/memory", headers=headers).json()["preferences"] == []


def test_create_update_delete_and_clear_preferences(client):
    headers = new_session(client, enable=True)
    add = lambda kind, value: client.post("/api/memory/preferences", json={"kind": kind, "value": value},  # noqa: E731
                                          headers=headers)
    style = add("style", "Technical").json()
    assert style["value"] == "technical"
    assert add("style", "eli5").json()["id"] == style["id"]  # one style: saving replaces it
    gap = add("knowledge_gap", "fractions").json()
    add("studying", "organic chemistry")
    assert add("studying", "organic chemistry").status_code == 201  # the same value twice is kept once
    prefs = client.get("/api/memory", headers=headers).json()["preferences"]
    assert sorted((p["kind"], p["value"]) for p in prefs) == [
        ("knowledge_gap", "fractions"), ("studying", "organic chemistry"), ("style", "eli5")]

    r = client.put(f"/api/memory/preferences/{gap['id']}", json={"value": "long division"}, headers=headers)
    assert r.status_code == 200 and r.json()["value"] == "long division"
    assert client.delete(f"/api/memory/preferences/{gap['id']}", headers=headers).status_code == 204
    assert client.delete(f"/api/memory/preferences/{gap['id']}", headers=headers).status_code == 404
    assert client.delete("/api/memory/preferences", headers=headers).status_code == 204
    assert client.get("/api/memory", headers=headers).json()["preferences"] == []


@pytest.mark.parametrize("kind, value, code", [
    ("style", "poetic", "invalid_preference"),
    ("studying", "email me: me@example.com", "invalid_preference"),
    ("hobby", "chess", "invalid_request"),
])
def test_invalid_or_personal_preferences_are_refused(client, kind, value, code):
    headers = new_session(client, enable=True)
    r = client.post("/api/memory/preferences", json={"kind": kind, "value": value}, headers=headers)
    assert r.status_code == 422 and r.json()["error"]["code"] == code
    assert client.get("/api/memory", headers=headers).json()["preferences"] == []


def test_list_preferences_are_limited(client, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_MEMORY_MAX_PREFERENCES_PER_KIND", "2")
    get_settings.cache_clear()
    headers = new_session(client, enable=True)
    for value in ("a topic", "b topic"):
        client.post("/api/memory/preferences", json={"kind": "studying", "value": value}, headers=headers)
    r = client.post("/api/memory/preferences", json={"kind": "studying", "value": "c topic"}, headers=headers)
    assert r.status_code == 422 and "up to 2" in r.json()["error"]["message"]


def test_turning_memory_off_keeps_but_stops_using_preferences_and_deleting_still_works(client):
    headers = new_session(client, enable=True)
    pref = client.post("/api/memory/preferences", json={"kind": "style", "value": "eli5"}, headers=headers).json()
    client.put("/api/memory/settings", json={"memoryEnabled": False}, headers=headers)
    r = explain(client, "Gravity", headers)
    assert r.json()["style"] == "simple" and r.json()["personalised"] is False
    assert client.delete(f"/api/memory/preferences/{pref['id']}", headers=headers).status_code == 204


def test_forget_me_deletes_the_session_its_preferences_and_conversations(client):
    headers = new_session(client, enable=True)
    client.post("/api/memory/preferences", json={"kind": "studying", "value": "gravity"}, headers=headers)
    conversation = start(client, headers)
    assert client.delete("/api/memory", headers=headers).status_code == 204
    assert client.get("/api/memory", headers=headers).status_code == 404
    with psycopg.connect(get_settings().database_url) as conn:
        counts = [conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                  for t in ("learner_sessions", "learner_preferences", "conversations")]
    assert counts == [0, 0, 0], conversation


# --- Isolation --------------------------------------------------------------------------------


def test_one_session_cannot_reach_another_sessions_memory(client):
    alice, bob = new_session(client, enable=True), new_session(client, enable=True)
    pref = client.post("/api/memory/preferences", json={"kind": "studying", "value": "black holes"},
                       headers=alice).json()
    conversation = start(client, alice)
    explain(client, "Black holes", alice, conversation)

    assert client.get("/api/memory", headers=bob).json()["preferences"] == []
    for call in (
        lambda: client.put(f"/api/memory/preferences/{pref['id']}", json={"value": "x"}, headers=bob),
        lambda: client.delete(f"/api/memory/preferences/{pref['id']}", headers=bob),
        lambda: client.get(f"/api/conversations/{conversation}", headers=bob),
        lambda: client.delete(f"/api/conversations/{conversation}", headers=bob),
        lambda: client.get(f"/api/conversations/{conversation}"),  # no session at all
        lambda: explain(client, "make it simpler", bob, conversation),
    ):
        r = call()
        assert r.status_code == 404, r.text
        assert r.json()["error"]["code"] in ("preference_not_found", "conversation_not_found")
    client.delete("/api/memory/preferences", headers=bob)  # clearing Bob's clears only Bob's
    assert len(client.get("/api/memory", headers=alice).json()["preferences"]) == 1
    turns = client.get(f"/api/conversations/{conversation}", headers=alice).json()["turns"]
    assert [t["question"] for t in turns] == ["Black holes"]


def test_an_unowned_conversation_is_not_readable_with_a_session(client):
    conversation = start(client)  # no header: no owner (like MCP)
    assert client.get(f"/api/conversations/{conversation}").status_code == 200
    assert client.get(f"/api/conversations/{conversation}", headers=new_session(client)).status_code == 404


def test_a_conversation_id_that_never_existed(client):
    r = explain(client, "Gravity", conversation=str(uuid.uuid4()))
    assert r.status_code == 404 and r.json()["error"]["code"] == "conversation_not_found"
    assert client.app.state.fake_ollama.chat_requests == []


# --- Explanation conversations ----------------------------------------------------------------


def test_without_conversation_or_session_the_explanation_is_unchanged(client):
    r = explain(client, "Gravity")
    body = r.json()
    assert r.status_code == 200 and body["conversation"] is None and body["followUp"] is None
    assert body["personalised"] is False and "learner_profile" not in last_prompt(client)


def test_follow_ups_in_a_conversation(client):
    headers = new_session(client)
    conversation = start(client, headers)
    first = explain(client, "Photosynthesis", headers, conversation, style="technical").json()
    assert first["conversation"]["turns"] == 1 and first["followUp"]["intent"] is None

    simpler = explain(client, "Make it simpler", headers, conversation).json()
    assert (simpler["topic"], simpler["style"]) == ("Photosynthesis", "simple")
    assert simpler["followUp"] == {"original": "Make it simpler", "intent": "simpler", "basedOn": ["Photosynthesis"]}
    assert "Photosynthesis" in last_prompt(client)

    another = explain(client, "Give me another example", headers, conversation).json()
    assert another["topic"] == "Photosynthesis" and "Email^spam^filters." in last_prompt(client)

    explain(client, "Respiration", headers, conversation)
    compared = explain(client, "Can you compare the two?", headers, conversation).json()
    assert compared["topic"] == "Photosynthesis compared with Respiration"
    previous = explain(client, "What about the previous concept?", headers, conversation).json()
    assert previous["topic"] == "Photosynthesis"

    stored = client.get(f"/api/conversations/{conversation}", headers=headers).json()
    assert [t["question"] for t in stored["turns"]] == [
        "Photosynthesis", "Make it simpler", "Give me another example", "Respiration",
        "Can you compare the two?", "What about the previous concept?"]
    assert stored["turns"][1]["resolved"] == "Photosynthesis" and stored["turns"][0]["resolved"] is None
    assert stored["turns"][0]["answer"] == VALID_EXPLANATION["summary"]


def test_two_conversations_in_one_session_do_not_share_turns(client):
    """Stage 5: no cross-conversation contamination, even within one session."""
    headers = new_session(client)
    first, second = start(client, headers), start(client, headers)
    explain(client, "Photosynthesis", headers, first)
    explain(client, "Volcanoes", headers, second)
    simpler = explain(client, "Make it simpler", headers, second).json()
    assert simpler["topic"] == "Volcanoes" and "Photosynthesis" not in last_prompt(client)
    # Each conversation has only one topic, so neither can go back to the other's.
    r = explain(client, "What about the previous concept?", headers, second)
    assert r.status_code == 422 and r.json()["error"]["code"] == "nothing_to_follow_up"
    assert [t["question"] for t in client.get(f"/api/conversations/{first}", headers=headers).json()["turns"]] == [
        "Photosynthesis"]


def test_a_follow_up_with_nothing_to_follow(client):
    conversation = start(client)
    r = explain(client, "Make it simpler", conversation=conversation)
    assert r.status_code == 422 and r.json()["error"]["code"] == "nothing_to_follow_up"
    assert client.app.state.fake_ollama.chat_requests == []


def test_only_the_configured_number_of_turns_is_kept(client, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_MEMORY_MAX_STORED_TURNS", "2")
    get_settings.cache_clear()
    conversation = start(client)
    for topic in ("Gravity", "Magnets", "Volcanoes"):
        explain(client, topic, conversation=conversation)
    turns = client.get(f"/api/conversations/{conversation}").json()["turns"]
    assert [t["question"] for t in turns] == ["Magnets", "Volcanoes"]


def test_expired_conversations_are_gone(client):
    conversation = start(client)
    sql("UPDATE conversations SET last_active_at = now() - interval '25 hours'")
    r = explain(client, "Make it simpler", conversation=conversation)
    assert r.status_code == 410 and r.json()["error"]["code"] == "conversation_expired"
    assert explain(client, "Make it simpler", conversation=conversation).status_code == 404  # deleted


def test_expired_sessions_and_conversations_are_purged(client):
    headers = new_session(client)
    start(client, headers)
    sql("UPDATE learner_sessions SET last_seen_at = now() - interval '91 days'")
    assert client.get("/api/memory", headers=headers).status_code == 404  # expired: not usable
    client.post("/api/memory/session")  # creating a session purges what has expired
    with psycopg.connect(get_settings().database_url) as conn:
        assert conn.execute("SELECT count(*) FROM conversations").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM learner_sessions").fetchone()[0] == 1


def test_a_conversation_is_for_one_kind_and_one_document(client, ready_doc):
    explain_conv = start(client)
    r = client.post(f"/api/documents/{ready_doc['id']}/ask", json={"question": "Why do bacteria survive?",
                                                                   "conversationId": explain_conv})
    assert r.status_code == 409 and r.json()["error"]["code"] == "conversation_mismatch"
    doc_conv = start(client, kind="document", document_id=ready_doc["id"])
    assert explain(client, "Gravity", conversation=doc_conv).status_code == 409


def test_a_failed_save_still_returns_the_explanation(client, monkeypatch):
    async def down(*args, **kwargs):
        raise DatabaseUnavailableError("down")

    conversation = start(client)
    monkeypatch.setattr(MemoryRepository, "add_turn", down)
    r = explain(client, "Gravity", conversation=conversation)
    assert r.status_code == 200 and r.json()["conversation"]["saved"] is False


def test_conversations_need_server_memory_on(client, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_MEMORY_ENABLED", "false")
    get_settings.cache_clear()
    for r in (client.post("/api/memory/session"), client.post("/api/conversations", json={"kind": "explain"})):
        assert r.status_code == 409 and r.json()["error"]["code"] == "memory_disabled"
    assert explain(client, "Gravity", {HEADER: "anything"}).status_code == 200  # explanations still work


# --- Personalisation --------------------------------------------------------------------------


def test_saved_preferences_shape_explanations_only_where_relevant(client):
    headers = new_session(client, enable=True)
    for kind, value in (("style", "eli5"), ("learning_preference", "examples from cooking"),
                        ("knowledge_gap", "gravity and orbits"), ("studying", "fractions")):
        client.post("/api/memory/preferences", json={"kind": kind, "value": value}, headers=headers)

    body = explain(client, "Gravity", headers).json()
    prompt = last_prompt(client)
    assert body["style"] == "eli5" and body["personalised"] is True
    assert "examples from cooking" in prompt and "gravity and orbits" in prompt and "fractions" not in prompt

    assert explain(client, "Gravity", headers, style="technical").json()["style"] == "technical"  # explicit wins
    explain(client, "Gravity")  # no session: no profile
    assert "learner_profile" not in last_prompt(client)


def test_saved_difficulty_is_the_quiz_default(client):
    headers = new_session(client, enable=True)
    client.post("/api/memory/preferences", json={"kind": "difficulty", "value": "hard"}, headers=headers)
    client.app.state.fake_ollama = FakeOllama(chat_reply(VALID_QUIZ))
    body = {"topic": "Gravity", "explanation": "Gravity pulls masses together. " * 3}
    assert client.post("/api/quiz", json=body, headers=headers).status_code == 200
    assert "hard" in last_prompt(client).lower()
    client.post("/api/quiz", json=body)
    plain = last_prompt(client)
    assert client.post("/api/quiz", json=body | {"difficulty": "easy"}, headers=headers).status_code == 200
    assert last_prompt(client) != plain  # an explicit difficulty is used as given


def test_preferences_are_never_used_for_document_answers(client, ready_doc):
    headers = new_session(client, enable=True)
    client.post("/api/memory/preferences", json={"kind": "learning_preference", "value": "bacteria jokes"},
                headers=headers)
    client.app.state.fake_ollama = FakeOllama(chat_reply(SUPPORTED))
    r = client.post(f"/api/documents/{ready_doc['id']}/ask", json={"question": "Why do bacteria survive antibiotics?"},
                    headers=headers)
    assert r.status_code == 200
    assert all("bacteria jokes" not in m["content"] for req in client.app.state.fake_ollama.chat_requests
               for m in req["messages"])


# --- Document conversations -------------------------------------------------------------------


def test_document_follow_ups_use_the_stored_conversation(client, ready_doc):
    headers = new_session(client)
    conversation = start(client, headers, "document", ready_doc["id"])
    url = f"/api/documents/{ready_doc['id']}/ask"
    client.app.state.fake_ollama = FakeOllama(chat_reply(SUPPORTED))
    first = client.post(url, json={"question": "Why do bacteria survive antibiotics?", "conversationId": conversation},
                        headers=headers).json()
    assert first["conversation"]["turns"] == 1 and first["conversation"]["saved"] is True

    client.app.state.fake_ollama = FakeOllama(chat_reply({"question": "How do bacteria survive antibiotics?"}),
                                              chat_reply(SUPPORTED))
    second = client.post(url, json={"question": "How do they do it?", "conversationId": conversation,
                                    "diagnostics": True}, headers=headers).json()
    assert second["question"] == "How do they do it?"
    assert second["rewrittenQuestion"] == "How do bacteria survive antibiotics?"
    assert second["trace"]["memory"] == {"turnsLoaded": 1, "saved": True}
    rewrite_prompt = client.app.state.fake_ollama.chat_requests[0]["messages"][1]["content"]
    assert "Why^do^bacteria" in rewrite_prompt or "Why do bacteria" in rewrite_prompt

    turns = client.get(f"/api/conversations/{conversation}", headers=headers).json()["turns"]
    assert [(t["question"], t["resolved"]) for t in turns] == [
        ("Why do bacteria survive antibiotics?", None),
        ("How do they do it?", "How do bacteria survive antibiotics?")]


def test_conversation_and_client_history_together_are_refused(client, ready_doc):
    conversation = start(client, kind="document", document_id=ready_doc["id"])
    r = client.post(f"/api/documents/{ready_doc['id']}/ask", json={
        "question": "How do they do it?", "conversationId": conversation,
        "history": [{"question": "Why?", "answer": "Because."}]})
    assert r.status_code == 422


def test_deleting_a_document_deletes_its_conversations(client, ready_doc):
    conversation = start(client, kind="document", document_id=ready_doc["id"])
    assert client.delete(f"/api/documents/{ready_doc['id']}").status_code == 204
    assert client.get(f"/api/conversations/{conversation}").status_code == 404


def test_a_document_conversation_needs_an_existing_document(client):
    r = client.post("/api/conversations", json={"kind": "document", "documentId": 999})
    assert r.status_code == 404
    r = client.post("/api/conversations", json={"kind": "explain", "documentId": 1})
    assert r.status_code == 422


def test_logs_hold_no_conversation_text_or_ids(client, caplog):
    conversation = start(client)
    with caplog.at_level("INFO", logger="explainify"):
        explain(client, "Gravity secret topic", conversation=conversation)
        explain(client, "make it simpler", conversation=conversation)
    text = caplog.text
    assert "memory explain" in text
    assert "Gravity secret topic" not in text and "make it simpler" not in text and conversation not in text


# --- The database down ------------------------------------------------------------------------


def test_with_the_database_down(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    # A session header can't be checked: explain anyway, without personalisation.
    r = explain(client, "Gravity", {HEADER: "some-token"})
    assert r.status_code == 200 and r.json()["personalised"] is False
    # A conversation can't be continued without its turns: say so rather than lose them silently.
    r = explain(client, "make it simpler", conversation=str(uuid.uuid4()))
    assert r.status_code == 503 and r.json()["error"]["code"] == "database_unavailable"
    assert client.post("/api/memory/session").status_code == 503
