"""Stage 4: conversations through the MCP tools (in-memory MCP client, real test database)."""

import uuid

import pytest

from tests.conftest import VALID_EXPLANATION, FakeOllama, chat_reply
from tests.test_mcp_server import SUPPORTED, connect, documents, error_of, structured  # noqa: F401  (fixture)

pytestmark = pytest.mark.anyio


@pytest.fixture
def db_env(clean_test_db, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("EXPLAINIFY_DATABASE_URL", clean_test_db)
    monkeypatch.setenv("EXPLAINIFY_MODEL", "test-model")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def test_explain_topic_conversation(db_env):
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    async with connect(fake) as client:
        first = structured(await client.call_tool(
            "explain_topic", {"topic": "Photosynthesis", "style": "technical", "new_conversation": True}))
        conversation = first["conversation"]["id"]
        assert first["conversation"]["turns"] == 1 and first["style"] == "technical"
        simpler = structured(await client.call_tool(
            "explain_topic", {"topic": "make it simpler", "conversation_id": conversation}))
    assert (simpler["topic"], simpler["style"]) == ("Photosynthesis", "simple")
    assert simpler["followUp"]["intent"] == "simpler"
    assert simpler["conversation"] == {"id": conversation, "turns": 2, "saved": True}


async def test_without_conversation_arguments_explain_topic_is_unchanged(db_env):
    async with connect(FakeOllama(chat_reply(VALID_EXPLANATION))) as client:
        body = structured(await client.call_tool("explain_topic", {"topic": "Gravity"}))
    assert body["style"] == "simple" and body["conversation"] is None and body["personalised"] is False


@pytest.mark.parametrize("arguments, code", [
    ({"conversation_id": str(uuid.uuid4())}, "conversation_not_found"),
    ({"conversation_id": "not-a-uuid"}, "invalid_request"),
    ({"conversation_id": str(uuid.uuid4()), "new_conversation": True}, "invalid_request"),
])
async def test_conversation_errors(db_env, arguments, code):
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    async with connect(fake) as client:
        result = await client.call_tool("explain_topic", {"topic": "make it simpler", **arguments})
    assert error_of(result)["code"] == code and fake.chat_requests == []


async def test_a_follow_up_needs_something_to_follow(db_env):
    async with connect(FakeOllama(chat_reply(VALID_EXPLANATION))) as client:
        result = await client.call_tool("explain_topic", {"topic": "make it simpler", "new_conversation": True})
    assert error_of(result)["code"] == "nothing_to_follow_up"


async def test_ask_document_conversation(documents):
    doc_id = documents()
    fake = FakeOllama(chat_reply(SUPPORTED))
    async with connect(fake) as client:
        first = structured(await client.call_tool("ask_document", {
            "question": "Why do bacteria survive antibiotics?", "new_conversation": True}))
        conversation = first["answer"]["conversation"]["id"]
        fake.replies = [chat_reply({"question": "How do bacteria survive antibiotics?"}), chat_reply(SUPPORTED)]
        documents("second.pdf")  # two documents now: the conversation still knows which one
        second = structured(await client.call_tool("ask_document", {
            "question": "How do they do it?", "conversation_id": conversation}))
        other = await client.call_tool("ask_document", {
            "question": "How do they do it?", "conversation_id": conversation, "document_id": doc_id + 1})
    assert first["documentId"] == second["documentId"] == doc_id
    assert second["answer"]["rewrittenQuestion"] == "How do bacteria survive antibiotics?"
    assert second["answer"]["conversation"]["turns"] == 2
    assert error_of(other)["code"] == "conversation_mismatch"


async def test_an_mcp_conversation_is_not_an_explain_conversation(documents):
    documents()
    async with connect(FakeOllama(chat_reply(VALID_EXPLANATION))) as client:
        explained = structured(await client.call_tool("explain_topic", {"topic": "Gravity", "new_conversation": True}))
        result = await client.call_tool("ask_document", {
            "question": "Why do bacteria survive?", "conversation_id": explained["conversation"]["id"]})
    assert error_of(result)["code"] == "conversation_mismatch"
