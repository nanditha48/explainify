import httpx
import pytest

from app.schemas.explanation import ExplanationDraft
from app.services.llm_service import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    ModelNotFoundError,
    Prompt,
)
from tests.conftest import VALID_EXPLANATION, FakeOllama, chat_reply

pytestmark = pytest.mark.anyio

PROMPT = Prompt(system="sys", user="user")


async def test_returns_validated_object_and_sends_schema_and_options():
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    draft = await fake.client(num_ctx=2048, max_tokens=999).generate_structured(PROMPT, ExplanationDraft)

    assert draft.title == "Machines That Learn"
    sent = fake.chat_requests[0]
    assert sent["model"] == "test-model"
    assert sent["stream"] is False
    assert sent["format"] == ExplanationDraft.model_json_schema()
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]
    assert sent["options"] == {"temperature": 0.5, "top_p": 0.9, "num_ctx": 2048, "num_predict": 999}


async def test_a_configured_seed_is_sent_for_reproducible_runs():
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    await fake.client(seed=1234).generate_structured(PROMPT, ExplanationDraft)
    assert fake.chat_requests[0]["options"]["seed"] == 1234


async def test_retries_once_after_malformed_json_then_succeeds():
    fake = FakeOllama(chat_reply("{not json"), chat_reply(VALID_EXPLANATION))
    draft = await fake.client().generate_structured(PROMPT, ExplanationDraft)
    assert draft.summary
    assert len(fake.chat_requests) == 2


async def test_gives_up_after_retries_on_schema_mismatch():
    fake = FakeOllama(chat_reply({"title": "only a title"}))
    with pytest.raises(LLMResponseError, match="wrong format"):
        await fake.client(max_retries=2).generate_structured(PROMPT, ExplanationDraft)
    assert len(fake.chat_requests) == 3


@pytest.mark.parametrize(
    "reply",
    [chat_reply(VALID_EXPLANATION, done_reason="length"), chat_reply("   "), (200, {"no": "message"})],
    ids=["truncated", "empty", "missing-message"],
)
async def test_incomplete_replies_are_rejected(reply):
    with pytest.raises(LLMResponseError):
        await FakeOllama(reply).client(max_retries=0).generate_structured(PROMPT, ExplanationDraft)


async def test_connection_refused_means_unavailable_and_is_not_retried():
    fake = FakeOllama(httpx.ConnectError)
    with pytest.raises(LLMUnavailableError, match="Can't reach Ollama"):
        await fake.client(max_retries=3).generate_structured(PROMPT, ExplanationDraft)
    assert len(fake.chat_requests) == 1


async def test_slow_model_raises_timeout():
    with pytest.raises(LLMTimeoutError, match="longer than 5 seconds"):
        await FakeOllama(httpx.ReadTimeout).client().generate_structured(PROMPT, ExplanationDraft)


async def test_missing_model_gives_pull_command():
    fake = FakeOllama((404, {"error": "model 'test-model' not found"}))
    with pytest.raises(ModelNotFoundError, match="ollama pull test-model"):
        await fake.client().generate_structured(PROMPT, ExplanationDraft)


async def test_ollama_server_error_is_reported():
    fake = FakeOllama((500, {"error": "out of memory"}))
    with pytest.raises(LLMResponseError):
        await fake.client(max_retries=0).generate_structured(PROMPT, ExplanationDraft)


@pytest.mark.parametrize(
    "configured, installed, expected",
    [("test-model", ["test-model:latest"], True), ("test-model:7b", ["test-model:latest"], False),
     ("other", ["test-model:latest"], False)],
)
async def test_model_availability_understands_latest_tag(configured, installed, expected):
    assert await FakeOllama(models=installed).client(model=configured).is_model_available() is expected
