"""Execution traces of in-process MCP tool calls (Part 2, Milestone 2).

Only a server built with a `trace_store` (the in-process instance the app will use) records traces;
the stdio and HTTP servers a client starts never do. Each traced call gets its own trace, whose id
comes back in the result's `_meta`, bound to the owner set with `tracing.owned_by`.
"""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest
from mcp import Client

from app.core import tracing
from app.services.memory.service import hash_token
from app.mcp_server import tools
from app.mcp_server.server import TRACE_META_KEY, build_server
from tests.conftest import VALID_EXPLANATION, FakeOllama, chat_reply
from tests.test_mcp_server import SUPPORTED, documents, error_of, services_factory, settings_env, structured  # noqa: F401

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def traced(fake: FakeOllama, store: tracing.TraceStore):
    async with Client(build_server(services_factory(fake), trace_store=store)) as client:
        yield client


def trace_of(result, store: tracing.TraceStore, owner: str | None = None) -> dict:
    trace_id = (result.meta or {}).get(TRACE_META_KEY)
    assert trace_id and tracing.TRACE_ID_PATTERN.fullmatch(trace_id), result.meta
    trace = store.get(trace_id, owner)
    assert trace is not None
    return trace.to_public()


def names(trace: dict) -> list[str]:
    return [s["name"] for s in trace["spans"]]


def one(trace: dict, name: str) -> dict:
    found = [s for s in trace["spans"] if s["name"] == name]
    assert len(found) == 1, (name, len(found))
    return found[0]


async def test_a_successful_tool_call_is_traced_from_the_tool_call_down(settings_env):
    store = tracing.TraceStore()
    async with traced(FakeOllama(chat_reply(VALID_EXPLANATION)), store) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity", "style": "eli5"})
    assert not result.is_error
    trace = trace_of(result, store)
    assert trace["operation"] == "mcp_tool" and trace["outcome"] == {"status": "ok", "http_status": None,
                                                                    "error_code": None}
    root = trace["spans"][0]
    assert root["name"] == "mcp.tool_call" and root["status"] == "ok"
    assert root["meta"] == {"tool": "explain_topic", "arguments": ["style", "topic"], "transport": "in_process",
                            "timeout_seconds": root["meta"]["timeout_seconds"], "is_error": False}
    assert ["prompt.construction", "llm.generate_structured", "llm.attempt", "llm.inference"] == [
        n for n in names(trace) if n in ("prompt.construction", "llm.generate_structured", "llm.attempt",
                                         "llm.inference")]
    assert "request" not in names(trace) and "request.validation" not in names(trace)  # no HTTP request ran
    assert "Gravity" not in json.dumps(trace) and VALID_EXPLANATION["summary"] not in json.dumps(trace)
    assert len(store) == 1


async def test_ask_document_over_mcp_traces_the_same_workflow(documents):
    documents()
    store = tracing.TraceStore()
    async with traced(FakeOllama(chat_reply(SUPPORTED)), store) as client:
        result = await client.call_tool("ask_document", {"question": "Why do bacteria survive antibiotics?"})
    assert not result.is_error
    trace = trace_of(result, store)
    for stage in ("answer.workflow", "graph.run", "graph.retrieve", "retrieval.dense", "retrieval.bm25",
                  "retrieval.fusion", "retrieval.rerank", "context.selection", "answer.generate", "answer.verify"):
        assert stage in names(trace), stage
    assert one(trace, "graph.run")["meta"]["path"][-1] == "respond"
    assert "bacteria" not in json.dumps(trace).lower()


@pytest.mark.parametrize("failure, code", [
    (httpx.ConnectError, "llm_unavailable"),
    (httpx.ReadTimeout, "llm_timeout"),
])
async def test_a_failed_tool_call_is_traced_with_its_code(settings_env, failure, code):
    store = tracing.TraceStore()
    async with traced(FakeOllama(failure), store) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity"})
    assert error_of(result)["code"] == code
    trace = trace_of(result, store)
    root = trace["spans"][0]
    assert root["status"] == "error" and root["error"] == {"code": code} and root["meta"]["is_error"] is True
    assert trace["outcome"] == {"status": "error", "http_status": None, "error_code": code}
    assert one(trace, "llm.inference")["error"]["code"] == code
    assert "response.parsing" not in names(trace)  # nothing came back to parse


async def test_an_unexpected_error_is_internal_error_with_no_message(fake_secret_settings):
    store = tracing.TraceStore()
    async with traced(FakeOllama(chat_reply(VALID_EXPLANATION)), store) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity"})
    assert error_of(result)["code"] == "internal_error"
    text = json.dumps(trace_of(result, store))
    assert "internal detail" not in text and "secret" not in text
    assert trace_of(result, store)["spans"][0]["error"] == {"code": "internal_error"}


@pytest.fixture
def fake_secret_settings(settings_env, monkeypatch):
    async def broken(*_args, **_kwargs):
        raise RuntimeError("internal detail /secret/path")

    monkeypatch.setattr(tools, "explain_topic", broken)


async def test_invalid_arguments_are_traced_as_a_failure_before_any_model_call(settings_env):
    store = tracing.TraceStore()
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    async with traced(fake, store) as client:
        result = await client.call_tool("explain_topic", {"topic": "   "})
    assert result.is_error and fake.chat_requests == []
    trace = trace_of(result, store)  # the tool validates its own arguments, so the call is traced
    assert [(s["name"], s["status"], s["error"]) for s in trace["spans"]] == [
        ("mcp.tool_call", "error", {"code": "invalid_request"})]  # and nothing else ran


async def test_a_time_limit_cancels_the_call_and_the_trace_says_so(settings_env, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_MCP_TOOL_TIMEOUT_SECONDS", "0.2")
    from app.core.config import get_settings
    get_settings.cache_clear()

    async def slow(request):
        await asyncio.sleep(2)
        return httpx.Response(200, json={})

    store = tracing.TraceStore()
    async with Client(build_server(services_factory(None, transport=httpx.MockTransport(slow)),  # type: ignore[arg-type]
                                   trace_store=store)) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity"})
    code = error_of(result)["code"]
    trace = trace_of(result, store)
    assert trace["spans"][0]["error"] == {"code": code}
    inference = one(trace, "llm.inference")
    assert inference["status"] == "error" and inference["error"]["code"] == "cancelled"
    assert "response.parsing" not in names(trace)


async def test_without_a_trace_store_nothing_is_recorded(settings_env):
    async with Client(build_server(services_factory(FakeOllama(chat_reply(VALID_EXPLANATION))))) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity"})
    assert not result.is_error and TRACE_META_KEY not in (result.meta or {})


async def test_a_tool_call_trace_is_bound_to_its_owner(settings_env):
    store = tracing.TraceStore()
    owner = hash_token("a-learner-session-token")
    with tracing.owned_by(owner):
        async with traced(FakeOllama(chat_reply(VALID_EXPLANATION)), store) as client:
            result = await client.call_tool("explain_topic", {"topic": "Gravity"})
    trace_id = result.meta[TRACE_META_KEY]
    assert store.get(trace_id, owner) is not None
    assert store.get(trace_id, None) is None and store.get(trace_id, hash_token("someone-else")) is None
    assert "a-learner-session-token" not in json.dumps(store.get(trace_id, owner).to_public())


async def test_each_call_gets_its_own_trace(settings_env):
    store = tracing.TraceStore()
    async with traced(FakeOllama(chat_reply(VALID_EXPLANATION), chat_reply(VALID_EXPLANATION)), store) as client:
        first = await client.call_tool("explain_topic", {"topic": "Gravity"})
        second = await client.call_tool("explain_topic", {"topic": "Light"})
    assert first.meta[TRACE_META_KEY] != second.meta[TRACE_META_KEY] and len(store) == 2
    for result in (first, second):
        assert names(trace_of(result, store)).count("llm.inference") == 1
