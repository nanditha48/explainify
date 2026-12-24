"""
The MCP server, tested through a real MCP client.

* In-memory: `mcp.Client(server)` speaks the full protocol (initialize, tools/list, tools/call)
  to the server object in this process. The services behind it are the real ones (the real test
  database, retrieval, LangGraph workflow, verifier logic, quiz and explanation services), except
  the three models: the LLM is a scripted FakeOllama, and the embedder, reranker and NLI model are
  the deterministic fakes the rest of the suite uses.
* Subprocess: `python -m app.mcp_server` started as a client would start it, over stdio, and over
  streamable HTTP on a free local port. No Ollama is needed: those tests check startup, discovery,
  validation and how a model that is down is reported.

The same tools against the real Ollama model run in test_live_ollama.py (pytest -m live).
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from mcp import Client, StdioServerParameters

from app.core.config import get_settings
from app.db.database import Database
from app.mcp_server import tools
from app.mcp_server.server import _is_loopback, build_server
from app.services.container import AppServices
from app.services.retrieval.bm25_retriever import BM25IndexCache
from tests.conftest import (
    VALID_EXPLANATION,
    VALID_QUIZ,
    FakeEmbedder,
    FakeNli,
    FakeOllama,
    FakeReranker,
    chat_reply,
)
from tests.test_documents_api import upload

pytestmark = pytest.mark.anyio

BACKEND = Path(__file__).resolve().parent.parent
SUPPORTED = {"answer": "Resistant survivors multiply [1].", "cited_sources": [1], "supported": True}
TOOL_NAMES = {"explain_topic", "generate_quiz", "ask_document"}


# --- Fixtures ---------------------------------------------------------------------------------


@pytest.fixture
def fake() -> FakeOllama:
    return FakeOllama(chat_reply(VALID_EXPLANATION))


def services_factory(fake: FakeOllama, *, transport: httpx.AsyncBaseTransport | None = None):
    """The real AppServices, except the models. Reads settings at start-up, as the server does."""

    @asynccontextmanager
    async def factory():
        settings = get_settings()
        http = httpx.AsyncClient(
            transport=transport or httpx.MockTransport(fake.handler), base_url="http://ollama.test"
        )
        services = AppServices(
            settings=settings, http=http,
            db=Database(settings.database_url, settings.embedding_dimension),
            embedder=FakeEmbedder(), bm25_cache=BM25IndexCache(8), reranker=FakeReranker(), nli=FakeNli(),
        )
        try:
            yield services
        finally:
            await services.db.close()
            await http.aclose()

    return factory


@pytest.fixture
def settings_env(monkeypatch, tmp_path):
    """Explanation/quiz tests need no database: point it at a closed port, as make_client does."""
    monkeypatch.setenv("EXPLAINIFY_DATABASE_URL", "postgresql://nobody:x@127.0.0.1:9/none")
    monkeypatch.setenv("EXPLAINIFY_MODEL", "test-model")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def connect(fake: FakeOllama, **kwargs):
    async with Client(build_server(services_factory(fake, **kwargs))) as client:
        yield client


def structured(result) -> dict:
    assert result.structured_content is not None, result.content
    return result.structured_content


def error_of(result) -> dict:
    assert result.is_error, result.structured_content
    return structured(result)["error"]


# --- Discovery --------------------------------------------------------------------------------


async def test_lists_exactly_the_three_tools_with_their_schemas(fake, settings_env):
    async with connect(fake) as client:
        listed = {t.name: t for t in (await client.list_tools()).tools}
    assert set(listed) == TOOL_NAMES

    explain = listed["explain_topic"].input_schema
    assert explain["required"] == ["topic"]
    style = explain["properties"]["style"]  # Stage 4: optional (null = simple, or the conversation's)
    styles = next(s for s in style["anyOf"] if "enum" in s)["enum"]
    assert styles == ["simple", "eli5", "bollywood", "gossip", "technical"]
    assert style["default"] is None
    for tool in ("explain_topic", "ask_document"):
        props = listed[tool].input_schema["properties"]
        assert props["new_conversation"]["default"] is False and props["conversation_id"]["default"] is None
    assert explain["properties"]["topic"]["maxLength"] == 200

    quiz = listed["generate_quiz"].input_schema["properties"]
    count = next(s for s in quiz["number_of_questions"]["anyOf"] if s.get("type") == "integer")
    assert (count["minimum"], count["maximum"]) == (3, 7)
    assert next(s for s in quiz["difficulty"]["anyOf"] if "enum" in s)["enum"] == ["easy", "medium", "hard"]

    ask = listed["ask_document"].input_schema["properties"]
    assert next(s for s in ask["document_id"]["anyOf"] if s.get("type") == "integer")["minimum"] == 1
    assert ask["diagnostics"]["default"] is False

    for tool in listed.values():
        assert "ctx" not in tool.input_schema["properties"]  # the SDK's Context is not an argument
        assert tool.output_schema and tool.description and tool.title
        assert tool.annotations.open_world_hint is False and tool.annotations.destructive_hint is False
    # Stage 4: explain_topic and ask_document store conversation turns when asked to.
    assert listed["generate_quiz"].annotations.read_only_hint is True
    assert listed["explain_topic"].annotations.read_only_hint is False
    assert listed["ask_document"].annotations.read_only_hint is False
    assert set(listed["ask_document"].output_schema["properties"]) == {
        "documentId", "documentTitle", "orchestrator", "answer",
    }


async def test_server_identifies_itself_without_settings(fake, settings_env):
    async with connect(fake) as client:
        info = client.server_info
        listed = await client.list_tools()
    assert (info.name, info.version) == ("explainify", "0.5.0")
    text = json.dumps([t.model_dump(mode="json") for t in listed.tools]) + info.model_dump_json()
    for secret in ("postgresql://", "127.0.0.1", "ollama.test", "EXPLAINIFY_", "llama3.1", "test-model"):
        assert secret not in text


# --- explain_topic ----------------------------------------------------------------------------


async def test_explain_topic_returns_the_explanation(fake, settings_env):
    async with connect(fake) as client:
        result = await client.call_tool("explain_topic", {"topic": "  Machine   learning ", "style": "eli5"})
    body = structured(result)
    assert not result.is_error
    assert body["topic"] == "Machine learning" and body["style"] == "eli5" and body["model"] == "test-model"
    assert body["keyTakeaways"] == VALID_EXPLANATION["key_takeaways"]
    assert json.loads(result.content[0].text) == body  # the same data for clients that read text
    assert len(fake.chat_requests) == 1


async def test_explain_topic_style_defaults_to_simple(fake, settings_env):
    async with connect(fake) as client:
        body = structured(await client.call_tool("explain_topic", {"topic": "Gravity"}))
    assert body["style"] == "simple"


@pytest.mark.parametrize("arguments", [
    {"topic": "Gravity", "style": "shakespeare"},  # not one of the five styles
    {"topic": "x"},  # too short
    {"topic": "g" * 201},  # too long
    {"style": "simple"},  # topic missing
    {"topic": 42},
])
async def test_explain_topic_rejects_invalid_arguments_before_any_llm_call(fake, settings_env, arguments):
    async with connect(fake) as client:
        result = await client.call_tool("explain_topic", arguments)
    assert result.is_error
    assert fake.chat_requests == []


async def test_explain_topic_validation_message_is_the_apps(fake, settings_env):
    async with connect(fake) as client:
        result = await client.call_tool("explain_topic", {"topic": "    "})  # passes the length check, then trims to ""
    assert error_of(result) == {"code": "invalid_request", "message": "Enter a topic you'd like explained."}
    assert fake.chat_requests == []


@pytest.mark.parametrize("failure, code", [
    (httpx.ConnectError, "llm_unavailable"),
    (httpx.ReadTimeout, "llm_timeout"),
    (chat_reply("not json at all"), "llm_bad_response"),
])
async def test_model_failures_become_error_results(settings_env, failure, code):
    fake = FakeOllama(failure)
    async with connect(fake) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity"})
    error = error_of(result)
    assert error["code"] == code
    assert "Traceback" not in error["message"] and "ollama.test" not in error["message"]
    assert result.content[0].text.startswith(f"{code}: ")


async def test_unexpected_errors_are_generic_and_logged(fake, settings_env, monkeypatch, caplog):
    async def broken(*_args, **_kwargs):
        raise RuntimeError("internal detail /secret/path")

    monkeypatch.setattr(tools, "explain_topic", broken)
    async with connect(fake) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity"})
    error = error_of(result)
    assert error["code"] == "internal_error" and "secret" not in error["message"]
    assert "internal detail" in caplog.text  # the traceback is in the server log, not the result


async def test_tool_time_limit(settings_env, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_MCP_TOOL_TIMEOUT_SECONDS", "0.2")
    get_settings.cache_clear()

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=chat_reply(VALID_EXPLANATION)[1])

    started = time.perf_counter()
    async with connect(FakeOllama(chat_reply(VALID_EXPLANATION)), transport=httpx.MockTransport(slow)) as client:
        result = await client.call_tool("explain_topic", {"topic": "Gravity"})
        assert error_of(result)["code"] == "tool_timeout"
        # The server is still usable after a timed-out call.
        assert {t.name for t in (await client.list_tools()).tools} == TOOL_NAMES
    assert time.perf_counter() - started < 3


async def test_logs_name_the_tool_but_not_the_arguments(fake, settings_env, caplog):
    caplog.set_level("INFO")
    async with connect(fake) as client:
        await client.call_tool("explain_topic", {"topic": "Zanzibar spice trade"})
    assert "MCP tool=explain_topic outcome=ok" in caplog.text
    assert "Zanzibar" not in caplog.text


# --- generate_quiz ----------------------------------------------------------------------------


async def test_quiz_without_text_explains_first_as_the_web_app_does(settings_env):
    fake = FakeOllama(chat_reply(VALID_EXPLANATION), chat_reply(VALID_QUIZ))
    async with connect(fake) as client:
        body = structured(await client.call_tool("generate_quiz", {"topic": "Machine learning"}))
    assert len(fake.chat_requests) == 2
    assert body["explanationSource"] == "generated" and body["explanation"]["title"] == VALID_EXPLANATION["title"]
    assert body["difficulty"] is None and len(body["quiz"]["questions"]) == 5
    quiz_prompt = fake.chat_requests[1]["messages"][1]["content"]
    assert VALID_EXPLANATION["summary"] in quiz_prompt and "Key takeaways: Learns from data" in quiz_prompt
    for question in body["quiz"]["questions"]:  # the correct option survived the shuffle
        assert question["options"][question["correctIndex"]].startswith("right")


async def test_quiz_on_given_text_is_one_call_with_the_unchanged_prompt(settings_env):
    from app.prompts.quiz_prompts import build_quiz_prompt

    fake = FakeOllama(chat_reply(VALID_QUIZ))
    text = "Machine learning lets computers learn patterns from examples instead of rules."
    async with connect(fake) as client:
        body = structured(await client.call_tool("generate_quiz", {"topic": "ML", "explanation": text}))
    assert body["explanationSource"] == "provided" and body["explanation"] is None
    assert len(fake.chat_requests) == 1
    assert fake.chat_requests[0]["messages"][1]["content"] == build_quiz_prompt("ML", text).user
    assert "Difficulty" not in fake.chat_requests[0]["messages"][1]["content"]


async def test_quiz_question_count_is_enforced_not_just_requested(settings_env):
    three = {"questions": VALID_QUIZ["questions"][:3]}
    fake = FakeOllama(chat_reply(three))
    text = "Machine learning lets computers learn patterns from examples instead of rules."
    async with connect(fake) as client:
        body = structured(await client.call_tool(
            "generate_quiz", {"topic": "ML", "explanation": text, "number_of_questions": 3},
        ))
    assert len(body["quiz"]["questions"]) == 3
    request = fake.chat_requests[0]
    assert "Write 3 multiple-choice questions" in request["messages"][1]["content"]
    schema = request["format"]["properties"]["questions"]
    assert (schema["minItems"], schema["maxItems"]) == (3, 3)  # Ollama is constrained to exactly 3

    # A model that ignores the count is rejected (and retried once), not silently accepted.
    fake = FakeOllama(chat_reply(VALID_QUIZ))  # five questions
    async with connect(fake) as client:
        result = await client.call_tool(
            "generate_quiz", {"topic": "ML", "explanation": text, "number_of_questions": 3},
        )
    assert error_of(result)["code"] == "llm_bad_response" and len(fake.chat_requests) == 2


async def test_quiz_difficulty_is_passed_to_the_model(settings_env):
    fake = FakeOllama(chat_reply(VALID_QUIZ))
    text = "Machine learning lets computers learn patterns from examples instead of rules."
    async with connect(fake) as client:
        body = structured(await client.call_tool(
            "generate_quiz", {"topic": "ML", "explanation": text, "difficulty": "hard"},
        ))
    assert body["difficulty"] == "hard"
    prompt = fake.chat_requests[0]["messages"][1]["content"]
    assert prompt.endswith("Difficulty: hard. Ask questions that need ideas applied or connected across "
                           "the explanation, with wrong options that are close to the right one.")
    assert "Write 5 multiple-choice questions" in prompt


@pytest.mark.parametrize("arguments", [
    {"topic": "ML", "number_of_questions": 2},
    {"topic": "ML", "number_of_questions": 8},
    {"topic": "ML", "number_of_questions": "five"},
    {"topic": "ML", "difficulty": "extreme"},
    {"topic": "ML", "explanation": "too short"},
    {"topic": "ML", "explanation": "x" * 12_001},
])
async def test_quiz_rejects_invalid_options_before_any_llm_call(fake, settings_env, arguments):
    async with connect(fake) as client:
        result = await client.call_tool("generate_quiz", arguments)
    assert result.is_error and fake.chat_requests == []


async def test_quiz_options_are_checked_before_explaining(fake, settings_env):
    """The tool's own check (not only the schema's): no explanation is generated for a bad count."""
    services = services_factory(fake)
    async with services() as built:
        with pytest.raises(Exception) as caught:
            await tools.generate_quiz(built, "ML", number_of_questions=9)
    assert type(caught.value).__name__ == "ValidationError" and fake.chat_requests == []


# --- ask_document -----------------------------------------------------------------------------


@pytest.fixture
def documents(documents_client, tmp_path):
    """Upload through the REST API (the real ingestion pipeline), then talk MCP to the same database."""
    from evaluation.corpus import build_pdf

    data = build_pdf(tmp_path / "guide.pdf").read_bytes()

    def add(name: str = "guide.pdf") -> int:
        r = upload(documents_client, data, name=name)
        assert r.status_code == 202, r.text
        return r.json()["id"]

    return add


async def test_ask_document_answers_with_citations_and_verification(documents):
    doc_id = documents()
    fake = FakeOllama(chat_reply(SUPPORTED))
    async with connect(fake) as client:
        result = await client.call_tool("ask_document", {"question": "Why do bacteria survive antibiotics?"})
    body = structured(result)
    assert not result.is_error
    assert body["documentId"] == doc_id and body["documentTitle"] == "A Learner's Guide to Everyday Science"
    assert body["orchestrator"] == "graph"
    answer = body["answer"]
    assert answer["verification"]["status"] == "supported" and answer["verification"]["retries"] == 0
    cited = [s for s in answer["sources"] if s["cited"]]
    assert cited and all(s["pageNumber"] >= 1 and s["excerpt"] for s in cited)
    assert answer["trace"] is None  # diagnostics are opt-in, as in the REST API


async def test_ask_document_gives_the_same_answer_as_the_rest_api(documents, documents_client, monkeypatch):
    monkeypatch.setenv("EXPLAINIFY_MODEL", "test-model")  # the REST fixture's fake client says test-model
    get_settings.cache_clear()
    doc_id = documents()
    question = "Why do bacteria survive antibiotics?"
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(SUPPORTED))
    rest = documents_client.post(f"/api/documents/{doc_id}/ask", json={"question": question}).json()
    async with connect(FakeOllama(chat_reply(SUPPORTED))) as client:
        mcp = structured(await client.call_tool("ask_document", {"question": question, "document_id": doc_id}))
    for body in (mcp["answer"], rest):
        body["retrieval"].pop("timingsMs")  # measured, so never equal
    assert mcp["answer"] == rest


@pytest.mark.parametrize("orchestrator", ["graph", "sequential"])
async def test_ask_document_runs_the_configured_orchestrator(documents, monkeypatch, orchestrator):
    documents()
    monkeypatch.setenv("EXPLAINIFY_ANSWER_ORCHESTRATOR", orchestrator)
    get_settings.cache_clear()
    async with connect(FakeOllama(chat_reply(SUPPORTED))) as client:
        body = structured(await client.call_tool(
            "ask_document", {"question": "Why do bacteria survive antibiotics?", "diagnostics": True},
        ))
    trace = body["answer"]["trace"]
    assert body["orchestrator"] == orchestrator and trace["orchestrator"] == orchestrator
    assert bool(trace["steps"]) == (orchestrator == "graph")


async def test_ask_document_abstains_on_what_the_document_never_mentions(documents):
    documents()
    fake = FakeOllama(chat_reply(SUPPORTED))
    async with connect(fake) as client:
        result = await client.call_tool("ask_document", {"question": "How do I reset my iPhone passcode?"})
    answer = structured(result)["answer"]
    assert not result.is_error  # an abstention is an answer, not a failure
    assert answer["verification"]["status"] == "abstained"
    assert answer["verification"]["reason"] in {"not_in_document", "no_relevant_passages"}
    assert fake.chat_requests == []


async def test_ask_document_abstains_when_verification_fails(documents):
    documents()
    made_up = {"answer": "Bacteria survive antibiotics by turning invisible [1].", "cited_sources": [1],
               "supported": True}
    fake = FakeOllama(chat_reply(made_up))
    async with connect(fake) as client:
        answer = structured(await client.call_tool(
            "ask_document", {"question": "Why do bacteria survive antibiotics?", "diagnostics": True},
        ))["answer"]
    assert answer["verification"]["status"] == "abstained"
    assert answer["verification"]["reason"] == "failed_verification"
    assert answer["verification"]["retries"] == 1 and len(fake.chat_requests) == 2


async def test_ask_document_needs_an_id_when_several_documents_are_ready(documents):
    first, second = documents("a.pdf"), documents("b.pdf")
    fake = FakeOllama(chat_reply(SUPPORTED))
    async with connect(fake) as client:
        result = await client.call_tool("ask_document", {"question": "Why do bacteria survive antibiotics?"})
        chosen = await client.call_tool(
            "ask_document", {"question": "Why do bacteria survive antibiotics?", "document_id": second},
        )
    error = error_of(result)
    assert error["code"] == "document_id_required"
    assert f"{first}: A Learner's Guide" in error["message"] and f"{second}: " in error["message"]
    assert structured(chosen)["documentId"] == second


async def test_ask_document_errors(documents_client):
    """No documents, and an unknown id: the REST API's codes and messages."""
    fake = FakeOllama(chat_reply(SUPPORTED))
    async with connect(fake) as client:
        none = await client.call_tool("ask_document", {"question": "What is this about?"})
        missing = await client.call_tool("ask_document", {"question": "What is this about?", "document_id": 999})
        short = await client.call_tool("ask_document", {"question": "  a  "})
    assert error_of(none)["code"] == "no_documents"
    assert error_of(missing)["code"] == "document_not_found"
    assert error_of(short) == {"code": "invalid_request", "message": "Type a question about the document."}
    assert fake.chat_requests == []


async def test_ask_document_when_the_database_is_down(fake, settings_env):
    async with connect(fake) as client:
        result = await client.call_tool("ask_document", {"question": "What is this about?", "document_id": 1})
    assert error_of(result)["code"] == "database_unavailable"


async def test_ask_document_logs_a_fingerprint_not_the_question(documents, caplog):
    documents()
    caplog.set_level("INFO")
    async with connect(FakeOllama(chat_reply(SUPPORTED))) as client:
        await client.call_tool("ask_document", {"question": "Why do bacteria survive antibiotics?"})
    assert "MCP tool=ask_document outcome=ok" in caplog.text and "question=" in caplog.text
    assert "bacteria" not in caplog.text


async def test_concurrent_tool_calls(documents):
    documents()
    fake = FakeOllama(chat_reply(SUPPORTED))
    async with connect(fake) as client:
        results = await asyncio.gather(*(
            client.call_tool("ask_document", {"question": "Why do bacteria survive antibiotics?"}) for _ in range(4)
        ))
    assert [structured(r)["answer"]["verification"]["status"] for r in results] == ["supported"] * 4


# --- The real process: stdio and streamable HTTP ----------------------------------------------


def server_env(**extra: str) -> dict[str, str]:
    """Nothing listens on these ports: the server must start anyway and report the model as down."""
    return {
        **os.environ,
        "PYTHONPATH": str(BACKEND),
        "EXPLAINIFY_OLLAMA_URL": "http://127.0.0.1:9",
        "EXPLAINIFY_DATABASE_URL": "postgresql://nobody:x@127.0.0.1:9/none",
        "EXPLAINIFY_EMBEDDING_WARMUP": "false",
        "EXPLAINIFY_RERANKER_WARMUP": "false",
        "EXPLAINIFY_VERIFIER_WARMUP": "false",
        "HF_HUB_OFFLINE": "1",
        **extra,
    }


async def test_stdio_server_process(tmp_path):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], env=server_env(), cwd=str(BACKEND),
    )
    async with Client(params, read_timeout_seconds=60) as client:
        assert {t.name for t in (await client.list_tools()).tools} == TOOL_NAMES
        down = await client.call_tool("explain_topic", {"topic": "Gravity"})
        invalid = await client.call_tool("generate_quiz", {"topic": "Gravity", "number_of_questions": 99})
    assert error_of(down)["code"] == "llm_unavailable"
    assert invalid.is_error


def test_stdio_server_with_a_plain_json_rpc_client():
    """No MCP SDK on the client side: newline-delimited JSON-RPC written by hand, as any other
    client implementation would. Every line the server writes to stdout must be a JSON-RPC message."""
    process = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_server"], cwd=BACKEND, env=server_env(),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )

    def send(message: dict) -> None:
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

    def receive() -> dict:
        return json.loads(process.stdout.readline())  # fails on any non-JSON line (a stray print)

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "plain", "version": "0"}}})
        assert receive()["result"]["serverInfo"]["name"] == "explainify"
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert {t["name"] for t in receive()["result"]["tools"]} == TOOL_NAMES
        send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
              "params": {"name": "explain_topic", "arguments": {"topic": "Gravity"}}})
        result = receive()["result"]
        assert result["isError"] is True and result["structuredContent"]["error"]["code"] == "llm_unavailable"
    finally:
        process.stdin.close()
        process.wait(timeout=20)
    assert process.stdout.read() == ""  # nothing else was written to stdout


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_streamable_http_server_process():
    port = _free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_server", "--transport", "streamable-http", "--port", str(port)],
        cwd=BACKEND, env=server_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        for _ in range(100):  # wait for it to listen
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                await asyncio.sleep(0.2)
        async with Client(url, read_timeout_seconds=60) as client:
            assert {t.name for t in (await client.list_tools()).tools} == TOOL_NAMES
            result = await client.call_tool("explain_topic", {"topic": "Gravity"})
        assert error_of(result)["code"] == "llm_unavailable"
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_http_transport_refuses_to_listen_beyond_this_machine():
    done = subprocess.run(
        [sys.executable, "-m", "app.mcp_server", "--transport", "streamable-http", "--host", "0.0.0.0"],
        cwd=BACKEND, env=server_env(), capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 2 and "only listens on this machine" in done.stderr


@pytest.mark.parametrize("host, loopback", [
    ("127.0.0.1", True), ("::1", True), ("localhost", True), ("127.0.0.2", False),
    ("0.0.0.0", False), ("192.168.1.5", False), ("example.com", False),
])
def test_loopback_check(host, loopback):
    assert _is_loopback(host) is loopback
