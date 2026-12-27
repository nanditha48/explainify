"""
Explainify as an MCP server: the same explanations, quizzes and document answers the web app
gets, offered as tools to any MCP client (an IDE assistant, Claude Desktop, the MCP Inspector).

    python -m app.mcp_server                        stdio (the client starts this process)
    python -m app.mcp_server --transport streamable-http   http://127.0.0.1:8765/mcp

It is a separate process from the FastAPI app, with its own copy of the shared services
(container.py): no HTTP request lifecycle, no dependency injection, and nothing here that the REST
API depends on. The tools call the same services (tools.py), so the two interfaces cannot drift.

Every tool returns structured content that matches its declared output schema, or an error result
(isError) whose structured content is {"error": {"code": ..., "message": ...}}, the same shape
and codes the REST API uses. Messages are the user-facing ones: no tracebacks, settings or paths.
Logs go to stderr (stdout carries the protocol over stdio) and hold tool names, outcomes and
timings, never the arguments: question text, topics and documents stay out of the log.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from typing import Annotated, Literal, TypeVar

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from app.core import tracing
from app.core.config import get_settings
from app.core.errors import AppError, validation_message
from app.core.observability import RequestScope, configure_logging, emit
from app.mcp_server import tools
from app.schemas.documents import QUESTION_MAX_LENGTH, QUESTION_MIN_LENGTH
from app.schemas.explanation import TOPIC_MAX_LENGTH, TOPIC_MIN_LENGTH, Explanation
from app.schemas.quiz import EXPLANATION_MAX_LENGTH, QUIZ_MAX_QUESTIONS, QUIZ_MIN_QUESTIONS
from app.services.answering.common import question_fingerprint
from app.services.container import AppServices, app_services

logger = logging.getLogger("app.mcp")

SERVER_VERSION = "0.5.0"
ServicesFactory = Callable[[], AbstractAsyncContextManager[AppServices]]
Result = TypeVar("Result", bound=BaseModel)

INSTRUCTIONS = """\
Explainify runs entirely on this machine with a local model (Ollama), so each call takes seconds \
to a few minutes. explain_topic explains a topic in a chosen style. generate_quiz writes a \
multiple-choice quiz (it explains the topic first unless you pass the text to test). ask_document \
answers a question from an uploaded PDF, with numbered sources and page numbers; it checks the \
answer against those sources and says it doesn't know rather than guess. Uploading documents is \
done in the Explainify web app."""

# Annotations are hints to the client, not guarantees. None reaches beyond this machine (Ollama and
# the database are local). generate_quiz changes nothing. Since Stage 4, explain_topic and
# ask_document store a turn when called with a conversation, so they are no longer read-only;
# they never delete or overwrite anything.
_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
_CONVERSATIONAL = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                                  open_world_hint=False)

Topic = Annotated[str, Field(
    min_length=TOPIC_MIN_LENGTH, max_length=TOPIC_MAX_LENGTH,
    description=f"What to explain, {TOPIC_MIN_LENGTH}-{TOPIC_MAX_LENGTH} characters, e.g. 'photosynthesis'.",
)]
ConversationId = Annotated[str | None, Field(
    description="Continue this conversation (the conversation.id an earlier call returned): "
                "follow-ups such as 'make it simpler', 'another example', 'compare the two' or "
                "'what about its limits?' then refer to it. It expires after a day without use.",
)]
NewConversation = Annotated[bool, Field(
    description="Start a conversation; the result's conversation.id continues it. Anyone holding "
                "the id can continue it: there are no accounts.",
)]


def build_server(services: ServicesFactory | None = None, *,
                 trace_store: tracing.TraceStore | None = None) -> MCPServer:
    """`services` builds what the tools use; by default the real ones, from the environment.
    Tests pass their own (fake LLM, test database).

    `trace_store` (Part 2): an IN-PROCESS server (the web app's MCP Lab) records every tool call as
    an execution trace there, and returns its id in the result's _meta ("explainify/traceId").
    The stdio and HTTP server processes are built without one: their tool calls are not traced."""

    @asynccontextmanager
    async def lifespan(_: MCPServer) -> AsyncIterator[AppServices]:
        factory = services or (lambda: app_services(get_settings()))
        async with factory() as built:
            logger.info(
                "MCP server ready: model=%s orchestrator=%s timeout=%ss",
                built.settings.model, built.settings.answer_orchestrator, built.settings.mcp_tool_timeout_seconds,
            )
            yield built

    mcp = MCPServer(
        name="explainify",
        title="Explainify",
        description="Explanations, quizzes and document Q&A with a local LLM.",
        instructions=INSTRUCTIONS,
        version=SERVER_VERSION,
        lifespan=lifespan,
        log_level=None,  # main() configures logging (to stderr)
    )

    @mcp.tool(
        name="explain_topic",
        title="Explain a topic",
        description=(
            "Explain a topic in one of five styles, using the local model's general knowledge (not "
            "the uploaded documents). Returns a title, a short summary, 2-6 paragraphs, an analogy, "
            "an example, key takeaways and follow-up questions. Takes roughly 10-60 seconds. In a "
            "conversation (new_conversation / conversation_id), the topic can be a follow-up such "
            "as 'make it simpler' or 'compare the two'."
        ),
        annotations=_CONVERSATIONAL,
    )
    async def explain_topic(
        topic: Topic,
        ctx: Context,
        style: Annotated[Literal[tools.STYLES] | None, Field(  # type: ignore[valid-type]
            description="simple (plain language), eli5 (for a five-year-old), bollywood (as a film "
                        "story), gossip (as juicy gossip), technical (precise, for practitioners). "
                        "Omit for simple, or in a conversation for the style it was using.",
        )] = None,
        conversation_id: ConversationId = None,
        new_conversation: NewConversation = False,
    ) -> Annotated[CallToolResult, Explanation]:
        return await _run(ctx, "explain_topic", lambda s: tools.explain_topic(
            s, topic, style, conversation_id=conversation_id, new_conversation=new_conversation),
            trace_store=trace_store, arguments=_provided(topic=topic, style=style, conversation_id=conversation_id,
                                                         new_conversation=new_conversation))

    @mcp.tool(
        name="generate_quiz",
        title="Generate a quiz",
        description=(
            "Write a multiple-choice quiz (four options, one correct, with a one-line rationale). "
            "Pass `explanation` to quiz on a specific text; otherwise the topic is explained first "
            "(in the simple style, returned too) and the quiz tests that explanation, as in the web "
            "app. `number_of_questions` (3-7, default 5) is enforced exactly. `difficulty` steers "
            "the wording of the questions; it is an instruction to the model, not a measured "
            "level. Options are shuffled, so the correct answer can be in any position. Takes "
            "roughly 20-120 seconds."
        ),
        annotations=_READ_ONLY,
    )
    async def generate_quiz(
        topic: Topic,
        ctx: Context,
        difficulty: Annotated[Literal[tools.DIFFICULTIES] | None, Field(  # type: ignore[valid-type]
            description="easy (recall of main ideas), medium (understanding), hard (applying and "
                        "connecting ideas). Omit for the web app's default questions.",
        )] = None,
        number_of_questions: Annotated[int | None, Field(
            ge=QUIZ_MIN_QUESTIONS, le=QUIZ_MAX_QUESTIONS,
            description=f"How many questions, {QUIZ_MIN_QUESTIONS}-{QUIZ_MAX_QUESTIONS}. Omit for 5.",
        )] = None,
        explanation: Annotated[str | None, Field(
            min_length=20, max_length=EXPLANATION_MAX_LENGTH,
            description="Optional study text the questions must be answerable from.",
        )] = None,
    ) -> Annotated[CallToolResult, tools.QuizResult]:
        return await _run(ctx, "generate_quiz", lambda s: tools.generate_quiz(
            s, topic, difficulty=difficulty, number_of_questions=number_of_questions, explanation=explanation,
        ), trace_store=trace_store, arguments=_provided(topic=topic, difficulty=difficulty,
                                                        number_of_questions=number_of_questions,
                                                        explanation=explanation))

    @mcp.tool(
        name="ask_document",
        title="Ask an uploaded document",
        description=(
            "Answer a question from one PDF uploaded to Explainify, using only that document. The "
            "answer cites numbered sources ([1], [2]) with page numbers and excerpts. Each statement "
            "is checked against the passages it cites by a separate local model: "
            "answer.verification.status is supported, partial (unsupported statements removed), "
            "unverified (the checker was unavailable) or abstained, with a reason such as "
            "not_in_document or failed_verification; an abstained answer is not an error. Omit "
            "document_id when only one document is ready. Takes roughly 5-90 seconds. In a "
            "conversation (new_conversation / conversation_id), follow-up questions are rewritten "
            "from its earlier turns."
        ),
        annotations=_CONVERSATIONAL,
    )
    async def ask_document(
        question: Annotated[str, Field(
            min_length=QUESTION_MIN_LENGTH, max_length=QUESTION_MAX_LENGTH,
            description="One self-contained question about the document.",
        )],
        ctx: Context,
        document_id: Annotated[int | None, Field(
            ge=1, description="The document to ask. Required when more than one document is ready.",
        )] = None,
        diagnostics: Annotated[bool, Field(
            description="Include the full trace (retrieval scores, claims, workflow steps, timings).",
        )] = False,
        conversation_id: ConversationId = None,
        new_conversation: NewConversation = False,
    ) -> Annotated[CallToolResult, tools.DocumentAnswer]:
        return await _run(
            ctx, "ask_document",
            lambda s: tools.ask_document(s, question, document_id=document_id, diagnostics=diagnostics,
                                         conversation_id=conversation_id, new_conversation=new_conversation),
            fingerprint=question_fingerprint(question), trace_store=trace_store,
            arguments=_provided(question=question, document_id=document_id, diagnostics=diagnostics,
                                conversation_id=conversation_id, new_conversation=new_conversation),
        )

    return mcp


def _provided(**arguments: object) -> list[str]:
    """The NAMES of the arguments a call set (not None, not False), for a trace. Never the values."""
    return sorted(name for name, value in arguments.items() if value is not None and value is not False)


async def _run(
    ctx: Context,
    tool: str,
    call: Callable[[AppServices], Awaitable[Result]],
    fingerprint: str | None = None,
    *,
    trace_store: tracing.TraceStore | None = None,
    arguments: Sequence[str] = (),
) -> CallToolResult:
    """Run one tool call with the configured time limit, and turn its result or error into a tool
    result. The only place errors are mapped, so every tool reports them the same way."""
    services: AppServices = ctx.request_context.lifespan_context
    limit = services.settings.mcp_tool_timeout_seconds
    with RequestScope() as scope:  # its own request id and LLM counters, like an HTTP request
        trace = tracing.Trace("mcp_tool", scope.request_id, tracing.current_owner()) \
            if trace_store is not None and services.settings.tracing_enabled else None
        with (tracing.trace_scope(trace, "mcp.tool_call", code_ref=f"{__name__}:_run", tool=tool,
                                  arguments=list(arguments), transport="in_process", timeout_seconds=limit)
              if trace is not None else nullcontext()):
            result = await _run_call(services, tool, call, limit, scope, fingerprint)
        if trace is not None:
            _finish_trace(trace, result, trace_store)  # type: ignore[arg-type]
        return result


async def _run_call(services: AppServices, tool: str, call: Callable[[AppServices], Awaitable[Result]],
                    limit: float, scope: RequestScope, fingerprint: str | None) -> CallToolResult:
    """The call itself, with its errors mapped to tool results, and the `mcp_tool` log event."""
    started = time.perf_counter()
    outcome = "ok"
    try:
        async with asyncio.timeout(limit):
            result = await call(services)
        return _success(result)
    except ValidationError as exc:
        outcome = "invalid_request"
        return _failure(outcome, validation_message(exc.errors()))
    except AppError as exc:  # LLM, document, database and model errors: messages written for users
        outcome = exc.code
        return _failure(exc.code, exc.message)
    except TimeoutError:
        outcome = "tool_timeout"
        return _failure(
            outcome, f"Explainify didn't finish within {limit:g} seconds. Try again, or ask something simpler."
        )
    except Exception:
        outcome = "internal_error"
        logger.exception("MCP tool %s failed unexpectedly", tool)
        return _failure(outcome, "Something went wrong in Explainify. Please try again.")
    finally:
        emit(logger, "mcp_tool", label="MCP", tool=tool, outcome=outcome,
             ms=round((time.perf_counter() - started) * 1000), question=fingerprint,
             **scope.stats.summary())


def _finish_trace(trace: tracing.Trace, result: CallToolResult, store: tracing.TraceStore) -> None:
    """Close the tool call's trace with its outcome (the error code, never the message), store it,
    and tell the caller where to find it."""
    error = (result.structured_content or {}).get("error") if result.is_error else None
    code = error.get("code") if isinstance(error, dict) else None
    root = trace.root()
    if root is not None:
        root.end = trace.now()
        root.annotate(is_error=bool(result.is_error))
        if code:
            trace.error_code = code if tracing.code_allowed(code) else "internal_error"
            root.fail(trace.error_code)
        else:
            root.status = "ok"
    trace.finish(None)
    store.put(trace)
    result.meta = {**(result.meta or {}), TRACE_META_KEY: trace.trace_id}


TRACE_META_KEY = "explainify/traceId"


def _success(result: BaseModel) -> CallToolResult:
    data = result.model_dump(mode="json", by_alias=True)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
        structured_content=data,
    )


def _failure(code: str, message: str) -> CallToolResult:
    error = {"error": {"code": code, "message": message}}
    return CallToolResult(
        content=[TextContent(type="text", text=f"{code}: {message}")],
        structured_content=error,
        is_error=True,
    )


# --- Running it -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="python -m app.mcp_server", description="Explainify MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default=settings.mcp_transport)
    parser.add_argument("--host", default=settings.mcp_host, help="streamable-http only; loopback addresses only")
    parser.add_argument("--port", type=int, default=settings.mcp_port, help="streamable-http only")
    args = parser.parse_args(argv)

    # stdout is the protocol channel over stdio: every log line, warning and progress bar must go
    # to stderr.
    configure_logging(settings.log_format, stream=sys.stderr)

    server = build_server()
    if args.transport == "stdio":
        server.run("stdio")
        return
    if not _is_loopback(args.host):
        parser.error("the HTTP transport has no authentication, so it only listens on this machine "
                     f"({', '.join(LOCAL_HOSTS)})")
    server.run("streamable-http", host=args.host, port=args.port)


# The hosts the SDK turns DNS-rebinding protection on for (Host and Origin headers are checked).
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def _is_loopback(host: str) -> bool:
    return host in LOCAL_HOSTS
