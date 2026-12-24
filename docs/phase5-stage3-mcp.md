# Phase 5 · Stage 3: Explainify as an MCP server

*Explainify's three features (explanations, quizzes, document answers) are now also offered as
**Model Context Protocol** tools, to any MCP client: Claude Desktop, an IDE assistant, the MCP
Inspector or a script. It is a separate process from the web API. It reuses the same services, the
same LangGraph answer workflow and the same models, and nothing in the REST API changed for existing
clients.*

Sections: 1 what MCP is and why · 2 architecture · 3 the tools (with how to start, connect and
call them) · 4 transports · 5 errors,
validation, timeouts and logging · 6 security · 7 tests · 8 results · 9 limitations · 10 how to
reproduce.

---

## 1. MCP in one page

An LLM application (the **host**: Claude Desktop, an IDE) runs an MCP **client** for each **server**
it is configured with. The protocol is JSON-RPC 2.0:

```
client ── initialize ─────────────► server     (versions, capabilities, name, instructions)
client ── tools/list ─────────────► server     (name, description, inputSchema, outputSchema)
   … the host shows the tools to its model; the model decides to call one …
client ── tools/call {name, args} ► server     (the server validates, runs, returns a result)
client ◄─ {content, structuredContent, isError}
```

Three things make a tool good for a model, and each was a design decision here:

1. **The description is the model's documentation.** It says what the tool does, what it doesn't
   (explain_topic uses general knowledge, not the documents), what the outcomes mean (an abstained
   answer is not an error) and roughly how long it takes.
2. **Schemas carry the constraints.** Enums, lengths and ranges are in the JSON Schema, so a client
   model sees `number_of_questions: 3..7` before it calls. The server validates again regardless.
3. **Results are structured.** Each tool declares an `outputSchema`, and its `structuredContent`
   matches it. The same JSON is also sent as text, for clients that only read text.

**Why MCP at all**, instead of telling assistant users to call the REST API? MCP is the
assistant-facing interface: discovery, schemas and descriptions come with the protocol, and one
configuration line makes the tools available to any compliant host. The REST API remains the
web app's interface. They are two adapters over the same services.

---

## 2. Architecture

```
                ┌───────────────────────────── services (unchanged) ─────────────────────────────┐
 Angular ─HTTP─► FastAPI routes ─┐                                                               │
                (app/api)        ├─► explanation_service · rag_service.answer_question ───────────┤
 MCP client ─stdio/HTTP─► MCP server (app/mcp_server) ─┘    (LangGraph graph or sequential)     │
                └──────────────── shared wiring: services/container.py (built once per process) ┘
```

| File | Role |
|---|---|
| `app/services/container.py` (new) | `AppServices`: the HTTP client to Ollama, the DB pool, the embedding, reranking and NLI models; `app_services()` builds, warms up and closes them. It was moved out of `main.py`'s lifespan so that both processes build things the same way. `build_llm` / `build_verifier` moved here from `api/deps.py`, which re-exports them. |
| `app/main.py` | Its lifespan is now `async with app_services(...)`, which sets the same `app.state` attributes as before, so dependencies and tests are unchanged. |
| `app/core/errors.py` | `validation_message()`, moved from `main.py`. REST 422s and MCP validation errors read the same. |
| `app/mcp_server/tools.py` (new) | What each tool does, as plain async functions over `AppServices`: build the app's request model (validation), call the service, wrap the result. No MCP types. |
| `app/mcp_server/server.py` (new) | The MCP layer: `MCPServer`, tool registration (names, descriptions, schemas, annotations), the one place results and errors become tool results, the time limit, logging, transports, the loopback check. |
| `app/mcp_server/__main__.py` (new) | `python -m app.mcp_server`. |
| `app/schemas/quiz.py`, `app/prompts/quiz_prompts.py`, `app/services/explanation_service.py` | The quiz service gained optional `question_count` and `difficulty` (section 3.2). |

**Not duplicated:** validation is the app's request models (`ExplainRequest`, `QuizRequest`,
`AskRequest`). Generation is `explanation_service`. Answers come from `rag_service.answer_question`,
which runs the LangGraph graph or the sequential fallback, exactly as `/ask` does. Error codes and
messages are the `AppError` subclasses. The MCP layer adds only what the protocol needs.

**Separate from the FastAPI lifecycle:** `python -m app.mcp_server` imports no FastAPI routing,
creates no ASGI app (for stdio), and has its own `AppServices`. The REST API doesn't import
`app.mcp_server`. Either process can run without the other. Both can run at once: they share
Ollama and PostgreSQL, the same way two API workers would.

---

## 3. The tools

All three are annotated `readOnlyHint: true, destructiveHint: false, openWorldHint: false`: they
change nothing, and reach nothing beyond this machine. `idempotentHint` is false, because the LLM
samples, so a repeat may differ.

*Changed in Stage 4:* `explain_topic` and `ask_document` accept `new_conversation` and
`conversation_id`, and are now annotated `readOnlyHint: false` (they store a turn when given a
conversation; still non-destructive and closed-world). `explain_topic.style` is optional (`null` =
simple, or the conversation's style). Without the new arguments, results are as described here. See
[phase5-stage4-memory.md §7](phase5-stage4-memory.md#7-mcp).

### 3.1 `explain_topic(topic, style="simple")`

| | |
|---|---|
| Input | `topic`: 2–200 characters (trimmed). `style`: `simple` · `eli5` · `bollywood` · `gossip` · `technical` (schema enum). |
| Calls | `ExplainRequest` → `explanation_service.generate_explanation` (1 LLM call). |
| Output | The `/api/explain` response: `topic, style, title, summary, explanation[], analogy, example, keyTakeaways[], followUpQuestions[], source, model`. |

### 3.2 `generate_quiz(topic, difficulty?, number_of_questions?, explanation?)`

The existing service quizzes *on a text* (`QuizRequest` requires `explanation`, 20–12,000
characters). It had no difficulty or count: the prompt asked for 5 questions and accepted 3–7.
The tool was asked to take both, and the rule was not to claim support the services lack. So the
service was **extended for real, backward compatibly**, rather than the MCP layer pretending:

- **`number_of_questions` (3–7) is enforced, not requested.** The prompt asks for N, and the
  JSON-Schema contract Ollama is constrained by is generated with `minItems = maxItems = N`
  (`quiz_draft_with(N)`). A reply with another count fails validation. The LLM client retries once,
  then the tool returns `llm_bad_response`. It never returns 5 questions when 3 were asked for.
- **`difficulty` (`easy` / `medium` / `hard`) is an instruction, not a guarantee.** One line is added
  to the prompt (`DIFFICULTY_GUIDE`). Nothing measures whether the questions really are harder, and
  the tool description says so ("an instruction to the model, not a measured level").
- **Without either option the request is byte-for-byte what it was.** Same prompt, same contract
  (`QuizDraft`, 3–7), same response. A REST test pins the prompt text and the schema.
- The REST `/api/quiz` accepts the same two optional fields (`questionCount`, `difficulty`), since
  they live in `QuizRequest`. The Angular app doesn't send them, and the response shape is
  unchanged.

`explanation` is optional in the tool. Without it, the tool does what the web app does: it explains
the topic first (simple style), then quizzes on that text, built by `quiz_source_text()`, which
mirrors the frontend's `quizSourceText()`. That is 2 LLM calls, and the generated explanation is
returned too, so the client can show what the quiz is about. Difficulty and count are validated
**before** the explanation is generated, so a bad count costs no LLM call.

| Output field | Meaning |
|---|---|
| `quiz` | The `/api/quiz` response: `topic, questions[{question, options[4], correctIndex, rationale}], model`. Options are shuffled on the server. |
| `difficulty` | What was asked for (or null). |
| `explanationSource` | `provided` or `generated`. |
| `explanation` | The generated explanation, if one was generated. |

### 3.3 `ask_document(question, document_id?, diagnostics=false)`

| | |
|---|---|
| Input | `question`: 3–500 characters. `document_id` ≥ 1, optional. `diagnostics`: include the full trace. |
| Calls | `AskRequest` → `rag_service.answer_question`, the same call `/ask` makes: retrieval (hybrid + reranking), coverage check, generation, NLI verification, one bounded retry, partial or abstain. It runs as the LangGraph graph unless `EXPLAINIFY_ANSWER_ORCHESTRATOR=sequential`. |
| Output | `documentId`, `documentTitle`, `orchestrator`, and `answer`: the full `/ask` response (`answer`, `supported`, `pages`, `sources[]` with page, excerpt, scores and `cited`, `verification{status, reason, retries, claims…}`, `retrieval`, `trace` if diagnostics). |

- **Without `document_id`:** if exactly one document is ready, it is used. If none is ready,
  `no_documents`. If several are, `document_id_required`, whose message lists up to 10 as
  `id: title` so the client model can choose.
- **Abstentions are results, not errors.** `verification.status = abstained` with a reason
  (`not_in_document`, `no_relevant_passages`, `model_abstained`, `failed_verification`) comes back
  with `isError: false`. The description tells the model so, and that it should not guess instead.
- **Not offered:** follow-up history (each call is one question). Uploading and deleting documents
  is not offered either: the tools are read-only by design, and uploads belong to the web app.

---

### 3.4 Starting the server, connecting a client, example calls

```bash
cd backend && source .venv/bin/activate      # Ollama and the database running, as for the API
python -m app.mcp_server                      # stdio (normally the client starts this for you)
python -m app.mcp_server --transport streamable-http --port 8765   # http://127.0.0.1:8765/mcp
```

**Connecting a client (stdio).** Most hosts take a JSON entry like this one (Claude Desktop:
`claude_desktop_config.json`). Use absolute paths. Settings come from `backend/.env`, as for the
API, because the server starts in `backend/`:

```json
{"mcpServers": {"explainify": {
    "command": "/path/to/explainify/backend/.venv/bin/python",
    "args": ["-m", "app.mcp_server"],
    "cwd": "/path/to/explainify/backend"}}}
```

A host that can't set a working directory can set `PYTHONPATH` to the backend folder in `env`
instead. For streamable HTTP, give the client the URL `http://127.0.0.1:8765/mcp`.

**From Python** (the official SDK client, as the tests use it):

```python
from mcp import Client, StdioServerParameters

params = StdioServerParameters(command="/path/to/explainify/backend/.venv/bin/python",
                                args=["-m", "app.mcp_server"], cwd="/path/to/explainify/backend")
async with Client(params, read_timeout_seconds=600) as client:
    tools = await client.list_tools()
    result = await client.call_tool("ask_document", {"question": "What does error E-271 mean?"})
    result.structured_content["answer"]["verification"]["status"]     # "supported"
```

**Example invocations.** These are the arguments a model sends, then the shape of what comes back.
The responses are abbreviated (`…`), and ids and counts are illustrative; the field names are
exact. The E-271 and iPhone outcomes are the ones the live test asserts.

```jsonc
// tools/call explain_topic
{"topic": "Photosynthesis", "style": "eli5"}
// → {"topic": "Photosynthesis", "style": "eli5", "title": "…", "summary": "…",
//    "explanation": ["…", "…"], "analogy": "…", "example": "…", "keyTakeaways": ["…"],
//    "followUpQuestions": ["…"], "source": "llm", "model": "llama3.1"}

// tools/call generate_quiz
{"topic": "Photosynthesis", "number_of_questions": 3, "difficulty": "easy"}
// → {"quiz": {"topic": "Photosynthesis", "model": "llama3.1", "questions": [
//      {"question": "…", "options": ["…", "…", "…", "…"], "correctIndex": 0-3, "rationale": "…"}, …3 in all]},
//    "difficulty": "easy", "explanationSource": "generated", "explanation": {…as above…}}

// tools/call ask_document
{"question": "What does error E-271 mean?", "document_id": 2}
// → {"documentId": 2, "documentTitle": "…", "orchestrator": "graph",
//    "answer": {"question": "…", "answer": "… [1]", "supported": true, "pages": [3],
//      "sources": [{"sourceNumber": 1, "pageNumber": 3, "excerpt": "…", "cited": true, "scores": {…}, …}],
//      "verification": {"status": "supported", "retries": 0, "claimsChecked": …, "claimsSupported": …},
//      "retrieval": {"mode": "hybrid_with_reranking", …}, "trace": null}}

// an abstention: a normal result, isError false
{"question": "How do I reset my iPhone?"}
// → {…, "answer": {"supported": false, "pages": [],
//      "verification": {"status": "abstained", "reason": "not_in_document", "missingTerms": ["iPhone"], …}}}

// an error: isError true
{"topic": "Gravity", "number_of_questions": 3}   // Ollama not running
// → {"error": {"code": "llm_unavailable", "message": "Can't reach Ollama. Make sure it is running …"}}
```

To explore interactively, the MCP Inspector (Node, MIT) works with the same command line. It
downloads once:
`npx @modelcontextprotocol/inspector .venv/bin/python -m app.mcp_server`. It was not used for the
results here: the tests use the SDK's client and a hand-written JSON-RPC client.

`document_id` is an integer, because document ids are integers throughout Explainify
(`documents.id`, `/api/documents/{id}`). The tool's schema says `integer, minimum 1`.

---

## 4. Transports

| | **stdio** (default) | **streamable HTTP** (optional) |
|---|---|---|
| How | The client starts `python -m app.mcp_server` and talks over stdin/stdout | `--transport streamable-http`: `http://127.0.0.1:8765/mcp` |
| Who uses it | Claude Desktop, IDEs, the Inspector: the standard for local servers | Clients that connect to a URL; several clients sharing one server |
| Lifetime | One server per client session; it stops when the client does | Runs until stopped |
| Security | Nothing listens: only the parent process can talk to it | Listens on a socket, so only `127.0.0.1`, `localhost` or `::1` are accepted: the hosts for which the SDK turns on DNS-rebinding protection (Host and Origin checked) |

**Why stdio by default:** Explainify is a local, single-user app, and stdio is what local MCP
clients expect. It needs no port, no authentication and no lifecycle management. Over stdio,
**stdout is the protocol**, so nothing else may print there. Logging is explicitly configured to
stderr, and so are the model loaders' progress bars. The stdio subprocess tests run the real
start-up path, including the Ollama check and model set-up, and the client parses every line.

**Why HTTP is loopback-only:** the server has no authentication, and `ask_document` reads the
user's documents. `--host 0.0.0.0`, a LAN address or another loopback alias is refused at start-up (exit code 2). Exposing
it further would need auth (the SDK supports OAuth token verification), which is out of scope for
a local app.

SSE, the older HTTP transport, is not offered. It is deprecated in favour of streamable HTTP.

---

## 5. Errors, validation, timeouts, logging

**Two layers of validation.** The SDK validates arguments against the input schema before the tool
runs: types, enums, ranges and lengths. A violation is an `isError` result with the SDK's message.
The tool then builds the app's own request model, which also trims whitespace and applies the
app's custom checks. Those failures are `invalid_request` with the app's user-facing message, for
example "Enter a topic you'd like explained." for a topic of spaces.

**One error mapping** (`server._run`), the same codes as the REST API:

| Cause | `error.code` | Message source |
|---|---|---|
| App validation | `invalid_request` | `validation_message()`, shared with REST |
| Ollama down, model missing, slow or malformed reply | `llm_unavailable`, `model_not_found`, `llm_timeout`, `llm_bad_response` | `LLMError` messages (written for users) |
| Database or model unavailable | `database_unavailable`, `embedding_unavailable`, … | `AppError` messages |
| Unknown or not-ready document | `document_not_found`, `document_not_ready` | as `/ask` |
| No document or several | `no_documents`, `document_id_required` | new, MCP only |
| The whole call over `EXPLAINIFY_MCP_TOOL_TIMEOUT_SECONDS` (300) | `tool_timeout` | generic |
| Anything else (a bug) | `internal_error` | generic; the traceback goes to the server log only |

An error result is `isError: true`, with `structuredContent = {"error": {"code", "message"}}`
(the REST error body) and text `"code: message"`. Clients don't validate error results against
the output schema.

**Time limits are layered.** Each LLM request has its own limit (`EXPLAINIFY_LLM_TIMEOUT_SECONDS`,
120 s, plus one retry on malformed output). The tool limit, 300 s by default, bounds the whole
call: a quiz without text makes 2 LLM calls, and an answer can need a retry. After a time-out the
server keeps serving; a test checks this. Clients have their own read timeout as well. Set it
above the tool limit, or the client gives up first.

**Logging:** one line per call, to stderr: `MCP tool=ask_document outcome=ok ms=8123
question=3f2a9c1b04de`. It has the tool, the outcome code, the duration and, for questions, the
same 12-character fingerprint `/ask` logs. Topics, questions, explanation text and document content
are never logged. The SDK's own logging of rejected arguments names only the fields.

---

## 6. Security

- **No secrets or configuration are exposed.** Tool descriptions, schemas, server info and
  instructions mention no URLs, database credentials, model names or settings. A test checks the
  whole `tools/list` and `initialize` output for `postgresql://`, `127.0.0.1`, `EXPLAINIFY_` and the
  model name. Error messages are the user-facing ones, and tracebacks stay in the log. The model
  name does appear in results (`model`), as it does in the REST API.
- **Read-only tools.** There is no upload, delete or settings tool.
- **Untrusted input.** Arguments are validated twice (section 5). Document text and history are
  treated as data by the prompts, as before. A question can't change the system prompt.
- **Local only.** stdio, or HTTP on loopback with DNS-rebinding protection. No telemetry is sent.
  The SDK records OpenTelemetry spans, but only `opentelemetry-api` is installed, with no SDK or
  exporter, so they are no-ops. LangSmith stays off, as in Stage 2.
- **SQL** is the existing parameterised repository. The tools add no queries except `list_all()`.

---

## 7. Tests

**`tests/test_mcp_server.py`: 49 tests through real MCP clients.**

- In-memory: `mcp.Client(server)` runs the full protocol in-process. The services are the real ones:
  the test database (PostgreSQL + pgvector), real ingestion, retrieval, the LangGraph graph,
  verification logic, the quiz and explanation services and the error mapping. Only the models are
  stand-ins: a scripted Ollama and deterministic embedder, reranker and NLI fakes.
- Subprocess: the real `python -m app.mcp_server` over stdio and over streamable HTTP, with the SDK's
  client. Also over stdio with a **hand-written JSON-RPC client** (no SDK on the client side),
  which also proves every stdout line is a protocol message. These need no Ollama.

| Area | What is checked |
|---|---|
| Discovery | Exactly 3 tools; input schemas (style enum, 3–7, difficulty enum, `document_id ≥ 1`, defaults); output schemas; annotations; `ctx` not exposed; server name and version; no secrets in `tools/list` or `initialize` |
| explain_topic | Structured result equals the text content; trimming; default style; 5 invalid inputs rejected with 0 LLM calls; the app's message for an all-spaces topic |
| Model failures | Ollama down → `llm_unavailable`, read timeout → `llm_timeout`, malformed reply → `llm_bad_response`; no tracebacks or URLs in messages |
| Failures and limits | Unexpected exception → generic `internal_error`, detail only in the log; tool time limit → `tool_timeout` within the limit, server still usable afterwards |
| Logging | Tool and outcome logged; topic and question text not logged |
| generate_quiz | Explain-first flow (2 calls; the quiz prompt contains the explanation as the web app builds it); given text → 1 call with the unchanged prompt; count enforced (schema `minItems = maxItems = 3`; a 5-question reply is rejected after a retry); difficulty line; 6 invalid inputs with 0 LLM calls; options validated before explaining |
| ask_document | Citations with page and excerpt; verification supported; the answer equals the REST `/ask` answer for the same input (timings aside); graph and sequential each honoured (`trace.orchestrator`, steps); abstains with no LLM call on not_in_document; failed verification → abstained after 1 retry, 2 LLM calls; several documents → `document_id_required` with a list; explicit id works; no documents / unknown id / short question / database down; 4 concurrent calls |
| Process | stdio subprocess: discovery, `llm_unavailable`, invalid input; the same over plain JSON-RPC, with nothing else on stdout; HTTP subprocess on a free port; refuses `0.0.0.0` (exit 2); host check for 7 hosts |

**`tests/test_api.py`: 5 new REST tests for the quiz extension.** The default request's prompt text,
Ollama schema and response shape are unchanged. `questionCount` and `difficulty` work. Invalid
values → 422 with 0 LLM calls.

**`tests/test_live_ollama.py`: 1 new live test** (`pytest -m live`). `python -m app.mcp_server`
over stdio with the real llama3.1, the real embedding, reranking and NLI models, and the test
database. It covers discovery; explain; a 3-question easy quiz without text (count enforced);
"What does error E-271 mean?", which must be supported with page 3 cited and the graph trace; the
iPhone question, which must abstain with not_in_document; an invalid count; then a **restart with
`EXPLAINIFY_ANSWER_ORCHESTRATOR=sequential`**, which must run the sequential orchestrator.

---

## 8. Results

Measured on an Apple M4 (16 GB) with llama3.1 through Ollama. The raw outputs are in
`backend/evaluation/results/`:

- `phase5-stage3-mcp-overhead.json`: every call, with its arguments and outcome.
- `phase5-stage3-mcp-overhead.log`: the experiment's own output.
- `phase5-stage3-mcp-overhead-server-{stdio,live}.log`: the server processes' logs.

The questions are the development set, not the locked test set.

**An invalid first run is kept, labelled `…-INVALID-live-used-stub…`.** Part 1 set the Ollama URL
to the stub inside the experiment process, and part 2 inherited it. So its "live" calls took
milliseconds and its answers failed against the stub's canned replies. It is not used anywhere
below. The experiment now restores the environment between parts, and it refuses to run part 2
against the stub.

### 8.1 What the MCP layer costs (no model time)

A stub Ollama answers instantly, so these times are Explainify's own work plus the protocol. 50
calls per cell after a warm-up, in milliseconds:

| Tool | Direct call (no MCP) | In-memory MCP | stdio subprocess | streamable HTTP |
|---|---|---|---|---|
| explain_topic, p50 / p95 | 0.88 / 1.06 | 1.14 / 1.40 | 1.65 / 2.29 | 1.90 / 2.25 |
| generate_quiz (given text), p50 / p95 | 0.89 / 1.01 | 1.31 / 1.41 | 1.71 / 1.84 | 1.97 / 2.20 |
| **Overhead vs direct, p50** | — | **+0.26 / +0.42** | **+0.77 / +0.82** | **+1.02 / +1.08** |

The server's own tool time, from its log, was about 1 ms in every case. So the protocol,
serialization and transport add under 1.1 ms per call: about 0.3 ms for the protocol itself, and
about 0.5–0.8 ms more for a real process boundary.

### 8.2 Live: the real model over stdio

One server process. 15 calls: 2 explanations, 2 quizzes, 8 answerable questions, 3 unanswerable.
Times are in milliseconds.

| Call | Client time | Server tool time | Protocol + transport | Outcome |
|---|---|---|---|---|
| explain_topic "Photosynthesis", simple | 34699 | 34666 | 33.0 | ok |
| explain_topic "Black holes", eli5 | 20790 | 20767 | 22.9 | ok |
| generate_quiz, 3 questions, easy, no text (explains first: 2 LLM calls) | 79813 | 79789 | 23.9 | **exactly 3 questions** |
| generate_quiz, given text | 54689 | 54670 | 19.4 | 5 questions |
| ask_document, 8 answerable (science guide) | p50 20488, p95 30572, min 14757 | — | 10.6–40.7 | 7 supported, 1 abstained (failed_verification: "How long until my money doubles?") |
| ask_document, 3 unanswerable | 85–111 | 82–108 | 2.0–7.9 | 3 abstained (no_relevant_passages), no LLM call |

| | Result |
|---|---|
| Errors | **0 / 15** |
| Timeouts | **0 / 15**. The longest call took 79.8 s, against a 300 s limit |
| LLM replies | 16: 5 for explain and quiz, 11 for the 8 answerable questions, so 3 needed a retry. There were 0 malformed-output retries, and the 3-question contract was met first time |
| Protocol + transport, all 15 calls | p50 22.9 ms, p95 33.0 ms, max 40.7 ms. That is at most 0.2% of a call that uses the model |

Protocol time live is about 20–40 ms, against under 1 ms with the stub. After a call without an
LLM it was 2–8 ms. This was not investigated further. The likely cause is contention with the model
threads just after inference, as with the graph's live overhead in Stage 2. It is a hypothesis,
not a measurement.

The single "money doubles" abstention is the known Stage 1 verifier miss: the rule of 72 is
entailed at 0.02 (see the Stage 1 doc), and MCP passes the result through unchanged.

**Memory** (RSS of the MCP server process; Ollama's model memory is in the Ollama process):

| Point | RSS |
|---|---|
| Just started (no models loaded) | 172 MB |
| 20 s later (embedding, reranker and NLI models loaded in the background) | 713 MB |
| After the 15 calls | 400 MB |

RSS on macOS falls as idle pages are compressed, so the last figure is a sample, not a peak. A
second process (the API and the MCP server together) means the three local models are loaded
twice: about +540 MB here. Ollama serves both from one copy of llama3.1.

### 8.3 Tests

| Suite | Result |
|---|---|
| Backend (`pytest`) | **498 passed**, 6 deselected (live). New: 49 MCP tests and 5 REST quiz tests. All earlier tests unchanged |
| Live (`pytest -m live`) | **6 passed**: the 5 earlier tests plus the MCP-over-stdio test (299.6 s for all six) |
| Frontend (`npm test`, `ng build`) | 55 passed, build OK. The frontend didn't change |

---

## 9. Limitations

- **difficulty is not measured.** It is a prompt instruction, and nothing checks that "hard"
  questions are harder. The tool description says so. A measured difficulty would need a labelled
  set and a grader: that belongs to Stage 5 evaluation, if at all.
- **The question count is enforced by rejection.** A model that keeps ignoring it fails the call
  (`llm_bad_response`) after one retry, rather than returning a different count. In the live run,
  llama3.1 met the 3-question contract first time. That is one sample.
- **One question per ask_document call.** Follow-up history isn't offered, so the client model has to
  ask self-contained questions; the description says so. The service supports history, so it could
  be added later.
- **No authentication.** stdio needs none. HTTP is restricted to loopback for that reason.
  Multi-user or remote use would need the SDK's token verification and is out of scope.
- **Two processes, two copies of the local models** (about +540 MB RSS), if the API and the MCP
  server run together. A single process serving both was considered: mounting the MCP HTTP app
  inside FastAPI. It was rejected: it would tie MCP to the FastAPI request lifecycle, which this
  stage was asked to keep separate, and stdio needs its own process anyway.
- **Live latency is a small sample:** 15 calls, one run. It shows where the time goes (the model),
  not a stable p95. The protocol overhead (8.1, 100 calls per transport) is the solid number.
- **SDK schema errors read differently from app errors.** A call that violates the input schema
  (wrong type, value not in the enum, out of range) is rejected by the SDK before the tool runs.
  The client gets an `isError` text message from pydantic, with no `structuredContent`. Errors the
  tool itself detects carry `{"error": {"code", "message"}}`.
- **mcp 2.4.1 adds dependencies:** PyJWT, cryptography, jsonschema, sse-starlette, httpx2,
  opentelemetry-api, mcp-types and others. Their licences are MIT, BSD-3-Clause, Apache-2.0 and
  MIT-0. Installing it upgraded nothing that was already installed.

---

## 10. How to reproduce

```bash
cd backend && source .venv/bin/activate
pip install -r requirements.txt               # adds mcp==2.4.1 (MIT) and its dependencies
pytest tests/test_mcp_server.py tests/test_api.py   # no Ollama needed (test DB on :5433)
pytest -m live -k mcp                         # the real model over stdio (~2-4 min)

# Protocol overhead (stub model) + live latency, errors and memory (real model, ~10 min).
# Uses the evaluation database: run it when no tests or evaluations are using it.
PYTHONPATH=. python experiments/07_mcp_overhead.py --calls 50 --live \
    --json evaluation/results/phase5-stage3-mcp-overhead.json

# Try it interactively with the MCP Inspector (Node; downloads the inspector once):
npx @modelcontextprotocol/inspector .venv/bin/python -m app.mcp_server
```
