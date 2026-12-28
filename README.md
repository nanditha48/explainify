# Explainify

**Understand anything. Your way.**

Explainify is an AI-powered learning companion: enter a topic, pick a learning style (Simple, Like
I'm Five, Bollywood, Gossip, Technical) and get an explanation with an analogy, a real-world example,
key takeaways, a mini quiz and follow-up questions. You can also **upload a PDF and ask questions
about it**, and get answers grounded in the document, with the pages they came from.

It is also a hands-on AI Engineering learning project (LLMs → embeddings → RAG → reranking → agents →
MCP → evaluation → fine-tuning), built **entirely with free, local, open-source tools**.

> **Current status: Phase 5, Stage 6 (fine-tuning experiment) complete; Stage 7 not started.** Explanations and quizzes come from an
> open-source LLM running on your machine through Ollama. Uploaded PDFs are searched with **hybrid
> retrieval** (BM25 + local embeddings in PostgreSQL/pgvector, fused with Reciprocal Rank Fusion) and
> **reranked by a local cross-encoder**. Every answer sentence is then **checked against the passage it
> cites by a local NLI model**, with one bounded retry; questions about things the document never
> mentions are refused, and follow-up questions are rewritten from the conversation. The document
> question-answering workflow runs as a **LangGraph state graph** with typed state, conditional routing
> and a bounded retry cycle. The same features are also offered to AI assistants and IDEs as
> **Model Context Protocol tools** (`python -m app.mcp_server`). Conversations remember their recent
> turns, so "Make it simpler" or "Compare the two" just work, and a learner can opt in to **saved
> preferences** (style, how they like to learn, what they find hard) that they can see and delete.
> Every request gets an id (`X-Request-ID`) and one structured, privacy-safe log event (no user
> text), and the whole pipeline is measured on a **locked test set** with reproducible, seeded runs.
> That measurement found a known open issue: on new documents the answer verifier refuses about a third
> of answerable questions, mostly correct answers worded tersely or with "£"
> ([details](docs/phase5-stage5-evaluation-observability.md)). A focused remediation (normalised
> currencies and units, a prompt for complete sentences, a stricter rewriter) gave a modest measured gain
> on development data. One frozen locked-test run then measured answerable accuracy at 57% → 68% and false
> refusals at 34% → 25%, with new regressions: one missed refusal, and weaker handling of ambiguous
> questions. So the problem is reduced, not solved ([remediation report](docs/phase5-verifier-remediation.md),
> [locked-test confirmation](docs/phase5-locked-test-confirmation.md)).
> No cloud, no API keys, no cost.
>
> **Learning guides:** [docs/phase3-rag.md](docs/phase3-rag.md) (embeddings, chunking, pgvector,
> RAG), [docs/phase4-retrieval.md](docs/phase4-retrieval.md) (BM25, hybrid search, RRF,
> reranking, retrieval evaluation), [docs/phase5-stage1-reliability.md](docs/phase5-stage1-reliability.md)
> (answer verification, abstention, follow-up rewriting, tracing) and
> [docs/phase5-stage2-langgraph.md](docs/phase5-stage2-langgraph.md) (the answer workflow as a graph:
> state, nodes, edges, routing), [docs/phase5-stage3-mcp.md](docs/phase5-stage3-mcp.md) (the MCP
> server: tools, schemas, transports, errors) and [docs/phase5-stage4-memory.md](docs/phase5-stage4-memory.md)
> (short- and long-term memory, follow-ups, privacy) and
> [docs/phase5-stage5-evaluation-observability.md](docs/phase5-stage5-evaluation-observability.md)
> (dev / validation / locked test splits, metric definitions, an independent NLI auditor, request ids and
> structured logs), each with the measured results, and
> [docs/phase5-verifier-remediation.md](docs/phase5-verifier-remediation.md) (why the verifier refused
> correct answers, what changed, before/after on development data).

## Architecture

```
┌──────────── Browser ─────────────┐      ┌──────────── backend/ (FastAPI) ─────────────┐      ┌─ Ollama ─┐
│ Angular app (localhost:4200)     │      │                                             │      │          │
│  ExplanationPage                 │      │  routes/explain.py ─┐                       │      │ llama3.1 │
│   └─ inject(ExplanationApi)      │ /api │  routes/quiz.py ────┼─► explanation_service │ HTTP │ (or any  │
│        = HttpExplanationApi ─────┼─────►│  routes/health.py   │     ├─ prompts/       │─────►│  pulled  │
│          (HttpClient)            │ JSON │                     │     └─ llm_service ───┼─────►│  model)  │
│  dev-server proxy: /api → :8000  │◄─────│  schemas/ (Pydantic: validate in and out)   │◄─────│ :11434   │
└──────────────────────────────────┘      └─────────────────────────────────────────────┘      └──────────┘
```

| Layer | Responsibility | Key files |
|---|---|---|
| Angular UI | Topic + style in the URL, loading / error / retry states, quiz | `frontend/src/app/features/` |
| Angular API service | One HTTP call per endpoint, backend errors → readable messages | `frontend/src/app/services/http-explanation-api.ts` |
| FastAPI routes | HTTP in / HTTP out, nothing else | `backend/app/api/routes/` |
| Schemas | Validate requests, constrain + validate LLM output, shape responses | `backend/app/schemas/` |
| Prompts | System prompt, per-style guides, templates, temperatures | `backend/app/prompts/` |
| Services | Build prompt → call LLM → assemble response; quiz shuffling | `backend/app/services/explanation_service.py` |
| LLM client | Talk to Ollama, timeouts, typed errors, validate-and-retry | `backend/app/services/llm_service.py` |
| Documents (Phase 3) | Upload → extract → chunk → embed → store; retrieve → answer with sources | `backend/app/services/{pdf_service,chunking,embedding_service,document_service,rag_service}.py` |
| Database (Phase 3) | PostgreSQL + pgvector schema, pool, parameterised SQL | `backend/app/db/` |
| Retrieval (Phase 4) | BM25, dense, hybrid (RRF), cross-encoder reranking, relevance, context selection | `backend/app/services/retrieval/` |
| Answer reliability (Phase 5.1) | Claim splitting, NLI verification, coverage check, follow-up rewriting | `backend/app/services/answering/{claims,verifier,coverage,rewriter}.py` |
| Answer workflow (Phase 5.2) | LangGraph state graph orchestrating /ask: typed state, nodes, routers, bounded retry, step trace | `backend/app/services/answering/{graph,common,sequential}.py` |
| Shared services (Phase 5.3) | Builds the HTTP client, DB pool and local models once per process, for the API and the MCP server | `backend/app/services/container.py` |
| MCP server (Phase 5.3) | `explain_topic`, `generate_quiz`, `ask_document` as MCP tools over stdio or local HTTP; same services, same errors | `backend/app/mcp_server/` |
| Memory (Phase 5.4) | Anonymous learner sessions, conversations (follow-ups), opt-in preferences, retention; isolation per session | `backend/app/services/memory/`, `backend/app/db/memory_repo.py`, `backend/app/api/routes/memory.py` |
| Angular memory | Session header interceptor, follow-up chips and conversation panel, `/memory` page | `frontend/src/app/services/{memory-api,session-interceptor,learner-session}.ts`, `frontend/src/app/features/memory/` |

**Document Q&A (Phase 3)**

```
Upload:  PDF ─► validate (type, size, %PDF-, opens) ─► 202 "processing"
                   └─(background)─► PyMuPDF text per page ─► chunks (800 chars, 120 overlap, per page)
                                    ─► all-MiniLM-L6-v2 embeddings (384-d, normalised)
                                    ─► INSERT into document_chunks (vector(384)) ─► "ready"
Ask:     question ─┬─► BM25 over the document's chunks (in-memory index) ─► top 20 ─┐
                   └─► same model ─► pgvector ORDER BY embedding <=> query ─► top 20 ─┴─► RRF fusion
                   ─► cross-encoder reranks the top 20 ─► top 4 ─► relevance check (per-signal threshold)
                   ─► drop near-duplicates, fit the size budget ─► numbered, datamarked <source> blocks
                   ─► Ollama (structured JSON: answer, cited_sources, supported, general_knowledge)
                   ─► answer + pages + excerpts (+ how they were retrieved)
```

Since Phase 5 the Ask flow also rewrites follow-ups, refuses questions about things the document
never mentions, and verifies every sentence (one bounded retry). Since Stage 2 it runs as a
LangGraph graph; the path each request takes is in its trace:

```
prepare → classify ─┬─► rewrite ─┐
                    └────────────┴─► retrieve → select_context ─┬─► abstain
                                                                ├─► check_coverage ─┬─► abstain
                                                                │                   └─► generate
                                                                └─► generate
generate ─┬─► verify ─┬─► respond                (supported)
          │           ├─► generate               (one retry, at most)
          │           └─► respond | abstain      (out of attempts: partial kept, or nothing verified)
          ├─► respond                            (no verifier; or model refused on the retry)
          └─► abstain                            (model: the sources don't answer it)
```

In a conversation (Stage 4) the graph also runs `load_memory` after `prepare` (the stored turns
become the rewrite history) and `save_turn` before the end; without one, it is the graph above.

**Memory (Stage 4)**

```
X-Explainify-Session header ─► learner session (hash) ─► preferences, only if memory is ON ─► explanation prompt / quiz difficulty
conversationId ─► conversation (owner, kind, document, not expired) ─► last 3 turns
                ─► "make it simpler" / "compare the two" / "what about it?" resolved ─► the normal pipeline ─► turn saved
```

The retrieval mode is configurable (`dense`, `bm25`, `hybrid`, `hybrid_with_reranking`); see
[docs/phase4-retrieval.md](docs/phase4-retrieval.md) for how each works and how they compare.

**Request flow for one explanation**

1. The home page navigates to `/explain?topic=…&style=…`. The URL is the source of truth.
2. `ExplanationPage` turns the URL into a request and calls `ExplanationApi.explain()` through
   `switchMap`, which cancels any older in-flight request.
3. `HttpExplanationApi` POSTs `{topic, style}` to `/api/explain`. The Angular dev server proxies it to
   FastAPI on port 8000.
4. FastAPI validates the body with `ExplainRequest` (Pydantic). Bad input → **422** before any LLM work.
5. `explanation_service` builds the prompt (system prompt + style guide + template) and calls
   `OllamaClient.generate_structured(prompt, ExplanationDraft)`.
6. The client POSTs to Ollama's `/api/chat` with `format` = the JSON Schema of `ExplanationDraft`, so
   the model can only produce matching JSON. The reply is validated with Pydantic; a malformed reply
   is retried once.
7. The service adds the facts it already knows (topic, style, model) and returns an `Explanation`,
   serialised as camelCase JSON, exactly the TypeScript `Explanation` interface.
8. The page shows the explanation, then sends its text to `/api/quiz`, which works the same way and
   shuffles the answer options before returning.

Errors travel back the same way. See [Error handling](#error-handling).

## Setup

Requirements:

- **Node.js** 20.19+, 22 LTS or 24 LTS (Node 25 works but Angular prints an "unsupported" warning)
- **Python** 3.11+ (macOS's built-in `python3` is 3.9: use Homebrew's `python3.12`)
- **Ollama** and one model (about 5 GB of disk space and 8 GB+ of RAM for an 8B model)
- **Docker Desktop** for PostgreSQL + pgvector (Phase 3). Alternative without Docker: see below.
- ~1 GB of disk for Python packages (PyTorch) and ~90 MB for the embedding model (downloaded once)

### 1. Install Ollama and a model

```bash
brew install ollama            # macOS (or download the app from https://ollama.com/download)
ollama serve                   # start the server (or just open the Ollama app); leave it running
ollama pull llama3.1           # ~4.9 GB, 8B parameters, good on 16 GB RAM
ollama list                    # check it's there
```

Choosing a model (any model works: set `EXPLAINIFY_MODEL`):

| RAM | Suggested model | Download |
|---|---|---|
| 8 GB | `llama3.2:3b` | ~2 GB, faster, less accurate |
| 16 GB | `llama3.1` (8B) **default** | ~4.9 GB |
| 32 GB+ | `qwen2.5:14b` | ~9 GB, slower, better |

Check your free disk space (`df -h ~`) before pulling a model.

`explainify-ft-1b` is an **experimental**, opt-in model built locally in Stage 6. It is a 1B model
fine-tuned with LoRA (1.3 GB). It follows the explanation format better than the base 1B, but its
quiz answer keys are mostly wrong, and in document Q&A it is less accurate than `llama3.1`
([results](docs/phase5-stage6-fine-tuning.md)). It is not the default, and it is not recommended.
It exists only if you rebuild it (commands under Tests below; full procedure in the Stage 6 doc).

### 2. Database (PostgreSQL + pgvector)

```bash
docker compose up -d           # from the project root; PostgreSQL 16 + pgvector on localhost:5433
docker compose ps              # should show explainify-db as healthy
```

The backend creates the extension and tables itself on first use. Data persists in a Docker volume;
`docker compose down -v` deletes it. Port 5433 avoids clashing with a PostgreSQL you may already run.

<details><summary>Without Docker</summary>

Install PostgreSQL 16+ and the pgvector extension (e.g. `brew install postgresql@17 pgvector`, or
build pgvector from source against your server), create a database, and point
`EXPLAINIFY_DATABASE_URL` at it, e.g. `postgresql://you@localhost:5432/explainify`.
</details>

For the backend tests, also create a test database once:

```bash
docker exec explainify-db psql -U explainify -c "CREATE DATABASE explainify_test"
```

### 3. Backend

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt      # runtime + test dependencies
cp .env.example .env                     # optional: only if you want to change a setting
uvicorn app.main:app --reload --port 8000
```

Check it: http://localhost:8000/api/health should say `"status": "ok"`. Interactive API docs are at
http://localhost:8000/docs. On the first start the embedding model (~90 MB) is downloaded in the
background; after that everything works offline.

### 4. Frontend

```bash
cd frontend
npm install
npm start          # http://localhost:4200, proxies /api to the backend on :8000
```

You need **four things running**: Ollama, the database, the backend, and the frontend. Explanations and
quizzes keep working without the database; only the Documents page needs it. If `npm start` was already
running before Phase 2, restart it so it picks up the proxy config.

## Configuration

All backend settings are environment variables (or `backend/.env`), prefixed `EXPLAINIFY_`. See
[`backend/.env.example`](backend/.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `EXPLAINIFY_OLLAMA_URL` | `http://localhost:11434` | Where Ollama listens |
| `EXPLAINIFY_MODEL` | `llama3.1` | Any pulled Ollama model |
| `EXPLAINIFY_LLM_TIMEOUT_SECONDS` | `120` | Max wait for one model reply |
| `EXPLAINIFY_LLM_MAX_RETRIES` | `1` | Extra attempts after malformed output |
| `EXPLAINIFY_LLM_NUM_CTX` | `4096` | Context window (tokens) |
| `EXPLAINIFY_LLM_MAX_TOKENS` | `2048` | Output cap (tokens) |
| `EXPLAINIFY_LLM_SEED` | unset | Fixed sampling seed (evaluation runs); unset = no seed sent, as before |
| `EXPLAINIFY_ANSWER_PROMPT_VERSION` | `v2` | Answer prompt: `v2` asks for complete sentences in the document's own words and units; `v1` = Stages 1–5 |
| `EXPLAINIFY_VERIFIER_NORMALISE` | `true` | Normalise currencies, units and ranges before NLI, and reject a number given the wrong unit |
| `EXPLAINIFY_VERIFIER_EXPAND_FRAGMENTS` | `false` | Judge a ≤4-word answer together with its question |
| `EXPLAINIFY_VERIFIER_MULTI_WINDOW` | `false` | Experimental: also score 1- and 2-sentence premise windows (see the remediation report) |
| `EXPLAINIFY_LOG_FORMAT` | `text` | `text` (key=value) or `json` (one object per line); events hold no user text |
| `EXPLAINIFY_LOG_QUESTION_TEXT` | `false` | Log the raw question text too (local debugging only) |
| `EXPLAINIFY_CORS_ORIGINS` | `["http://localhost:4200"]` | Origins allowed to call the API directly |
| `EXPLAINIFY_DATABASE_URL` | `postgresql://explainify:explainify@localhost:5433/explainify` | PostgreSQL + pgvector |
| `EXPLAINIFY_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embeds chunks **and** questions |
| `EXPLAINIFY_EMBEDDING_DIMENSION` | `384` | Must match the model and the `vector(n)` column |
| `EXPLAINIFY_CHUNK_SIZE` / `_OVERLAP` | `800` / `120` | Characters per chunk / repeated between chunks |
| `EXPLAINIFY_TOP_K` | `4` | Passages retrieved per question |
| `EXPLAINIFY_MIN_SIMILARITY` | `0.25` | Cosine similarity below which a passage counts as unrelated |
| `EXPLAINIFY_RETRIEVAL_MODE` | `hybrid_with_reranking` | `dense`, `bm25`, `hybrid` or `hybrid_with_reranking` |
| `EXPLAINIFY_CANDIDATES_PER_METHOD` | `20` | Hybrid: candidates from BM25 and from dense before fusion |
| `EXPLAINIFY_FUSION` / `_RRF_K` | `rrf` / `60` | Fusion strategy (`rrf` or `normalised`) and RRF's k |
| `EXPLAINIFY_BM25_K1` / `_BM25_B` | `1.2` / `0.75` | BM25 term-frequency saturation / length normalisation |
| `EXPLAINIFY_MIN_BM25_SCORE` / `_MIN_RERANK_SCORE` | `3.0` / `-10.0` | Relevance thresholds for BM25 and the cross-encoder |
| `EXPLAINIFY_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local reranker (~90 MB, CPU) |
| `EXPLAINIFY_RERANK_CANDIDATES` | `20` | How many fused candidates the cross-encoder re-scores |
| `EXPLAINIFY_CONTEXT_MAX_CHARS` | `4000` | Max source text sent to the LLM |
| `EXPLAINIFY_MAX_UPLOAD_MB` / `_MAX_PDF_PAGES` | `20` / `500` | Upload limits |
| `EXPLAINIFY_ANSWER_ORCHESTRATOR` | `graph` | `graph` (LangGraph) or `sequential` (the Stage 1 reference, same results) |
| `EXPLAINIFY_MCP_TRANSPORT` | `stdio` | MCP server transport: `stdio` (the client starts it) or `streamable-http` |
| `EXPLAINIFY_MCP_HOST` / `_MCP_PORT` | `127.0.0.1` / `8765` | streamable-http only; loopback addresses only (no authentication) |
| `EXPLAINIFY_MCP_TOOL_TIMEOUT_SECONDS` | `300` | The most one MCP tool call may take, model calls included |
| `EXPLAINIFY_MEMORY_ENABLED` | `true` | Conversations and learner memory; `false` turns both off (everything else unchanged) |
| `EXPLAINIFY_MEMORY_CONVERSATION_TTL_HOURS` | `24` | A conversation is deleted this long after its last use |
| `EXPLAINIFY_MEMORY_MAX_STORED_TURNS` | `20` | Turns kept per conversation (follow-ups read the last `EXPLAINIFY_REWRITE_HISTORY_TURNS`, 3) |
| `EXPLAINIFY_MEMORY_SESSION_TTL_DAYS` | `90` | A learner session and its preferences are deleted after this many days unused |
| `EXPLAINIFY_MEMORY_MAX_PREFERENCES_PER_KIND` | `20` | Most saved values per list preference |

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`: 22M parameters, **384 dimensions**,
reads up to 256 tokens (~1,100 characters), runs on CPU. Changing the model means re-creating the
database, because vectors from different models can't be compared.

**Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`: 22.7M parameters, ~90 MB, CPU; about 3.5 ms
per (question, passage) pair on an Apple M4. Downloaded once on first use. If it can't be loaded,
retrieval falls back to hybrid order and the response says so.

The frontend contains no backend configuration: it only calls the relative path `/api`.

## API

### `POST /api/explain`

```bash
curl -s localhost:8000/api/explain -H 'Content-Type: application/json' \
  -d '{"topic": "Machine Learning", "style": "like_im_five"}'
```

`style` is one of `simple`, `eli5` (alias `like_im_five`), `bollywood`, `gossip`, `technical`; it
defaults to `simple`. `topic` is 2–200 characters after trimming.

```json
{
  "topic": "Machine Learning",
  "style": "eli5",
  "title": "Learning Machines: Fun and Smart Friends",
  "summary": "Machines can learn from us, just like you do!",
  "explanation": ["Imagine a toy robot…", "…"],
  "analogy": "Learning machines are like puppies…",
  "example": "Your smart speaker can recognise your voice…",
  "keyTakeaways": ["…", "…", "…"],
  "followUpQuestions": ["…", "…", "…"],
  "source": "llm",
  "model": "llama3.1"
}
```

### `POST /api/quiz`

```bash
curl -s localhost:8000/api/quiz -H 'Content-Type: application/json' \
  -d '{"topic": "Machine Learning", "explanation": "Machine learning lets computers learn patterns from examples…"}'
```

`explanation` is the text to quiz on (20–12,000 characters). Returns about 5 questions. Optional
(Phase 5.3): `questionCount` (3–7, enforced exactly) and `difficulty` (`easy` / `medium` / `hard`, an
instruction to the model). Without them the request is exactly what it was before.

```json
{
  "topic": "Machine Learning",
  "questions": [
    {
      "question": "What happens when a machine learns from us?",
      "options": ["It stays the same", "It gets dumber", "It breaks", "It gets smarter"],
      "correctIndex": 3,
      "rationale": "The explanation says machines get smarter as they learn."
    }
  ],
  "model": "llama3.1"
}
```

### `GET /api/health`

```json
{"status": "ok", "ollama_reachable": true, "model": "llama3.1", "model_available": true, "detail": null}
```

### Documents

| Method & path | What it does | Success |
|---|---|---|
| `POST /api/documents/upload` | multipart `file` (PDF). Validates, then processes in the background | **202** + document (`status: processing`) |
| `GET /api/documents` | All documents, newest first | 200 |
| `GET /api/documents/{id}` | One document; poll it until `status` is `ready` or `failed` | 200 |
| `POST /api/documents/{id}/ask` | `{"question": "...", "history"?: [{"question", "answer"}] (≤ 3), "retrievalMode"?: "...", "diagnostics"?: bool}` → verified answer with sources | 200 |
| `POST /api/documents/{id}/search` | `{"question": "...", "modes"?: [...], "topK"?: n}` → what each retrieval mode finds, with scores and latency (no LLM) | 200 |
| `DELETE /api/documents/{id}` | Deletes the document and all its chunks | 204 |

```bash
curl -s -F "file=@notes.pdf;type=application/pdf" localhost:8000/api/documents/upload
curl -s localhost:8000/api/documents/1                       # → "status": "ready", "chunkCount": 12
curl -s localhost:8000/api/documents/1/ask -H 'Content-Type: application/json' \
  -d '{"question": "Why do some germs survive the medicine meant to kill them?"}'
```

```json
{
  "question": "Why do some germs survive the medicine meant to kill them?",
  "answer": "A few bacteria may carry random mutations that let them survive a drug.",
  "supported": true,
  "generalKnowledge": null,
  "documentId": 6,
  "documentName": "science-guide.pdf",
  "pages": [9],
  "sources": [
    {"sourceNumber": 1, "chunkId": 9, "chunkIndex": 8, "pageNumber": 9,
     "excerpt": "Antibiotic resistance. Antibiotics kill bacteria…", "similarity": 0.4638, "cited": true,
     "scores": {"dense": 0.4638, "bm25": 4.5734, "fusion": 0.0328, "rerank": 1.282}},
    {"sourceNumber": 2, "pageNumber": 2, "excerpt": "Vaccines and the immune system…", "similarity": 0.3983,
     "cited": false, "scores": {"dense": 0.3983, "bm25": 2.0658, "fusion": 0.0323, "rerank": -4.1091}, "…": "…"}
  ],
  "model": "llama3.1",
  "retrieval": {"mode": "hybrid_with_reranking", "requestedMode": "hybrid_with_reranking",
                "fallback": null, "retrieved": 4, "relevant": 2, "droppedDuplicates": 0,
                "droppedForBudget": 0, "timingsMs": {"embed": 6.26, "search": 16.52, "rerank": 73.28, "total": 96.11}}
}
```
(A real response, shortened. Two of the four retrieved passages passed the reranker threshold and were
sent to the model.)

Each passage's `scores` are on that method's own scale (cosine, BM25, RRF, cross-encoder logit) and
must not be compared with each other. In the app, the **Retrieval lab** (below the question box,
closed by default) lets you pick a mode and compare all four side by side.

When nothing in the document is relevant, the answer is *"The document does not provide enough
information to answer this question."* with `supported: false` (and no LLM call is made).

**Phase 5 fields.** Every answer has `verification`:

| `status` | Meaning |
|---|---|
| `supported` | Every statement was found in the passage it cites (NLI entailment + exact number/code check) |
| `partial` | Unsupported statements were removed after a retry; what's shown is supported (`claimsRemoved`). Only when at least half the statements survive, each verified against a source the answer credits; otherwise `abstained` |
| `abstained` | No answer; `reason` is `no_relevant_passages`, `not_in_document` (with `missingTerms`, e.g. `["iPhone"]`), `model_abstained` or `failed_verification` (after one retry) |
| `unverified` | The NLI model couldn't load: the answer is shown, marked as not double-checked |
| `not_checked` | Verification is turned off (`EXPLAINIFY_VERIFICATION_ENABLED=false`) |

`rewrittenQuestion` is set when a follow-up ("How do I fix it?") was rewritten into a standalone
question; `question` is always what the learner typed. With `"diagnostics": true` (the Retrieval lab
sends it) the response also carries `trace`: the rewrite decision, each retrieval method's ranking
before fusion, every candidate's scores and selection decision, each generation attempt with
per-sentence verdicts and NLI probabilities, retries and timings.

**Access control (known limitation).** Explainify has no accounts: every document is visible to
anyone who can reach the backend, and any client can ask about any document id. That is acceptable
only because it runs on `localhost` for one learner. Do not expose the backend on a network as is.
Phase 5 Stage 4 adds anonymous sessions for *learning memory*, but documents stay shared by design
(decision D6 in [docs/phase5-audit.md](docs/phase5-audit.md)). A session is a random token, **not**
authentication, and memory never grants access to a document.

### Memory and conversations (Phase 5, Stage 4)

| Method | Path | Result |
|---|---|---|
| POST | `/api/memory/session` | 201 `{sessionToken, memoryEnabled: false}`: send the token as `X-Explainify-Session` |
| GET / DELETE | `/api/memory` | The session's settings and preferences / forget everything (session, preferences, conversations) |
| PUT | `/api/memory/settings` | `{memoryEnabled}`: long-term memory on or off (off by default) |
| POST / DELETE | `/api/memory/preferences` | Save one `{kind, value}` (memory on) / delete all |
| PUT / DELETE | `/api/memory/preferences/{id}` | Change / delete one |
| POST | `/api/conversations` | `{kind: "explain"}` or `{kind: "document", documentId}` |
| GET / DELETE | `/api/conversations/{id}` | Its turns / delete it |

`POST /api/explain` and `POST /api/documents/{id}/ask` accept `conversationId`; their responses then
carry `conversation: {id, turns, saved}` (explanations also `followUp` and `personalised`). Without
it, both behave exactly as before. Details, examples and the privacy table:
[docs/phase5-stage4-memory.md](docs/phase5-stage4-memory.md).

### Error handling

Every error has the same body, `{"error": {"code": "...", "message": "..."}}`, and the UI shows
`message`.

| Status | `code` | When |
|---|---|---|
| 422 | `invalid_request` | Empty / too long topic, unsupported style, missing fields |
| 503 | `llm_unavailable` | Ollama isn't running |
| 503 | `model_not_found` | The configured model isn't pulled (message includes the `ollama pull` command) |
| 504 | `llm_timeout` | The model didn't answer within the timeout |
| 502 | `llm_bad_response` | The model's output stayed malformed or incomplete after retrying |
| 500 | `internal_error` | A bug in the backend (details are logged, not returned) |
| 413 | `file_too_large` | Upload over `EXPLAINIFY_MAX_UPLOAD_MB` |
| 415 | `unsupported_file_type` | Not a PDF (by name, type or the file's first bytes) |
| 422 | `invalid_pdf` | Corrupted, password-protected, empty, or too many pages |
| 404 | `document_not_found` | Unknown or deleted document |
| 409 | `document_not_ready` | Asking a document that is still processing or failed |
| 503 | `database_unavailable` | PostgreSQL isn't running (`docker compose up -d`) |
| 503 | `embedding_unavailable` | The embedding model couldn't be loaded / downloaded |
| 404 | `session_not_found` / `conversation_not_found` / `preference_not_found` | Unknown, expired, or another session's |
| 410 | `conversation_expired` | The conversation passed its retention: start a new one |
| 409 | `conversation_mismatch` | A conversation used for another kind or another document |
| 409 | `memory_off` / `memory_disabled` | Saving a preference with memory off / memory disabled on the server |
| 422 | `nothing_to_follow_up` / `invalid_preference` | "Make it simpler" with nothing before it / an invalid or personal-looking preference |
| — | (`retrieval.fallback`) | The reranker couldn't be loaded: the answer still comes, using hybrid order |
| — | (`verification.status: unverified`) | The NLI verifier couldn't be loaded: the answer still comes, marked unverified |

Scanned (image-only) PDFs are accepted but end with `status: "failed"` and a message saying no text was
found and OCR isn't supported yet. They are never silently treated as processed.

In the browser, `HttpExplanationApi.toUserError()` also covers the cases where no response arrives at
all (backend not running). The results page shows a **Try again** button; the quiz card has its own.

### Request ids and logs (Phase 5, Stage 5)

Every API response carries an `X-Request-ID` header (the client's own, if it sends a well-formed one), and
every log line of that request shows it. Each unit of work writes one structured event (`ask`, `explain`,
`mcp_tool`, `request`, `error`) with ids as fingerprints, routes as templates, timings, retrieval and
verification outcomes, and LLM calls and tokens, but **no user text**: no questions, topics, answers,
preferences, document text or session tokens, and errors by code only. `EXPLAINIFY_LOG_FORMAT=json` writes
one JSON object per line. With `diagnostics: true`, the trace also includes `requestId` and LLM token
counts. Details: [docs/phase5-stage5-evaluation-observability.md](docs/phase5-stage5-evaluation-observability.md).

### Execution traces (Part 2: Under the Hood, in progress)

Send `X-Explainify-Trace: 1` with `POST /api/explain`, `POST /api/quiz`,
`POST /api/documents/{id}/ask` or `POST /api/documents/{id}/search`. The response then carries
`X-Explainify-Trace-Id`, and `GET /api/traces/{id}` returns what actually ran, stage by stage:
- each stage's name, parent stage, start and end time, duration and status
- the stage's error code, if it failed
- safe measurements such as token counts, Ollama's own timings, attempt numbers and prompt sizes
- a reference to the code that ran

For document questions, the trace also shows:
- each LangGraph node that ran, and each conditional edge taken (`graph.route`), including verification retries
- dense and BM25 retrieval, which run at the same time and are timed separately
- the fusion and reranking steps, with chunk ids and scores, and the reranker fallback when it happened
- context selection decisions and the coverage check (as counts)
- each verification attempt with its per-claim verdicts and NLI scores
- the abstention reason, and memory reads and writes (as counts)

The in-process MCP server (`build_server(..., trace_store=...)`) records one trace per tool call. It
returns the trace id in the result's `_meta` under `explainify/traceId`. The stdio and HTTP MCP
servers never record traces.

Without the header, nothing is recorded and the request is unchanged. The `diagnostics` trace in
the ask response is also unchanged.

The reranker, verifier and embedding models load lazily. A trace shows `model.load` only when that
request loaded the model, or waited for another request to finish loading it (`loaded_here`). The
scoring itself is a separate `model.predict` or `model.encode` stage, with `model_was_loaded`.
Loading behaviour is unchanged. `GET /api/workflows/answer-graph` returns the compiled LangGraph
workflow's nodes and edges.

**Under the Hood page** (`/under-the-hood`). Recording is opt-in and off by default. Once you
switch on "Record how my requests are handled" on that page, explanations, quizzes and document
answers in the browser link to their own trace ("See how this was made"; "See what went wrong" for a failure).
The page shows:
- the LangGraph workflow, with the path that ran highlighted and retried nodes marked ×2
- dense and BM25 retrieval as parallel lanes, with their measured overlap and each method's
  top-ranked chunks and scores
- each answer attempt, with per-sentence verification scores against the real thresholds
- abstention reasons
- Ollama's own load, prompt and generation timings, and which local models were already loaded
- a full expandable timeline

It has a beginner mode and a technical mode. Only while recording is on does the browser send
`X-Explainify-Trace: 1` with those three requests; while it is off nothing is traced and no
result shows a trace link.

Traces never contain prompts, answers, topics, document text, preference values, session tokens,
credentials or URLs.

Traces are kept in memory only: at most 200, each for 30 minutes, and all are lost on restart. A
trace made with a learner session header can only be read with the same header.

A trace id is not authentication. Explainify has no accounts and is meant to run on localhost. The
design is described in `backend/app/core/tracing.py`.

## Tests

```bash
cd backend && source .venv/bin/activate
pytest                 # 743 tests: Ollama simulated; real embedding model, reranker + pgvector test DB
pytest -m live         # 6 slow tests against your real Ollama + models (skip if it isn't running)

# Experiments and evaluation (learning; not part of the app)
python experiments/01_embeddings_basics.py   # embeddings + cosine similarity by hand
python -m experiments.02_chunking            # chunk size / overlap vs retrieval quality
python -m experiments.03_bm25_basics         # TF, IDF, saturation, length normalisation, by hand
python -m experiments.04_rrf_and_reranking   # RRF worked example, bi- vs cross-encoder, rerank cost
python -m evaluation.retrieval_eval          # all retrieval modes: P@K, R@K, MRR, nDCG, latency
python -m evaluation.retrieval_eval --chunk-size 400 --overlap 60 --rerank-candidates 10 --verbose
python -m evaluation.near_miss_eval 6         # does the LLM refuse unanswerable near-miss questions? (needs Ollama)
python -m evaluation.verifier_calibration     # NLI verifier: premise design (dev) + thresholds (validation)
python -m evaluation.nli_model_comparison     # xsmall vs small NLI model on validation (downloads ~540 MB once)
python -m evaluation.answer_eval --repeat 3 --json out.json   # Phase 4 vs Phase 5 answers, full traces (~1 h, needs Ollama)
python -m experiments.06_langgraph_overhead   # graph vs sequential orchestration cost (no model)
PYTHONPATH=. python experiments/07_mcp_overhead.py --live     # MCP protocol overhead; live latency + memory (~10 min)
PYTHONPATH=. python -m experiments.08_memory_overhead         # memory: each DB operation, and what a conversation adds to /ask
PYTHONPATH=. python -m experiments.08_memory_live --base http://127.0.0.1:8013   # live walkthrough (needs a running backend)

# Stage 5: splits (dev / validation / LOCKED test), every dimension, reproducible runs
# (full list and timings: docs/phase5-stage5-evaluation-observability.md, section 7)
python -m evaluation.splits                   # splits, content hashes, lock status, overlap check
python -m evaluation.retrieval_eval --split test --json out.json          # retrieval on the locked test set
python -m evaluation.answer_eval --split test --configs phase4 phase5 --repeat 3 --seed 1000 --json out.json
python -m evaluation.verifier_test_eval --split test     # verifier vs human labels at the calibrated thresholds
python -m evaluation.memory_scorecard        # deterministic memory rules, per dimension
python -m evaluation.memory_live_eval        # reference resolution + preference uptake with llama3.1
python -m evaluation.claim_form_diagnostic --answers out.json   # why the NLI verifier rejects correct answers
python -m evaluation.stage5_report           # Markdown report + redacted CSV from the saved results

# Verifier remediation: dev / validation only (docs/phase5-verifier-remediation.md, section 9)
python -m evaluation.verifier_remediation_eval challenge     # dev challenge set, per category, per variant
python -m evaluation.verifier_remediation_eval reverify --answers out.json   # re-verify a run's recorded drafts
python -m evaluation.gate_diagnostic         # can any relevance threshold separate unanswerable questions?

# Stage 6: fine-tuning experiment (docs/phase5-stage6-fine-tuning.md; isolated venv, requirements-training.txt)
PYTHONPATH=. .venv/bin/python -m training.scripts.prepare                       # assemble the SFT data + manifest
PYTHONPATH=. training/.venv/bin/python -m training.scripts.train training/configs/lora.yaml   # ~1.6 h, ~8 GB, Ollama idle
training/.venv/bin/python -m training.scripts.export_ollama --experiment lora-r16-bf16       # -> explainify-ft-1b
PYTHONPATH=. .venv/bin/python -m training.evaluation.generation_eval            # explanations, quizzes, general probe (~8 h)
EXPLAINIFY_MODEL=explainify-ft-1b PYTHONPATH=. .venv/bin/python -m evaluation.answer_eval --split finetune_test --configs phase5 phase5_no_verifier --seed 1000 --json out.json

cd frontend
npm test -- --watch=false   # 77 Vitest tests
npm run build               # production build into frontend/dist/
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Can't reach the Explainify backend" | Start the backend: `uvicorn app.main:app --reload --port 8000` in `backend/` |
| "Can't reach Ollama" | Run `ollama serve` (or open the Ollama app); check `curl localhost:11434/api/tags` |
| "The model 'x' isn't installed" | `ollama pull x`, or set `EXPLAINIFY_MODEL` to a model from `ollama list` |
| "took longer than 120 seconds" | The first request loads the model into memory: retry. Otherwise raise `EXPLAINIFY_LLM_TIMEOUT_SECONDS` or use a smaller model |
| "incomplete or in the wrong format" | Retry; small models occasionally fail. A larger model is more reliable |
| Requests 404 at `localhost:4200/api/...` | Restart `npm start` so the dev server loads `proxy.conf.json` |
| `python3 -m venv` gives Python 3.9 | Use `python3.12 -m venv .venv` (`brew install python@3.12`) |
| "Can't reach the document database" | `docker compose up -d` (start Docker Desktop first) |
| Upload ends as "failed: no extractable text" | It's a scanned PDF; OCR isn't implemented. Use a PDF with selectable text |
| "The embedding model couldn't be loaded" | The first run needs internet to download it (~90 MB); later runs are offline |
| "database stores vector(384) … model makes vector(768)" | You changed `EXPLAINIFY_EMBEDDING_MODEL`. Switch back, or `docker compose down -v` and re-upload |
| Answers say "not enough information" for things you know are there | Open the Retrieval lab and click *Compare retrieval methods*: if no method finds the passage, rephrase; if one does, try that mode. Thresholds: `EXPLAINIFY_MIN_RERANK_SCORE`, `_MIN_SIMILARITY` |
| "Retrieved with Hybrid" although reranking was requested | The cross-encoder couldn't load (first run offline?). See the backend log; it downloads ~90 MB once |
| "couldn't be double-checked" under answers | The NLI verifier couldn't load (first run needs internet for ~280 MB). See the backend log |
| A correct answer comes back as "not enough information" | Verification rejects true statements the small NLI model doesn't recognise (≈18% of true claims on validation data). Open the Retrieval lab to see per-sentence verdicts; see docs/phase5-stage1-reliability.md |
| Slow on a laptop | Expected: ~20–30 s per explanation for an 8B model on an M-series Mac. Try `llama3.2:3b` |

## MCP server (Phase 5, Stage 3)

Explainify's three features as [Model Context Protocol](https://modelcontextprotocol.io) tools, for
any MCP client (Claude Desktop, an IDE assistant, the MCP Inspector). It is a separate process from
the API, using the same services, models and database. Details: [docs/phase5-stage3-mcp.md](docs/phase5-stage3-mcp.md).

| Tool | Arguments | Returns |
|---|---|---|
| `explain_topic` | `topic`, optional `style` (simple · eli5 · bollywood · gossip · technical), `new_conversation`, `conversation_id` | the explanation, as `/api/explain` |
| `generate_quiz` | `topic`, optional `difficulty`, `number_of_questions` (3–7), `explanation` | the quiz (explains the topic first if no text is given) |
| `ask_document` | `question`, optional `document_id`, `diagnostics`, `new_conversation`, `conversation_id` | the verified answer with cited pages, as `/api/documents/{id}/ask` |

```bash
cd backend && source .venv/bin/activate
python -m app.mcp_server                                  # stdio: normally started by the client
python -m app.mcp_server --transport streamable-http       # http://127.0.0.1:8765/mcp
```

A client configuration (stdio). Use absolute paths, and keep Ollama and the database running:

```json
{
  "mcpServers": {
    "explainify": {
      "command": "/path/to/explainify/backend/.venv/bin/python",
      "args": ["-m", "app.mcp_server"],
      "cwd": "/path/to/explainify/backend"
    }
  }
}
```

Uploading documents stays in the web app. Conversations (Stage 4): pass `new_conversation: true`,
then the returned `conversation.id` as `conversation_id` for follow-ups. MCP conversations have no
owner (anyone with the id can continue them), and MCP never uses saved learner preferences.

## Offline demo mode

The Phase 1 sample data still exists. To use it without a backend, change the `ExplanationApi`
provider in `frontend/src/app/app.config.ts` back to `SampleExplanationApi` (the line is in a comment
there).

## Roadmap

1. ✅ **Frontend MVP**
2. ✅ **Local backend**: FastAPI + Ollama, structured JSON output, validation, timeouts
3. ✅ **Embeddings + RAG**: PDF ingestion, chunking, Sentence Transformers, PostgreSQL + pgvector
4. ✅ **Advanced retrieval**: BM25, hybrid search, RRF, cross-encoder reranking, retrieval evaluation
5. **Advanced AI engineering** (in progress, [audit](docs/phase5-audit.md)): ✅ Stage 1 answer
   verification, abstention, follow-up rewriting, tracing · ✅ Stage 2 LangGraph orchestration ·
   ✅ Stage 3 MCP server · ✅ Stage 4 memory and personalisation · ✅ Stage 5 evaluation (locked test set,
   independent auditor, RAGAS pilot) and observability · ✅ Stage 6 fine-tuning experiment (LoRA on
   Llama-3.2-1B, [results](docs/phase5-stage6-fine-tuning.md): better format, not better answers; not
   adopted) · 7 security, integration and final validation

## Zero-cost policy

Only free, open-source, locally run tools. No paid APIs, subscriptions or cloud infrastructure.
