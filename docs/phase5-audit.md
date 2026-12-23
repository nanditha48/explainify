# Phase 5 — Stage 0: Repository audit

*Audited 2026-12-23, before any Phase 5 code was written. Nothing in the application was changed
to produce this document.*

## 1. Summary

Explainify is a working local learning app: explanations and quizzes (Phase 2), document Q&A with
RAG on pgvector (Phase 3) and hybrid retrieval with reranking (Phase 4). All tests pass today
(section 4). The retrieval side is strong and well measured. The weak points are all on the
**generation and conversation side**:

- the LLM sometimes answers questions the document doesn't support;
- every question is answered as if it were the first;
- nothing about a learner is remembered between visits;
- diagnostics stop at retrieval.

Phase 5 should fix those in that order. LangGraph, MCP, fine-tuning and the larger evaluation come
after, and only where they make the app measurably better or teach something real.

Three facts shape the plan:

1. **The repository has no git commits.** Phase 5 will change shared files such as `rag_service.py`
   and `config.py`. Without a baseline commit, there is no diff to review and no safe way back.
2. **There is no server-side state for learners.** There are no sessions and no stored history.
   Conversation turns live only in an Angular signal and vanish on reload. Query rewriting and
   memory therefore need new tables. They are additive: no existing table changes.
3. **Only one LLM is installed** (llama3.1 8B, 4.9 GB). A second LLM call for verification uses the
   same model that made the mistake. Its errors are correlated with the answer's, so the plan pairs
   it with checks that are not the LLM.

## 2. What exists

### Architecture today

```
Angular 21 (signals, standalone components)            FastAPI 0.168 (Python 3.12)
  /           home: topic + style                        /api/explain    ──► explanation_service ─┐
  /learn      explanation + quiz      ── /api proxy ──►  /api/quiz       ──► explanation_service ─┤
  /documents  upload, ask, retrieval lab                 /api/health                               ├─► llm_service ─► Ollama (llama3.1 8B)
                                                         /api/documents/*                          │
                                                           upload ─► document_service (PyMuPDF → chunk → embed) ─► Postgres + pgvector
                                                           ask    ─► rag_service ─► RetrievalService ─────────┘
                                                           search ─► rag_service.compare_retrieval (no LLM)
```

The `/ask` flow as it is today, in `rag_service.answer_question`:

```
question ─► RetrievalService.retrieve(mode)            BM25 top-20 + dense top-20 ─► RRF ─► cross-encoder ─► top 4
         ─► per-signal relevance check                 cos ≥ 0.25 | BM25 ≥ 3 | either | logit ≥ −10
         ─► select_context                             relevant only, Jaccard dedupe 0.8, 4,000-char budget
         ─► (none left? return NOT_ENOUGH_INFORMATION, no LLM call)
         ─► build_rag_prompt (9 rules, datamarked <source> blocks)
         ─► llm.generate_structured(RagAnswerDraft)   JSON schema-constrained, 1 retry on invalid JSON
         ─► keep only valid citations; if supported=false, show the standard sentence
         ─► AskResponse (answer, supported, pages, sources+scores, retrieval info)
```

### Components

| Area | Where | State |
|---|---|---|
| LLM client | `app/services/llm_service.py` | Structured JSON via Ollama `format`. Typed errors (unavailable, model missing, timeout, bad response). Bounded retry on invalid JSON only. Logs token counts. |
| Explanations and quizzes | `explanation_service.py`, `prompts/explanation_prompts.py`, `prompts/quiz_prompts.py` | 5 styles. The quiz is grounded in the explanation text, and the server shuffles answer positions. **Stateless**: no history, scores are not stored. |
| PDF ingestion | `document_service.py`, `pdf_service.py`, `chunking.py` | Checks file type, size and page count. Random file names on disk. Background processing. Image-only PDFs get a clear error (no OCR). |
| Embeddings | `embedding_service.py` | all-MiniLM-L6-v2, 384 dimensions, CPU, warmed up at startup. |
| Database | `db/database.py`, `db/schema.sql`, `db/documents_repo.py` | Two tables, `documents` and `document_chunks`. Idempotent schema applied at startup. Parameterised SQL throughout. Pool with timeouts. 503 when the database is down. |
| Retrieval | `services/retrieval/*` (9 modules) | dense, bm25, hybrid (RRF or normalised fusion), hybrid_with_reranking. Falls back to hybrid if the reranker fails. Per-signal relevance thresholds. |
| RAG generation | `rag_service.py`, `prompts/rag_prompts.py` | 9-rule prompt with datamarking against injection. Citation filtering. Shows the standard sentence when unsupported. **No verification after generation.** |
| API errors | `core/errors.py`, `main.py` | Every error has the shape `{"error": {code, message}}`. Unexpected exceptions are logged but not leaked to the client. Validation messages are friendly. |
| Configuration | `core/config.py`, `.env.example` | About 40 `EXPLAINIFY_*` settings, validated. Nothing reaches the browser. |
| Frontend: documents | `features/documents/*` | Upload with progress, status polling, Q&A turns per document (in memory only), retrieval lab (localStorage toggle, mode picker, comparison panel), answer card with sources. |
| Frontend: learning | `features/home`, `features/explanation`, `features/quiz` | Style picker, explanation, quiz scoring computed in the browser. Not persisted. |
| Evaluation | `backend/evaluation/` | 43 labelled queries and 8 unanswerable ones over 2 documents. P@K, R@K, MRR, nDCG, latency. A near-miss script that runs real Ollama N times. Saved JSON results. |
| Experiments | `backend/experiments/01–04` | Embeddings, chunking, BM25 by hand, RRF and reranking. Each asserts its claims against the code. |
| Docs | `README.md`, `backend/README.md`, `docs/phase3-rag.md`, `docs/phase4-retrieval.md` | Current as of Phase 4. |

### Dependencies (runtime, all pinned, free and open source)

fastapi 0.168.4, uvicorn 0.58, httpx 0.29, pydantic 2.14.4, pydantic-settings 2.16.4,
python-multipart, pymupdf 2.3, sentence-transformers 6.3.0 (torch 2.16, transformers 5.27),
numpy 2.5.5, psycopg 3.3 + pool, pgvector 0.5.1, rank-bm25 0.2.2, snowballstemmer 3.2.1.
Dev: pytest 9.2. Frontend: Angular 21, Vitest, Prettier.

Models on disk:

| Model | Where | Size |
|---|---|---|
| llama3.1 8B | Ollama | 4.9 GB |
| all-MiniLM-L6-v2 | Hugging Face cache | about 90 MB |
| ms-marco-MiniLM-L-6-v2 | Hugging Face cache | about 90 MB |

### Hardware (inspected)

Apple M4, 10 cores, **16 GB unified memory**, 307 GB free disk. While idle with Ollama, Postgres
and both servers running, free memory is already low (about 10k free 16 KB pages; most memory is
active or inactive cache). That matters in Stage 7: training a model while llama3.1 is loaded will
compete for the same 16 GB.

## 3. What works (verified on 2026-12-23)

| Check | Result |
|---|---|
| `pytest` (backend unit and integration, fakes for the LLM) | **205 passed**, 4 live deselected, 15 s |
| `npx ng test --watch=false` (frontend) | **50 passed**, 10 files |
| `pytest -m live` (real Ollama + pgvector + reranker) | 4 passed when last run at the end of Phase 4, not re-run for this audit |
| Retrieval baseline (Phase 4, measured) | P@1: dense 0.79, hybrid RRF 0.84, hybrid + rerank 0.93. MRR 0.88 / 0.92 / 0.96. |
| Near-miss baseline (Phase 4, 6 runs per question) | 33/42 correct verdicts. Wi-Fi 7 refused 3/6, iPhone reset refused **0/6**, E-999 refused 6/6, answerable 24/24. |
| Latency baseline (Phase 4) | Retrieval with reranking 60–80 ms. **LLM answer 6–13 s.** |

The Phase 4 numbers are the baselines that Phase 5 must be compared against with the same scripts
and settings.

## 4. Partially implemented or missing, by Phase 5 stage

| Stage | What already exists | What's missing |
|---|---|---|
| 1A Verification | Citation-number filtering. `supported=false` shows the standard sentence. | No check that a cited passage actually **states** the claim. No partial or contradiction verdicts. No retry. |
| 1B Abstention | Retrieval gate (empty context means no LLM call). Prompt rules 3–4. | Near misses pass the gate by design (Phase 4, section 6). The iPhone case fails every time. |
| 1C Follow-ups | The UI shows previous turns per document. | The backend never sees them. Each `/ask` is standalone. |
| 1D Tracing | `RetrievalInfo` has mode, fallback, counts and timings. Each source has its own scores and ranks. | The full BM25 and dense lists before fusion are thrown away inside `HybridRetriever`. No rewritten query, verification result or retry count. |
| 2 LangGraph | n/a | Not installed. Today's flow is straight-line code. |
| 3 MCP | n/a (`frontend/.vscode/mcp.json` is Angular's own editor tool, unrelated) | No MCP server. |
| 4 Memory | The lab toggle in localStorage. | No sessions. No history, preferences or quiz attempts are stored. Explanation style is chosen fresh each time. |
| 5 Evaluation | A strong retrieval eval. The near-miss script. | No answer-quality metrics (faithfulness, correctness and so on). The dataset is small and was tuned on. No dev/validation/test split. |
| 6 Observability | Plain-text logs. Ollama token metrics. Timeouts on Ollama and Postgres. Typed errors. Reranker fallback. | No request IDs. No structured or JSON logs. No per-request record of the workflow path. Latency is in API responses but not in logs. |
| 7 Fine-tuning | n/a | Nothing. |
| 8 Security | Datamarking. Parameterised SQL. Upload limits. Random file paths. Safe error messages. | No sessions to isolate yet. No MCP permissions model. Conversation history would be a **new injection channel**. No security-focused test file. |
| 9 Angular | The lab already separates developer diagnostics from the normal view. | No history, preferences, quiz history or clear-data UI. No "partially supported" state. |

## 5. Technical debt found

1. **No git history.** Recommended fix: commit Phases 1–4 as a baseline before Stage 1.
2. **`.github/modernize/.runtime/agent-hooks/`** was created on 2026-12-22 by a VS Code extension
   (Microsoft's Java-to-Azure modernizer). It is not part of Explainify. It contains telemetry hook
   scripts that point into `~/.vscode/extensions`. It should be gitignored, not committed. I have
   not touched it.
3. **Documents are global.** There is no owner column, so every browser sees every document. That
   is fine for a single-user local app, but "prevent cross-session leakage" in Stage 4 can only
   cover the *new* memory data unless `documents` gets an owner. That would be a schema change to an
   existing table (decision D6).
4. **`AskResponse` always includes retrieval scores and timings**, even when the lab is closed. The
   UI hides them, but any API client sees them. That's harmless today, and Stage 1D's fuller trace
   should be opt-in.
5. **`rag_service.answer_question` does several jobs in one function**: retrieve, select, prompt,
   generate, filter and build the response. Verification and retries need these as separate steps.
   That split is also exactly what LangGraph nodes need, so doing it once in Stage 1 avoids a second
   rewrite in Stage 2.
6. **Logs are plain text through `logging.basicConfig`**, with no request correlation.
7. **Version drift:** `pyproject.toml` says 0.2.0 and the API says 0.4.0.
8. **CORS `allow_headers` is only `Content-Type`.** A session header would need adding. That only
   matters off the dev proxy, which is same-origin.
9. **Evaluation thresholds** (−10, 3.0, 0.25) were tuned on the same queries the results are
   reported on. Phase 4's doc says so, and Stage 5 fixes it with proper splits.

## 6. Proposed implementation plan

Each stage ends with tests run, actual results reported, and a stop for your approval.

### Stage 1: Answer reliability (highest priority)

**Problem.** Retrieval finds *related* passages for near-miss questions, and the 8B model then
writes a fluent answer from them. Phase 4 showed prompting alone tops out (iPhone 0/6).

**Architecture.** A new package `app/services/answering/` splits `answer_question` into steps that
can each be tested. The existing retrieval, context and prompt code is reused unchanged:

```
rewrite (if follow-up) → retrieve → select_context → coverage check → generate
   → verify → [supported: return] [partial: return supported claims, labelled]
              [unsupported or contradicted: retry once with the failed claims named → verify → else abstain]
```

**A. Verifier.** Three layers, cheapest first. The verdicts are supported, partial, unsupported and
contradicted.

1. *Deterministic checks.* The answer is split into sentences (claims).
   - Every claim needs a valid citation.
   - Numbers, codes and quoted names in a claim (E-999, 6 GHz, "turnover") must appear in the
     cited sources.
   - These checks are free, exact and easy to explain.
2. *Local NLI cross-encoder.* Each claim is scored against its cited passages as entailment,
   neutral or contradiction. That label set maps directly onto supported, unsupported and
   contradicted. NLI is trained for exactly this question ("does passage P state claim C?"),
   whereas the reranker is trained for "is P about Q?". The plan does not use reranker scores as
   proof (your requirement). Candidates, all Apache-2.0, sizes checked:

   | Model | Size |
   |---|---|
   | `cross-encoder/nli-deberta-v3-xsmall` | **283 MB** (recommended start) |
   | `cross-encoder/nli-MiniLM2-L6-H768` | 328 MB |
   | `cross-encoder/nli-deberta-v3-small` | 568 MB |

   Expected cost: tens of ms per claim on CPU. **I will measure it, not assume it.**
3. *Optional LLM judge* (llama3.1, a structured claim-by-claim check). It is off by default because
   it shares the generator's blind spots and adds 5–10 s. It stays in the evaluation as a
   comparison so we can see whether it adds anything over NLI.

Retry policy: at most `verify_max_retries=1`, and settings cap it at 2. The retry prompt names the
unsupported claims. If the retry fails verification too, the answer is the standard abstention.
Worst case is 2 generations plus 2 verifications, about 2× today's latency, and only on hard
questions.

**B. Abstention.** Retrieval scores, source coverage and verification all feed the decision. No
single threshold decides it:

- A *coverage* check before generation: the question's key content terms (after stopwords and
  stemming, reusing the Phase 4 tokenizer) are compared with the selected passages. A subject that
  appears nowhere in them, like "iPhone", is a strong abstention signal. Phase 4 saw the model
  answer that question with router steps in every one of 6 runs.
- The doc will spell out where each signal fails. A synonym the document uses instead of the
  question's word ("handset" vs "phone") would make coverage fire wrongly, so coverage is a signal
  to the decision, not a hard gate. Its weight is set on the **dev split** only.

**C. Follow-up rewriting.**
- A cheap test runs first: does the question need context? Signs are pronouns ("it", "that"),
  "what about…", very short questions, and no content noun. Self-contained questions skip the LLM
  call entirely.
- If it does, one llama3.1 call rewrites it into a standalone question using the last 3 turns.
- A deterministic guard then checks that the rewrite adds no content words absent from the history
  and the question. If it does, the original question is used. This covers "don't add facts".
- History is treated as **untrusted** (a previous answer quoted document text), so it is
  datamarked like sources.
- Until Stage 4 builds server memory, the client sends at most 3 recent turns, each length-limited
  (decision D3).

**D. Tracing.**
- A `Trace` object travels through every step: original and rewritten query, BM25 and dense lists
  before fusion (`HybridRetriever` will return them instead of discarding them), RRF ranks,
  reranker scores, selection and relevance decisions, final sources, per-claim verdicts, retry
  count, and per-step timings.
- It is returned only when the request asks for diagnostics (the lab). Normal responses gain only
  `verification: "supported" | "partial" | …`.

**Tests.**
- Unit: the verifier with fake NLI and hand-written claim/passage pairs covering all 4 verdicts.
- Unit: the retry bound, i.e. the fake LLM is never called more than N+1 times.
- Unit: rewrite gate and guard tables, including ambiguous follow-ups, no history, and
  self-contained questions left alone.
- Unit: the trace contents.
- Live: the near-miss script re-run at 6 runs × 7 questions with the same questions as the
  Phase 4 baseline, giving a direct before/after.

### Stage 2: LangGraph workflow

**Problem.** After Stage 1 the flow has a loop (retry), branches (general vs document, abstain vs
answer) and state shared across steps. In plain Python that becomes nested if/while with a growing
argument list.

**Architecture.**
- A `StateGraph` whose typed state is a `TypedDict`: question, history, rewritten query, route,
  candidates, context, draft, verdict, retries, trace, errors.
- Nodes: `load_context → rewrite → classify → (general_explain | retrieve) → generate → verify → decide`.
- `decide` is a conditional edge back to `generate` (bounded by `retries`) or to END.
- The nodes are **thin wrappers around the Stage 1 step functions**, so no logic is duplicated.
- `classify` sends off-document questions ("What is photosynthesis?" asked of a router manual) to
  the existing explanation service, clearly labelled "general explanation, not from your
  document", instead of a bare refusal.
- Checkpointing: `InMemorySaver` keyed by session or thread, used to demonstrate inspecting and
  resuming state. It is not the memory store: Stage 4's tables are, because they're explicit and
  clearable.

**Rollout.** `EXPLAINIFY_WORKFLOW=sequential|graph`, defaulting to sequential until the graph
matches it on the evaluation. Then flip the default and keep the flag for one phase.

**Honest framing for the doc.** For a straight pipeline LangGraph adds dependencies and little
value. It earns its place here through the retry cycle, the routing and the inspectable state.
The doc will show the same flow both ways.

**Dependency.** `langgraph` 1.3.6, verified on PyPI today. It pulls in `langchain-core`. I'll read
the current API docs before writing code.

**Tests.** Each node is unit-tested with fake services. Routing is tested with a table of
question → path. A test checks that the retry cycle terminates. Graph integration runs against
fakes, plus 1 live test.

### Stage 3: MCP server

**Problem.** Other AI clients on this machine (Claude Desktop, VS Code, Claude Code) can't use
Explainify's documents and quizzes. MCP is the standard way to expose tools to them.

**Architecture.**
- A separate process, `backend/mcp_server/`, built on the official `mcp` Python SDK (2.4.1 on PyPI
  today; I'll check the current API before coding).
- **stdio transport only**, so there is no network listener.
- Tools reuse the existing services: `search_documents`, `get_document_summary`, `generate_quiz`,
  `explain_topic`, and `get_learning_history` after Stage 4.
- Inputs are validated with the existing Pydantic schemas.
- Tools take **document IDs, never file paths**.
- Everything is read-only apart from generating content.
- Results have capped sizes. Errors come back as MCP tool errors, never as tracebacks.
- A demo client script lists the tools (discovery) and calls them (invocation). The README gets
  client config snippets.

**Workflow integration, honestly.** Inside our own backend, calling our own code through MCP is
*slower and more complex* than a function call. I propose integrating one tool where the boundary
is real: the graph's `general_explain` route calls `explain_topic` through an MCP client **behind a
flag**. That shows how a workflow consumes tools from another process. The doc will measure the
overhead and say plainly that in-process calls are the right production choice here (decision D7).

**Tests.** In-process MCP client/server tests covering discovery, a valid call, invalid input
rejected, a missing document, and a size cap.

### Stage 4: Memory and personalisation

**Schema.** New tables, created idempotently in `schema.sql`. No existing table changes.

| Table | Holds | Lifetime |
|---|---|---|
| `learning_sessions` | **SHA-256 hash** of the session token, created and last-seen times, `personalisation_opt_in` | Session memory expires after N days idle (cleaned at startup) |
| `conversation_turns` | Session, document, question, rewritten question, answer, verdict | Session memory (expires) |
| `learning_preferences` | Explanation style and similar | **Only stored if opted in** |
| `quiz_attempts` | Topic, score, total, time | Only if opted in |
| `learning_topics` | Topics explained or asked about | Only if opted in |

**Sessions.**
- The server issues a random 128-bit token. The browser keeps it in localStorage and sends it as a
  header.
- Only the hash is stored, so a database dump can't be used to impersonate a session.
- Every query filters by session hash, and tests try to read another session's data.
- `DELETE /api/session/data` clears everything for a session.

**Contents.** No names or emails are collected. Answers are stored in full only for conversation
turns, so follow-ups work. Document text is not copied in.

**Demo.** Ask "What is the eligibility criteria?" then "What about the turnover requirement?". The
trace shows the rewrite and its source turn.

### Stage 5: Evaluation

**Retrieval.** The Phase 4 scripts run unchanged on the Phase 4 dataset for comparable baselines,
then on the new dataset.

**Answers.** Metrics:

| Metric | How it's measured |
|---|---|
| Correctness | Reference answers with required key facts; deterministic check |
| Abstention | Precision and recall of refusals on unanswerable and near-miss questions; deterministic |
| Groundedness and faithfulness | Claim-level NLI. A **different NLI model from the verifier's**, so the pipeline isn't graded by its own judge |
| Answer and context relevance | Embedding similarity, plus the cross-encoder for context |

**RAGAS.** RAGAS 0.4.4 will be tried with Ollama as the judge in an experiment script. Its prompts
are designed for large models, and a judge that is also the generator favours its own output. I'll
report whether it runs, how long it takes, and how well it agrees with the deterministic metrics.
I won't rely on it unless it proves reliable.

**Dataset.**
- 3–4 new documents rendered to real PDFs, so they go through the actual ingestion path. One will
  be a grants/eligibility policy that matches your follow-up example.
- Question types: exact, paraphrase, multi-part, follow-up chains, multi-passage, unanswerable and
  near-miss.
- A dev / validation / test split, with the test file hash-frozen before any tuning.
- **Independence:** if I write every question, the set is not independent of the system's author,
  even with splits (decision D4).

**Configs compared.** Phase 3 dense, Phase 4 BM25, dense, hybrid, and hybrid + rerank, and Phase 5
full. Measured on quality, latency (p50/p95) and peak memory.

**Run time.** About 6–13 s per LLM answer. Retrieval-only configs are fast. Answer-level evaluation
will run only for hybrid + rerank vs Phase 5, with repeats where variance matters. I'll report the
wall-clock time of the run.

**Output.** `docs/phase5-evaluation-report.md`, with measured numbers only.

### Stage 6: Observability and reliability

- A request-ID middleware with a contextvar, echoed in an `X-Request-ID` header and in error bodies.
- JSON log lines through a stdlib `logging` formatter, with no new dependency.
- One summary event per request: workflow path, mode, counts, rerank top score, model, verdict,
  retries, and timings for API, retrieval and inference.
- **Query text is not logged by default.** A hash and length are logged instead, and
  `EXPLAINIFY_LOG_QUERIES=true` logs text in development (decision D5).
- No document text and no secrets in logs.
- Reliability, much of which already exists:
  - **Add:** an overall `/ask` time budget so retries can't exceed it, a readiness check that covers
    Postgres and the models, and an error code for the verifier being unavailable (answer returned,
    marked unverified).

### Stage 7: Fine-tuning experiment

**Hardware facts.** bitsandbytes QLoRA needs CUDA, so it doesn't run on Apple Silicon. On an M4
with 16 GB, the practical route is **MLX-LM** (0.32.2 on PyPI): LoRA, plus LoRA on a 4-bit
quantised base, which is QLoRA in effect. The base would be a 0.5–1.5 B model such as
Qwen2.5-0.5B/1.5B-Instruct or Llama-3.2-1B. Fine-tuning the 8B model on 16 GB is not realistic
alongside the running app.

**Task.** Something small and measurable from this project, e.g. follow-up query rewriting (the
Stage 1C task):
- a train/validation/test split;
- compared with the base small model and with llama3.1;
- with overfitting shown on loss curves.

**Rules.**
- Lives in `experiments/fine_tuning/` and never replaces the Ollama model.
- **The base model download is 1–3 GB, so I'll ask before downloading.**
- The doc reports exactly what was trained, or states plainly that training didn't complete.

### Stage 8: Security and testing

A new `tests/test_security.py` and a threat-model section in the docs. They cover:

- injection through PDFs, through conversation history (new) and through the rewritten query;
- session isolation;
- MCP tool permissions (no paths, size caps);
- SQL parameterisation (with a test of hostile input);
- upload limits;
- that error bodies never contain tracebacks;
- that no secrets appear in responses or logs.

Every test is marked as `unit` (fakes) or `live` (real Ollama, Postgres and models).

### Stage 9: Angular

| Feature | Behaviour |
|---|---|
| Follow-ups | Work naturally in the existing document conversation |
| "Partially supported" state | Shown on the answer card, with the unsupported part explained |
| Conversation history | Restored on reload |
| History page | Topics and quiz scores |
| Preferences | Opt-in switch and a default explanation style |
| Clear my learning data | A button |

The verification and trace views are added to the existing retrieval lab, which stays closed by
default. No rewrites of working pages.

### Stage 10: Documentation

Updated READMEs, `docs/phase5-implementation-report.md`, and per-stage learning notes (LangGraph,
MCP, memory, evaluation). Every claimed result comes from a command in the doc that you can re-run.

## 7. Dependencies Phase 5 would add (all free, local)

| Package | Version on PyPI today | Stage | Notes |
|---|---|---|---|
| NLI cross-encoder weights | n/a (283 MB) | 1 | Runs on the existing sentence-transformers |
| `langgraph` | 1.3.6 | 2 | Pulls in langchain-core |
| `mcp` | 2.4.1 | 3 | Official SDK |
| `ragas` | 0.4.4 | 5 | Eval-only extra, not in runtime requirements |
| `mlx-lm` | 0.32.2 | 7 | Experiment-only, separate requirements file |

The memory footprint grows by about 300 MB (NLI model) in the API process. The MCP server process
loads its own embedder and reranker, about 200 MB, when started.

## 8. Decisions I need from you

| # | Decision | My recommendation |
|---|---|---|
| D1 | Commit Phases 1–4 as a baseline before Stage 1, with `.github/modernize/` gitignored | **Yes.** Each stage then becomes a reviewable diff. |
| D2 | Download `cross-encoder/nli-deberta-v3-xsmall` (283 MB) for claim verification | **Yes.** It's the core of Stage 1. The alternative, an LLM-only judge, shares the generator's blind spots. |
| D3 | Follow-up history in Stage 1 sent by the client (last 3 turns), replaced by server memory in Stage 4 | **Yes.** It keeps the stage order you specified. The rewrite function takes history as an argument, so only its source changes later. |
| D4 | Who writes the frozen **test** split | **You write ≥25 test questions** (any of the new documents), which makes it genuinely independent. Otherwise I write it, freeze it before tuning, and the report labels it "same-author". |
| D5 | Logging query text | **Off by default** (hash + length); on with a development flag. |
| D6 | Make documents per-session (adds a column to the existing `documents` table) | **No.** Keep documents global for this single-user local app and document it. Scope only the new memory tables by session. |
| D7 | MCP inside the workflow | **One flagged tool call** (`explain_topic` on the general-explanation route), with its overhead measured and the trade-off documented. MCP's main purpose here is external clients. |

Stage 7's base model download (1–3 GB) will be its own question when we get there.

## 9. Rules I'll hold myself to

- I won't claim improvements without re-running the Phase 4 scripts and the near-miss script under
  the same settings.
- I won't tune on the test split.
- LLM-dependent results are repeated (≥6 runs where variance matters) and reported with run counts.
- A feature is reported complete only once its tests pass and it has been exercised for real. Code
  existing is not enough.
- Phase 1–4 tests must keep passing at every stage.
- No paid APIs. Nothing leaves the machine except package and model downloads you've approved.
