# Phase 5 · Stage 2: The answer workflow as a LangGraph graph

*Document Q&A (`POST /api/documents/{id}/ask`) is now orchestrated by a LangGraph state graph.
The steps themselves are unchanged from Stage 1: retrieval, coverage, generation, verification,
the retry and the partial rule. What changed is how control moves between them. Every number
below was measured with a command in section 8.*

## 1. Why a graph here, and only here

LangGraph is a library for running a **state machine**: a typed state object, nodes that read the
state and return updates to it, and edges (fixed or conditional) that decide which node runs next.
It runs in-process. There is no server or account, and the licence is MIT.

**What /ask actually has is control flow.** In Stage 1, one 160-line function held:
- four different exits to "not enough information" (nothing relevant, a missing term, the model
  refusing, failed verification);
- a generate ⇄ verify loop that must stop after one retry;
- a rule that can turn a kept partial draft into an abstention;
- early `return`s inside a `for` loop.

That's exactly what a state graph makes explicit:

| Stage 1 (one function) | Stage 2 (graph) |
|---|---|
| Decisions are `if`s spread through the function | Each decision is a **named router**, a pure function of the state, unit-tested on its own |
| "Why did it retry?" needs reading code and logs | `trace.steps` records the path: `… → generate → verify → generate → verify → respond` |
| The retry bound is a `for` loop's range | Bounded **twice**: the attempt counter in state, and LangGraph's `recursion_limit` (a routing bug raises `WorkflowError` instead of looping) |
| New behaviour means more early returns | Stages 3–4 (MCP, memory) add nodes and edges |

**Where it isn't used, on purpose:**

- **Retrieval stays one node.** Dense + BM25 → RRF → reranking, with its fallback to hybrid order
  when the reranker fails, is `RetrievalService.retrieve`. `/search` and the evaluation harness
  call the same method. Splitting reranking into its own graph node would duplicate that logic or
  fork it. Its internal stages are still visible in `trace.retrieval.stages` and its timings.
- **Claim extraction stays inside `verify`.** Splitting an answer into sentences
  (`claims.split_claims`) is the first line of `AnswerVerifier.verify`. As a separate node it
  would move one function call and add a state key, without adding a decision.
- **No agents, no tool calling, no LLM-chosen routing.** Every edge is decided by code from the
  state. The LLM is called in exactly two nodes (`rewrite`, `generate`), as in Stage 1.
- **Explanations and quizzes are untouched.** `/api/explain` and `/api/quiz` are a single
  structured LLM call each, and a graph would add nothing there.

## 2. The graph

Drawn by LangGraph from the compiled graph (`answer_graph().get_graph().draw_mermaid()`), so it
can't drift from the code. Dotted arrows are conditional edges.

```mermaid
graph TD;
	__start__([__start__]):::first
	__start__ --> prepare;
	prepare --> classify;
	classify -.->|follow-up| rewrite;
	classify -.->|standalone| retrieve;
	rewrite --> retrieve;
	retrieve --> select_context;
	select_context -.->|no relevant passages| abstain;
	select_context -.->|coverage on| check_coverage;
	select_context -.->|coverage off| generate;
	check_coverage -.->|term missing| abstain;
	check_coverage -.-> generate;
	generate -.->|model refused, nothing kept| abstain;
	generate -.->|no verifier / refused on retry, partial kept| respond;
	generate -.-> verify;
	verify -.->|supported or unverified| respond;
	verify -.->|attempts left| generate;
	verify -.->|out of attempts, partial kept| respond;
	verify -.->|out of attempts, nothing verified| abstain;
	respond --> __end__([__end__]):::last;
	abstain --> __end__;
```

The longest valid path has 11 nodes: prepare, classify, rewrite, retrieve, select_context,
check_coverage, generate, verify, generate, verify, respond. The recursion limit is set to 12.

## 3. Nodes

Each node does one job and returns **only the state keys it changes**.

| Node | What it does | Reuses (unchanged) | Can set `abstain_reason` |
|---|---|---|---|
| `prepare` | Loads the document (404/409 propagate as before) and fixes the request's limits: mode, coverage on/off, verifier present, `max_attempts` | `common.get_ready_document` | |
| `classify` | Decides whether this is a follow-up, in code with no LLM call: rewriting off, no history, or a standalone question skip the rewrite | `rewriter.skip_rewrite` (the Stage 1 gate) | |
| `rewrite` | The LLM proposes a standalone question; the guard accepts it or keeps the original | `rewriter.rewrite_question` | |
| `retrieve` | Phase 4 retrieval: dense + BM25 → RRF → cross-encoder reranking (falls back to hybrid order) | `RetrievalService.retrieve` | |
| `select_context` | Relevant passages only, no near-duplicates, within the budget | `retrieval.context.select_context` | `no_relevant_passages` |
| `check_coverage` | Does the document mention every specific term the question names? | `coverage.check_coverage` | `not_in_document` |
| `generate` | One llama3.1 draft; on the retry the prompt names the rejected statements | `common.generate_draft` → `build_rag_prompt` | `model_abstained` (when no earlier draft is kept) |
| `verify` | Every sentence against the sources it credits: NLI + exact number/code checks; keeps the best draft | `common.verify_draft` → `AnswerVerifier.verify` | `failed_verification` (out of attempts, nothing kept) |
| `respond` | The kept draft as the answer, trimmed if partial; if the partial rule refuses it, the standard abstention | `common.answer_fields` | (abstains via the partial rule) |
| `abstain` | "Not enough information" with the recorded reason | `common.abstention_fields` | |

**Who decides what.** A node that discovers there is no answer *records why*
(`abstain_reason`). The router after it only reads the state and picks the edge. So the
reason in the response always comes from the node that found it, never from a router guessing.

## 4. Graph state (`AnswerState`, a `TypedDict`)

| Group | Keys | Set by |
|---|---|---|
| Input | `document_id`, `question`, `history`, `mode` | `answer_with_graph` |
| Limits | `document`, `title`, `requested_mode`, `coverage_enabled`, `verify_enabled`, `max_attempts` | `prepare` |
| Query | `rewrite` (`None` after `classify` means "try the LLM rewrite"), `query` | `classify`, `rewrite` |
| Evidence | `retrieval`, `context`, `info`, `passages`, `coverage` | `retrieve`, `select_context`, `check_coverage` |
| Drafts | `attempts`, `draft`, `verification`, `best`, `rejected_claims`, `general_knowledge` | `generate`, `verify` |
| Outcome | `abstain_reason`, `partial_rejected`, `response` | various, `respond` / `abstain` |
| Tracing | `timings`, `steps` (node name + ms, appended by a wrapper around every node) | all |

**State vs context.** Dependencies are not in the state: the database repository, retrieval
service, LLM client, verifier and settings. They reach nodes as LangGraph's typed **runtime
context** (`AnswerContext`, passed with `ainvoke(..., context=...)`). The state is the data of
one request. Tests and the MCP server (Stage 3) can swap dependencies without touching the graph.

The graph is compiled **once** (`functools.cache`). The compiled graph holds no per-request data,
so concurrent requests share it. A test runs two requests concurrently and checks their states
don't mix.

## 5. Routing and the bounded retry

| Router | Returns |
|---|---|
| `route_after_classify` | `rewrite` if `rewrite is None`, else `retrieve` |
| `route_after_context` | `abstain` if a reason is set; `check_coverage` if coverage is on; else `generate` |
| `route_after_coverage` | `abstain` if a term is missing, else `generate` |
| `route_after_generate` | `abstain` (model refused, nothing kept) · `respond` (no verifier, or refused on the retry with a partial kept) · `verify` |
| `route_after_verify` | `abstain` (reason set) · `respond` (supported / unverified) · `generate` (attempts left) · `respond` (out of attempts, partial kept) |

**The retry can't run away**, because of two independent bounds:

1. `max_attempts = 1 + verify_max_retries`, and Settings rejects `verify_max_retries > 1`.
   `route_after_verify` returns `generate` only while `len(attempts) < max_attempts`. A test
   checks it never returns `generate` once the limit is reached.
2. `recursion_limit = 7 + 2 × max_attempts + 1` (= 12) caps the number of steps LangGraph will
   run. A test replaces the verify router with one that *always* retries: the graph stops with
   `WorkflowError` (HTTP 500 `workflow_error`) after a bounded number of LLM calls, instead of
   looping.
   *(Stage 4: in a conversation the graph adds `load_memory` and `save_turn`, and the limit is 14 for
   those requests only; without a conversation it is still 12. See phase5-stage4-memory.md §6.)*

## 6. One implementation of every content decision

`answering/common.py` holds everything about *what* an answer contains: sources and citations,
the partial rule, abstention fields, the trace, and the log line. Two orchestrators use it:

- `answering/graph.py`: **the default** (`EXPLAINIFY_ANSWER_ORCHESTRATOR=graph`).
- `answering/sequential.py`: the Stage 1 straight-line version (`=sequential`), kept as the
  **reference** for this stage's comparison.

They can only differ in which step runs next, and the tests pin that down:

- every test in `test_answer_pipeline.py` runs against **both** orchestrators;
- `test_answer_graph.py` compares the full responses (answer, sources, verification, the whole
  trace minus timings) **and the exact prompts sent to the LLM** for 14 scenarios.

`sequential.py` is planned for removal once Stage 2 is approved. After that it only adds
maintenance.

## 7. Results

All numbers below were measured on an Apple M4 (16 GB) with llama3.1 through Ollama. Raw outputs
are in `backend/evaluation/results/`: `phase5-stage2-orchestrators.json` (every response, with its
full trace), `.log`, `-compare.txt`, `phase5-stage2-overhead.txt` and
`phase5-stage2-restart-check.json`. The questions are the development set, not the locked test set.

### 7.1 Functional parity

**Deterministic (unit tests, every scenario, both orchestrators).**
- `test_answer_pipeline.py` runs all 68 of its tests under both orchestrators.
- `test_answer_graph.py` replays 19 scenarios through both with the same scripted LLM. The full
  responses must be equal: answer, citations, source metadata and scores, verification status,
  reason and counts, retries, claims, the trace, and the prompts sent to the LLM.
- Errors match too. Under both orchestrators, the six error cases raise the same exception class
  with the same message:

  | Error | HTTP status |
  |---|---|
  | document not found | 404 |
  | document not ready (two cases) | 409 |
  | LLM unavailable | 503 |
  | LLM timeout | 504 |
  | bad LLM response | 502 |

**Live (real model, one run per orchestrator, 63 requests each, 26.4 min).** llama3.1 samples at
temperature 0.1, so the two runs don't always get the same LLM text. Parity can only be judged
where they do:

| | Count |
|---|---|
| Requests where every LLM output (rewrite proposal, each draft, its cited sources) was identical | 47 / 63 |
| … of those, identical outcome (answer, pages, sources with scores, every claim verdict and entailment, retries, abstention reason, rewrite decision, partial rejection) | **47 / 47** |
| Requests where the LLM wrote something different | 16 / 63 |
| Same final status overall | 58 / 63 |

All 5 status differences are among the 16 requests where the LLM's text differed. On those, both
orchestrators correctly verified a different draft. Errors: 0 in either run.

A note on the comparison itself: its first version reported 39 false mismatches. It compared
sources by database chunk id, and each configuration uploads the documents again, so the ids
differ. It now compares the chunk's index, page, excerpt and scores.

| Live outcome (n = 63 each) | graph | sequential |
|---|---|---|
| Supported | 44 | 43 |
| Partial | 3 | 2 |
| Abstained: failed verification | 7 | 8 |
| Abstained: model abstained | 1 | 2 |
| Abstained: no relevant passages | 5 | 5 |
| Abstained: not in document | 3 | 3 |
| Unanswerable refused | 8/8 | 8/8 |
| Requests retried | 19 | 18 |
| LLM calls per question (mean) | 1.33 | 1.32 |

The quality differences (for example answerable answered: 37/43 vs 35/43) come from the 16 sampled
drafts, not from the orchestrator. One run per orchestrator cannot separate them further. The
Stage 1 three-round evaluation is the quality measurement; this run measures parity.

### 7.2 Latency

**Orchestration overhead alone** (`experiments/06_langgraph_overhead.py`). Fakes stand in for
every model, so only orchestration and pipeline code is timed. Each cell is 300 requests after 20
warm-ups, in milliseconds per request:

| Scenario | Sequential p50 | Graph p50 | Graph p95 | Overhead p50 |
|---|---|---|---|---|
| Abstain (not in document) | 0.56 | 2.33 | 2.46 | +1.77 |
| Supported first time | 0.98 | 3.70 | 4.07 | +2.72 |
| Retry, then supported | 1.69 | 5.03 | 5.36 | +3.33 |
| Follow-up + retry | 1.83 | 5.45 | 5.86 | +3.62 |

That is about 0.33 ms per node run. The diagnostics trace adds under 0.5 ms.

**Live, end to end** (63 requests each, milliseconds):

| | graph p50 / p95 | sequential p50 / p95 |
|---|---|---|
| Total, all requests | 12697 / 24531 | 12080 / 22678 |
| Answerable | 13273 / 24531 | 12536 / 25627 |
| Unanswerable (no LLM call) | 158 / 241 | 145 / 160 |
| Follow-ups | 16265 / 25339 | 13811 / 21193 |
| Generation, first draft | 9024 / 16475 | 9292 / 16717 |
| Retry cost (second draft + its verification) | 8867 / 14540 | 8377 / 13128 |
| Retrieval | 115 / 373 | 125 / 236 |
| … of which reranking | 94 / 232 | 100 / 194 |
| Verification, first draft | 137 / 409 | 135 / 522 |
| Rewrite (follow-ups only; 0 when skipped) | 0 / 2806 | 0 / 2813 |
| **Not in any stage** (total − stage work) | **26.1 / 44.3** | **11.8 / 21.2** |
| Graph only: total − Σ node time | 14.0 (p50) | — |

- **Orchestration overhead live:** about +14 ms p50 (26.1 vs 11.8 ms outside the stages). That
  matches the 14.0 ms the graph spends between its nodes. It is about 0.1% of a 12.7 s answer.
  This is more than the 2–4 ms measured with fakes. The live server shares the CPU with Ollama and
  the three local models, so each asyncio hop of the graph's scheduler waits longer. It is the
  number to quote for real use.
- **Totals:** the p50 and p95 differences are LLM variance, not orchestration. They are hundreds
  of milliseconds to seconds, against 14 ms of measured overhead. The variance is in generation
  time, in which drafts needed a retry, and in which follow-ups were rewritten. First-draft
  generation was actually faster in the graph run (9024 vs 9292 ms).

### 7.3 Restart check (`phase5-stage2-restart-check.json`)

Real `uvicorn app.main:app` on port 8011 (not the user's 8000), started 4 times in a row:

| Start | `EXPLAINIFY_ANSWER_ORCHESTRATOR` | Ran | Supported question | iPhone question | Graph steps |
|---|---|---|---|---|---|
| 1 | unset | graph | supported (page 3) | not_in_document | yes |
| 2 | graph | graph | supported | not_in_document | yes |
| 3 | sequential | sequential | supported | not_in_document | none |
| 4 | graph | graph | supported | not_in_document | yes |

The supported question was "What does error E-271 mean?". Start 1's graph steps were prepare →
classify → retrieve → select_context → check_coverage → generate → verify → respond, and for
iPhone → abstain. So the setting is read at start-up and switching works in both directions.

### 7.4 Tests

| Suite | Result |
|---|---|
| Backend (`pytest`) | 444 passed, 5 deselected (live), including 58 new graph tests and 68 pipeline tests run under both orchestrators |
| Live (`pytest -m live`) | 5 passed |
| Frontend (`npm test`) | 55 passed |
| Frontend build (`ng build`) | OK |

### 7.5 Limitations

- **Live parity is one run per orchestrator.** Sampling makes 16/63 requests incomparable. The
  47/47 result covers the comparable ones, and the deterministic tests cover every path,
  including retries, partial answers and every error.
- **The graph costs about 14 ms per request live** (2–4 ms without load). That is negligible next
  to the LLM, but not zero.
- **LangGraph adds dependencies:** langgraph, langchain-core, langsmith and others. LangSmith
  sends nothing unless `LANGSMITH_TRACING` and an API key are set, and Explainify sets neither.
- **The sequential orchestrator is a second copy of the control flow,** about 120 lines. Both share
  every content decision (`common.py`), and the equivalence tests keep them in step. Removing it is
  planned once you approve Stage 2.
- **The graph is compiled once per process,** with `functools.cache`. Changing its structure needs
  a restart, which is the same as changing any setting.

## 8. How to reproduce

```bash
cd backend && source .venv/bin/activate
pytest tests/test_answer_graph.py tests/test_answer_pipeline.py   # graph + both-orchestrator suite
pytest                                                           # everything (Ollama simulated)
pytest -m live                                                   # real Ollama + real models
python -m experiments.06_langgraph_overhead                      # orchestration cost, no model noise
python -m evaluation.answer_eval --configs phase5 phase5_sequential --json out.json   # end to end (~20 min)
```
