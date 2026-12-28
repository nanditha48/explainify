# Explainify Part 2, revised: an interactive AI-engineering learning experience

Status: **approved**, with the three corrections from review incorporated: scenario recording
consent (§8.3), sample document isolation (§9.5), and code catalogue reliability (§5.5). Nothing
beyond Milestones 1–3 (§0) is implemented yet. Branch `phase5`, written after commit `c48a18f`.

---

## 0. Audit of the current branch

### What Milestones 1–3 built, and what the redesign keeps

| Area | What exists (verified in the code) | In the redesign |
|---|---|---|
| Tracer | `backend/app/core/tracing.py`: context-variable spans, a sanitiser (`clean_meta`, `FORBIDDEN_KEY_WORDS`), an in-memory `TraceStore` (200 traces, 30 min, bound to the session hash), the opt-in `X-Explainify-Trace: 1` header and `TRACED_ROUTES` | Kept unchanged. It is the "what actually ran" layer |
| Spans | About 40 span names, each with a `code_ref` (`module:qualname`). There are 47 distinct references in `app/`, and two tests already check that each can be imported (`test_trace_api.py::test_code_references_point_at_real_code`, `test_trace_ask.py::test_every_code_reference_points_at_real_code`) | `code_ref` becomes the **join key** between what ran and what the code says |
| Model timing | `model.load`, `model.predict` and `model.encode` spans in `services/cross_encoder.py` and `services/embedding_service.py`; Ollama's own load, prompt and generation times in `llm.inference` (`llm_service._trace_metrics`) | Kept. The journeys show loading separately from working |
| Workflow | `GET /api/workflows/answer-graph`, read from `answer_graph().get_graph()` | Kept. It feeds the LangGraph visuals |
| Trace viewer | `frontend/src/app/features/under-the-hood/`: view logic (`trace-view.ts`), timeline, workflow graph (SVG), retrieval lanes, attempt cards, beginner and technical text (`stage-catalogue.ts`), formatting | **Kept and promoted**: it becomes the detail layer of the Journey (§4) |
| Entry links | `TraceRegistry` (links each response to its own trace id), `trace-interceptor.ts` (opt-in, off by default), `TraceLink` | Kept. They power "What happened behind the scenes?" |
| Navigation | Learn · Documents · Under the Hood, with Memory secondary | Playground added. Under the Hood gains its own sub-navigation |

### Code the new experience can reuse
- **Backend services:**
  - `OllamaClient` (`llm_service.py`)
  - `EmbeddingService`, `CrossEncoderReranker`, `NliModel`, `AnswerVerifier`
  - `RetrievalService`, `HybridRetriever`, `reciprocal_rank_fusion` (`retrieval/rrf.py`), `tokenize` (`retrieval/tokenizer.py`)
  - `chunk_pages` (`services/chunking.py`)
  - `answer_question` (`rag_service.py`) and the LangGraph routers `route_after_*` (`answering/graph.py`)
  - `build_server` (`mcp_server/server.py`)
  - `detect_intent` and `resolve_follow_up` (`memory/followups.py`), `profile_lines` (`memory/personalise.py`)
  - the prompt builders in `app/prompts/`
- **Frontend:**
  - the existing design tokens in `frontend/src/styles.scss` (colour, spacing, radius, type scale, dark mode)
  - `retrieval-comparison.ts` (Documents page)
  - `sample-notice.ts`, already used to label sample content honestly
- **Evidence:**
  - the `docs/phase*.md` design records, which hold the reasons behind each design decision
  - the committed Stage 6 results in `backend/training/experiments/`
  - the evaluation code in `backend/evaluation/`

### Constraints found in the audit
- The frontend depends only on Angular and rxjs; there is no animation or highlighting library. I propose to keep it that way: CSS, SVG and the Web Animations API, with code highlighted ahead of time (§5).
- Documents belong to no session: one shared list. A sample document has to be kept apart explicitly (§9.4).
- Ollama has no tokenize endpoint. The Llama 3 `tokenizer.json` exists only in a git-ignored folder (`backend/training/models/`).
- Traces hold no prompt, question, answer or passage text, on purpose. A journey shows the learner's own text from the page they are on (the browser already has it), never from the trace.
- A trace lives 30 minutes on the server.

---

## 1. Information architecture and navigation

```
Header:  Learn · Documents · Under the Hood · Playground          (Memory: secondary link)

Learn ............... ask a question (the existing explanation and quiz flow)
Documents ........... ask a document (existing)
   └─ both gain "What happened behind the scenes?" (Entry point A)

Under the Hood ...... the learning experience (Entry point B)
   ├─ Overview ........ the Architecture Explorer: a live system map plus the learning paths
   ├─ Concepts ........ 15 concepts × 3 layers (Understand · Visualise · In our code)
   ├─ Scenarios ....... 12 behaviours and failure paths
   └─ Journeys ........ this tab's recorded requests (the existing trace viewer)

Playground .......... 10 labs, each linked to its concept and back
```

| Route | Screen |
|---|---|
| `/under-the-hood` | Architecture Explorer (overview) |
| `/under-the-hood/concepts/:conceptId?layer=understand\|visualise\|code` | Concept page |
| `/under-the-hood/scenarios` and `/under-the-hood/scenarios/:scenarioId` | Scenario gallery and player |
| `/under-the-hood/journey?trace=ID` | Journey for a trace. The current `/under-the-hood?trace=ID` redirects here, so existing links keep working |
| `/playground` and `/playground/:labId` | Playground home and labs |

The Beginner/Technical switch lives in the page header, is shared by every Under the Hood and Playground screen, and is remembered (localStorage, as the current `explainify.hood.mode`).

---

## 2. Screens

The wireframes show layout, not visual design. Everything uses the existing tokens, cards and type scale.
All numbers, timings and line ranges in the wireframes are **placeholders** that show where values
go. On screen, every value comes from a trace, an API response or the generated code catalogue.

### 2.1 Home (Learn)
```
┌────────────────────────────────────────────────────────────────────┐
│  Understand anything. Your way.                                    │
│  [ What do you want to understand? ............. ] [Explain]       │
│  Ask questions about a PDF →                                       │
│                                                                    │
│  ┌──────────────────────────┐  ┌───────────────────────────────┐   │
│  │ Ask a question           │  │ See how it works               │   │
│  │ …and watch what happens  │  │ Explore the AI behind          │   │
│  │ behind the scenes.       │  │ Explainify, step by step →     │   │
│  └──────────────────────────┘  └───────────────────────────────┘   │
│  Or start with a suggestion …  (existing)                          │
└────────────────────────────────────────────────────────────────────┘
```

### 2.2 Answer with "What happened behind the scenes?" (Entry point A)
The panel opens below the explanation, quiz or document answer.
```
┌ What happened behind the scenes? ─────────────── [Beginner|Technical] ┐
│  Ran for you · 12.4 s · llama3.1                         ▶ Replay  ⏸  │
│                                                                       │
│  (You)──▶(Browser)──▶(API)──▶(Prompt)──▶(Model: llama3.1)──▶(Check)──▶(Answer)
│    ●        ●          ●        ●              ◉ 11.8 s           ●        ●
│                                                                       │
│  Selected: Model · Ollama ran llama3.1 locally                        │
│  It read 812 tokens of prompt and wrote 304 tokens in 11.8 s          │
│  (load 0.0 s, prompt 1.1 s, writing 10.7 s).                          │
│  Learn about LLMs →   Try the Prompt Lab →   See the code →           │
│                                                     Open full journey →│
└───────────────────────────────────────────────────────────────────────┘
```
- **Recording off** (the default): the panel shows a short explanation, the switch, and two actions: "Ask again with recording on", which makes a new request only when clicked, and "Watch a recorded example of this kind of request" (§6, provenance *Recorded run*).
- **Document answers:** the strip becomes the RAG journey. Dense and BM25 run on two parallel tracks, then fusion and reranking, context, generation, verification, and retry or abstention only when they happened.

### 2.3 Journey (full page)
```
┌ Journey · Document answer · Ran for you · 23.0 s ──── [Beginner|Technical] ┐
│ ┌───────── pipeline canvas (animated replay) ──────────┐ ┌ side panel ────┐ │
│ │ Question → Embed ┬→ Dense ─┐                          │ │ Reranking      │ │
│ │                  └→ BM25 ──┴→ RRF → Rerank → Context  │ │ What: …        │ │
│ │ → Generate → Verify ✗ → Generate (retry) → Verify ✓   │ │ This run: …    │ │
│ │ → Answer + citations                                  │ │ In our code:   │ │
│ │ pace: [real proportions | even steps]   speed ×        │ │  rrf.py L41–68 │ │
│ └───────────────────────────────────────────────────────┘ │ Concept → Lab →│ │
│                                                           └────────────────┘ │
│ ▸ Workflow (LangGraph path)    ▸ Retrieval lanes and rankings                │
│ ▸ Attempts and verification    ▸ Models: loading vs working   ▸ Full timeline │
└──────────────────────────────────────────────────────────────────────────────┘
```
The ▸ sections are the existing Milestone 3 components, unchanged in what they show.

### 2.4 Architecture Explorer (Under the Hood overview, Entry point B)
```
┌ How Explainify works ───────────────────────────────── [Beginner|Technical] ┐
│ System map (click any block)          overlay: [none | a journey ▾]         │
│                                                                             │
│  INTERFACE   [Angular app]──HTTP──▶ API [FastAPI · validation · tracing]     │
│  ORCHESTRATE [Explanation service]   [LangGraph answer workflow]  [MCP]      │
│  RETRIEVE    [Chunking]→[Embeddings]→[pgvector]   [BM25]   [RRF]  [Reranker] │
│  MODELS      [Ollama · llama3.1]  [MiniLM embedder]  [Cross-encoder]  [NLI]  │
│  QUALITY     [Claim verification]  [Evaluation]  [Observability]             │
│  MEMORY      [Conversation turns]  [Learner preferences]                     │
│  TRAINING    [LoRA experiment (offline, not in production)]                  │
│                                                                             │
│ Learning paths                                                               │
│  1 How an LLM answers          LLMs · Tokens · Prompts and structured output │
│  2 Teaching it your documents  Ingestion · Embeddings · BM25/dense · Hybrid  │
│                                and RRF · Reranking · RAG                     │
│  3 Keeping answers honest      Claim verification · Evaluation/observability │
│  4 The application around it   LangGraph · Memory · MCP                      │
│  5 Changing the model itself   Fine-tuning, SFT and LoRA                     │
│ Scenarios →    Your recent journeys →                                        │
└─────────────────────────────────────────────────────────────────────────────┘
```
Clicking a block opens a side panel with what it does, which concept teaches it, its code entries, and what calls it and what it calls. With a journey overlaid, a block lights up **only if** one of its spans is in that trace (§6.2).

### 2.5 Concept page (three layers)
```
┌ Reranking with a cross-encoder · Path 2, step 5 of 6 · [In Explainify] ┐
│ [ Understand ] [ Visualise ] [ In our code ]          [Beginner|Technical] │
├───────────────────────────────────────────────────────────────────────────┤
│ Understand: analogy, plain explanation, a worked example, "what it can't  │
│             do", 3 self-check questions (answers shown on demand)         │
│ Visualise:  bi-encoder vs cross-encoder diagram (Illustration);           │
│             live reorder of example passages (Ran for you, via the        │
│             Reranking Lab endpoint)                                       │
│ In our code: ┌ backend/app/services/retrieval/reranker.py · L27–44 ─────┐ │
│             │ class CrossEncoderReranker(LazyCrossEncoder): …           │ │
│             │  ① why pairs   ② shape check   ③ logits, not probabilities │ │
│             └ at commit c48a18f · blob 3f2a… · verified ────────────────┘ │
│             Inputs → outputs · Called by: RetrievalService._rerank         │
│             Calls: LazyCrossEncoder._predict · Design decisions (docs/…)   │
├───────────────────────────────────────────────────────────────────────────┤
│ Try it: Reranking Lab →   See it run: scenario "Reranking changes order" → │
│ Previous: Hybrid search and RRF          Next: RAG architecture             │
└───────────────────────────────────────────────────────────────────────────┘
```

### 2.6 Scenario player
```
┌ Scenario · Unsupported claim → retry → verified ──────────────────────────┐
│ ⚠ Simulated: the model's replies are scripted. Retrieval, verification   │
│   and the workflow ran for real on the synthetic sample document.        │
│ What you'll see: … (written before the run)                              │
│ Recording: ( ) Off  (•) Record this run   ← an explicit choice, §8.3      │
│   "Recording keeps a sanitised trace (stage names, timings, scores; no   │
│    text) in memory for 30 minutes, so the run can be replayed below."   │
│ [Run it]   (or: [Run with llama3.1 instead]: real, may behave differently)│
│ ┌ pipeline canvas (same component as the Journey) ─────────────────────┐ │
│ └──────────────────────────────────────────────────────────────────────┘ │
│ What actually happened: generated from this run's trace                  │
│ Why: explanation and links to the Claim verification concept and code    │
└───────────────────────────────────────────────────────────────────────────┘
```

### 2.7 Playground
The labs listed in §8. Each lab has the same layout:
- **Concept:** a one-paragraph recap linking to the concept page.
- **Try it:** the controls.
- **Result:** shown with its provenance badge.
- **What this means and doesn't mean.**
- **Code that ran:** a link into the code catalogue.

---

## 3. User journeys

### Journey A: ask a question and see what happened
1. A learner asks "How hot is the Sun?" on Learn.
2. With recording off, the answer appears as today. Below it: "What happened behind the scenes? Recording is off."
   - They can switch recording on and click "Ask again with recording on" (one new request, made only on click).
   - Or they can watch a recorded example of an explanation request.
3. With recording on, the panel shows the pipeline strip from this request's real trace and replays it.
   - The stations are only those whose spans exist: no retrieval, embeddings or reranking for an explanation.
   - The browser stations (submit, request sent, response received, rendered) come from real browser timings (§6.3).
4. They click "Model" in the side panel: real token counts and Ollama timings, a link to the LLM concept, the Prompt Lab, and the code entry for `OllamaClient.generate_structured`.
5. They open the full journey for the timeline, graph, attempts and model-loading details: the Milestone 3 viewer.
6. **For a document question**, the same panel shows the RAG pipeline that actually ran:
   - parallel dense and BM25 tracks
   - a reranking reorder if it happened
   - verification verdicts per attempt
   - retry or abstention only if they happened

### Journey B: learn without asking anything
1. A learner opens Under the Hood and sees the system map and five learning paths.
2. They start Path 2 at "Embeddings and vector search".
3. **Understand** (beginner): an analogy (a map of meanings), what a vector is, what similarity does and doesn't mean.
4. **Visualise:** they type two sentences and see their real 384-dimensional vectors (first values), the real cosine similarity, and a 2-D picture labelled as an illustrative projection.
5. **In our code:**
   - `EmbeddingService._encode` with line notes, e.g. "`normalize_embeddings=True`: unit length, so cosine equals the dot product"
   - the pgvector query in `DocumentsRepository.search`
   - who calls them (`DenseRetriever`, `process_document`)
   - the design decision recorded in `docs/phase3-rag.md`
6. **Try it** opens the Embeddings Lab. **See it run** opens a journey or recorded run where `retrieval.embed_query` appears.
7. **Scenarios:** "Irrelevant retrieval results" runs real retrieval on the sample document for an off-topic question and shows the real abstention (`no_relevant_passages`).

---

## 4. Architecture Explorer design

### 4.1 The system map is data, not a drawing
Generated content `system-map.json` (§5):
```ts
interface SystemComponent {
  id: string;                 // 'reranker'
  layer: 'interface' | 'api' | 'orchestration' | 'retrieval' | 'models' | 'quality' | 'memory' | 'training';
  name: string;               // 'Cross-encoder reranker'
  summary: { beginner: string; technical: string };
  codeEntries: string[];      // ids into the code catalogue
  spanNames: string[];        // the spans that prove it ran, e.g. ['retrieval.rerank']
  conceptIds: string[];
  labIds: string[];
  dependsOn: string[];        // component ids (edges on the map), verified (§5.4)
  inProduction: boolean;      // false: e.g. the LoRA experiment
}
```
**Rule:** every span name the backend can emit maps to exactly one component. A test enumerates the span names in the code (§12).

### 4.2 The 15 concepts and what each points at

The "In Explainify" column says honestly how much of the concept is our own code.

| # | Concept | In Explainify | Code entries (verified at generation) | Lab |
|---|---|---|---|---|
| 1 | LLM fundamentals and transformers | **Partly**: we call a transformer; we don't implement one. Transformer internals are labelled "general concept" | `llm_service.OllamaClient`, `core/config.py` model settings | Prompt |
| 2 | Tokens and tokenisation | **Partly**: the BM25 tokenizer is ours; MiniLM's and Llama's tokenizers come from libraries or run inside Ollama | `retrieval/tokenizer.py:tokenize`; Ollama's token counts in `_trace_metrics` | Tokenisation |
| 3 | Prompt engineering and structured outputs | Yes | `prompts/explanation_prompts.py`, `quiz_prompts.py`, `rag_prompts.py`; `generate_structured`, `_parse`; `schemas/explanation.py` | Prompt |
| 4 | Embeddings and vector search | Yes | `embedding_service.py`, `retrieval/dense_retriever.py`, `documents_repo.search`, `db/schema.sql` | Embeddings |
| 5 | Chunking and document ingestion | Yes | `document_service.py`, `pdf_service.py`, `chunking.py` | Retrieval (chunk view) |
| 6 | BM25 and dense retrieval | Yes | `retrieval/bm25_retriever.py`, `tokenizer.py`, `dense_retriever.py` | Retrieval |
| 7 | Hybrid search and RRF | Yes | `retrieval/hybrid_retriever.py`, `retrieval/rrf.py` | Retrieval |
| 8 | Cross-encoder reranking | Yes | `retrieval/reranker.py`, `cross_encoder.py`, `RetrievalService._rerank` | Reranking |
| 9 | RAG architecture | Yes | `rag_service.py`, `retrieval/context.py`, `answering/common.py`, `rag_prompts.py` | RAG |
| 10 | LangGraph and workflows | Yes | `answering/graph.py` (`AnswerState`, nodes, `route_after_*`), `answering/sequential.py` | LangGraph |
| 11 | MCP and tool integration | Yes | `mcp_server/server.py`, `mcp_server/tools.py` | MCP |
| 12 | Memory systems | Yes | `memory/service.py`, `followups.py`, `personalise.py`, `answering/rewriter.py`, `db/memory_repo.py` | Memory |
| 13 | Claim verification and hallucination prevention | Yes | `answering/verifier.py`, `claims.py`, `normalise.py`, `coverage.py` | RAG (verification view) |
| 14 | Evaluation and observability | Yes | `backend/evaluation/` (e.g. `retrieval_eval.py`, `answer_eval.py`), `core/observability.py`, `core/tracing.py` | n/a (read-only view of committed results) |
| 15 | Fine-tuning, SFT and LoRA | **Experiment only**: not in production | `backend/training/` scripts and configs, plus the committed results | Fine-tuning |

### 4.3 What each concept contains
```ts
interface Concept {
  id: string; title: string; path: 1 | 2 | 3 | 4 | 5; order: number;
  implemented: 'yes' | 'partly' | 'experiment' | 'general';
  understand: { beginner: Markdown; technical: Markdown; analogy: string;
                example: Markdown; limits: Markdown; check: Question[] };
  visualise: Visual[];        // each carries its provenance (§7)
  code: string[];             // code-catalogue ids, in reading order
  decisions: Decision[];      // { text, source: 'docs/phase4-retrieval.md#…' }, source verified
  related: { labs: string[]; scenarios: string[]; concepts: string[]; components: string[] };
}
```
- I write the explanations; you review them.
- Anything that describes code must come from the catalogue, never from free text.

---

## 5. Code snippets: discovered, verified and displayed

### 5.1 A generated catalogue, not a live file server
- **Source of truth:** hand-written manifests in `learning/` at the repo root, one TOML file per concept (Python's standard `tomllib`, so no new dependency for reading). They list:
  - code entries by **symbol**, never by line number: `backend/app/services/retrieval/rrf.py::reciprocal_rank_fusion`, or `frontend/src/app/services/trace-interceptor.ts::traceInterceptor`
  - line notes **anchored to a code fragment**: `anchor = "weight / (k + rank)"`, with beginner and technical text
  - inputs and outputs, design decisions with their `docs/` sources, and component edges
- **Generator:** `backend/learning_tools/build_catalogue.py`, a dev-time script run by hand like the existing `tests/export_trace_fixtures.py`.
  - Python symbols are located with `ast`: exact start and end lines, decorators included. TypeScript symbols are found with a small exported-declaration scanner plus brace matching; anything it can't resolve is an error.
  - It copies the exact source lines and records the path, lines, the commit, and the file's git blob hash (`git hash-object`).
  - It highlights code with **Pygments**, pinned in `requirements-dev.txt` (BSD licence, already installed transitively). The output is token-class spans, so no highlighter ships to the browser.
  - It resolves each line note's anchor to a line number and fails unless the anchor occurs exactly once in the snippet.
  - It works out **who calls this** with `ast` over `backend/app`: call sites of the name, filtered to modules that import it. These are shown as "found by static analysis".
  - Manifest edges ("A depends on B") are verified by checking that A's source refers to B.
  - Output: `frontend/src/app/features/learn/content/*.json`, one lazy-loaded file per concept plus `system-map.json`, committed.
- **Why static:** no endpoint ever reads files from disk at runtime, so there is no path-traversal risk. The browser receives only reviewed, generated content.

### 5.2 What a code entry looks like
```ts
interface CodeEntry {
  id: string; language: 'python' | 'typescript' | 'sql' | 'toml';
  file: string;               // repo-relative, e.g. 'backend/app/services/retrieval/rrf.py'
  symbol: string;             // 'reciprocal_rank_fusion'
  startLine: number; endLine: number;
  commit: string; blobSha: string;
  tokens: [cls: string, text: string][];          // Pygments output
  notes: { line: number; anchor: string; beginner: string; technical: string }[];
  inputs: string; outputs: string;
  calledBy: { entryOrSymbol: string; file: string; line: number; how: 'static' | 'manifest' }[];
  calls: string[];
  codeRefs: string[];         // the trace code_refs this entry covers: the join to executed spans
}
```

### 5.3 How the display stays honest
- The code panel always shows file, lines, the source commit, the blob hash and "verified" (§5.5).
- With "In our code" open on a journey, a station's `code_ref` (for example `app.services.retrieval.reranker:CrossEncoderReranker.score`) opens the matching entry. That entry is the code that ran.
- A station with no catalogue entry says "no walkthrough yet". It never shows a guess.

### 5.4 Drift and safety checks (backend tests)
These run in the normal backend suite. They are separate from the generator's own checks, which come first (§5.5).
- **Drift:**
  - Regenerating the catalogue must reproduce the committed JSON. Any code change that moves or edits a catalogued symbol fails the suite until the catalogue is regenerated and the notes re-checked.
  - Every `code_ref` in `app/` either maps to a catalogue entry or is listed in an explicit "not yet explained" list, so coverage is visible.
- **Secrets:** each snippet is scanned for credential patterns (`://user:pass@`, `password`, `secret`, token-like strings). `core/config.py`'s default `database_url` line is excluded.
- **Allowed files:** snippets only from `backend/app/`, `backend/evaluation/`, `backend/training/scripts/`, `frontend/src/app/` and `backend/app/db/schema.sql`. Never `.env*` or anything git-ignored.

### 5.5 Generator reliability: fail loudly, never publish partial output
**The generator is all-or-nothing.** It builds the whole catalogue in memory, validates it, and only then writes the output files, atomically: written to a temporary directory and moved into place. Any error leaves the previously committed catalogue untouched.

**It stops with a non-zero exit and a precise message** (manifest file, entry id, and what is wrong) when:
- **A source file is a problem:**
  - it doesn't exist
  - it's outside the allowed directories
  - it's git-ignored or untracked
  - it differs from `HEAD` (uncommitted changes)
- **A symbol is a problem:**
  - it can't be found
  - it's ambiguous (found more than once)
  - its extracted lines don't parse back (for Python, the snippet must `ast.parse`)
- **An anchor is a problem:**
  - it's missing
  - it occurs more than once in its snippet
  - a note points outside its snippet
- **A reference is a problem:** a `docs/` design-decision source or heading doesn't exist, or a declared "A depends on B" edge can't be verified in A's source.
- **A snippet fails the secret scan.**

**Before anything is published, the catalogue is verified against the actual repository:**
- Each entry's commit is the current `HEAD`, and its blob hash equals `git hash-object` of the file at that commit. Snippets therefore come from committed code, never from a working copy.
- Each snippet is re-read from `git show HEAD:<file>` and compared byte for byte with the extracted text.
- `--check` mode regenerates the catalogue and diffs it against the committed output without writing anything. The backend test suite runs it, so drift fails the suite (§5.4).

**The code viewer** shows the source commit and the blob hash on every snippet, next to the file path and line range. For example: `backend/app/services/retrieval/rrf.py · lines 41–68 · commit c48a18f · blob 3f2a91c`. Hovering or focusing shows the full hashes.

**Tests of the generator itself**, with fixture repositories built in a temporary directory:
- a missing file, a missing or duplicated symbol, and a missing or duplicated anchor each produce the documented error and write no output
- a file with uncommitted changes is refused
- a blob-hash mismatch is reported
- a successful run is byte-for-byte reproducible

---

## 6. How traces power the journeys

### 6.1 From spans to stations
A pure function `journey(trace, browserTimings?)` sits next to `trace-view.ts`, which it builds on.
```ts
interface Journey {
  traceId: string; operation: 'explain' | 'quiz' | 'ask' | 'search' | 'mcp_tool' | `playground.${string}` | `scenario.${string}`;
  provenance: Provenance;     // live | recorded | scripted (§7)
  totalMs: number;
  browser: { sentAtMs: number; receivedAtMs: number; renderedAtMs: number | null } | null;
  stations: Station[];        // only from spans that exist
  tracks: string[][];         // parallel groups, from overlapping span times (dense ∥ bm25)
  edges: [from: string, to: string, kind: 'flow' | 'retry' | 'route'][];
}
interface Station {
  id: string; componentId: string; spanIds: string[];
  startMs: number; endMs: number; status: 'ok' | 'error';
  run: number;                // 2 for a retry: repeated attempts are separate stations
  facts: Fact[];              // real values only: tokens, scores, counts, models, loaded or not
  codeRefs: string[];
}
```
- A station exists **only** if its span exists. A span the mapping doesn't recognise becomes a plain "other step" station with its real name, never dropped and never renamed.
- Order, parallel tracks, retries and abstention come from the spans' times and structure (`graph.route` marks, `llm.attempt`, `answer.generate` and `answer.verify` runs), as `graphRun` and `answerAttempts` already compute.

### 6.2 System map overlay
A component lights up when `component.spanNames ∩ trace span names ≠ ∅`, so "explanation passes through retrieval" cannot appear. The same test ships with the mapping table.

### 6.3 Browser stations: real, and they stay in the browser
- The trace interceptor already wraps traced requests. It adds `performance.now()` at send and at receive, and the page marks when the result rendered.
- These timings are kept with the `TraceRegistry` entry and are never sent to the server.
- Shown as "Browser and network: everything outside the server", calculated as client total minus the trace's server total.

### 6.4 Replay, without lying about time
- **Pace: real proportions** (default). One replay clock maps linearly to real time, and the scale is shown ("1 s here = 4.2 s real"). Parallel spans animate together because they really overlapped.
- **Pace: even steps.** Every station gets the same time on screen. Labelled "Even pace: real durations in the labels".
- `prefers-reduced-motion` gets no movement: the lit end state plus a step-through button.
- Moving "data packets" use CSS `offset-path` and transforms on SVG paths. No animation library.

### 6.5 After the 30-minute expiry
I propose to keep a copy of each **sanitised** trace this tab opened in `sessionStorage`. It's the same data the server returned, it's per tab, and it's capped at 20, like the recent list. Journeys then outlive the server TTL within the tab. That needs your decision (§15). Without it, an expired journey says "This trace has expired" and offers recorded examples.

---

## 7. Real execution vs. simulation: provenance

Every block on every learning screen carries exactly one provenance badge. It's a required component input, so a block can't render without one.

| Badge | Meaning | Example |
|---|---|---|
| **In the code** | Static fact about the repository, from the generated catalogue | A code snippet, a "called by" list, the graph's nodes and edges |
| **Ran for you** | Your own request or lab run; values from its trace or response | Your journey; your embeddings similarity |
| **Recorded run** | A real run captured earlier with real models, committed with date, commit, models and machine notes | "Watch a recorded example" |
| **Simulated** | Real Explainify code ran, but some input was scripted. The badge names which parts | Scenario "Invalid structured output": the model reply is scripted; parsing, validation and the retry are real |
| **Illustration** | Hand-made teaching visual with no measured data | Transformer attention diagram; the 2-D projection of embeddings, which is a real PCA of real vectors but still a projection |

- **Recorded runs** are produced by a script, like `export_trace_fixtures.py` but with real Ollama and real models, as in the Milestone 2 and 3 live runs. They run on the sample document with synthetic questions only, never personal data.
- **Simulated values are never shown as model output:**
  - Spans from a scripted model carry `scripted: true`.
  - The station reads "Scripted reply (not a model)".
  - The page shows no token counts or Ollama timings for it, because none exist.

---

## 8. Scenarios and the Playground

### 8.1 Scenarios (12)
Each scenario runs real code wherever possible. It stores *what we expect to happen* as text written before the run, and shows *what actually happened* from the run's trace. If the two differ, the page says so.

| Scenario | How it runs | Provenance |
|---|---|---|
| General knowledge question | Real `/api/explain` with your recording on, or a recorded run | Ran for you / Recorded |
| Document question | Real `/ask` on the sample document | Ran for you / Recorded |
| Follow-up needing context | Real `/ask` with client `history` (stored nowhere). The rewriter is scripted, or real with llama3.1 if you choose | Simulated / Ran for you |
| Irrelevant retrieval results | Real retrieval, off-topic question, real `no_relevant_passages` abstention. No model call | Ran for you |
| Poor initial ranking | Real hybrid ranking on a sample-document passage written to over-match keywords | Ran for you |
| Reranking changes order | Real cross-encoder on the same candidates; shows `order_before` vs. after. If the real model doesn't reorder, it says so | Ran for you |
| Unsupported generated claim | Scripted answer with one made-up claim; **real** NLI verifier verdicts and scores | Simulated |
| Verification failure → retry | Scripted first and second replies; real verification, routing and retry | Simulated |
| Abstention | Real coverage abstention, or a scripted "not supported" draft | Ran for you / Simulated |
| Invalid structured output | Scripted malformed JSON; real `response.parsing` / `output.validation` failure and real retry | Simulated |
| Model unavailable | The real `OllamaClient` pointed at a local port nothing listens on: the real `llm_unavailable` error path | Simulated (fault injected) |
| Model too slow (timeout) | The real client with a 1 ms read timeout against real Ollama: the real `llm_timeout` path | Simulated (fault injected) |

### 8.3 Scenario recording and consent
Scenarios follow the same opt-in rule as everything else. Recording is never switched on silently.
- **Before each run**, the player shows a recording choice with a one-sentence explanation of what is kept: a sanitised trace (stage names, timings, scores, counts, error codes; no text), in memory, for 30 minutes, readable only from this browser session.
  - The choice starts as the learner's global recording setting.
  - Changing it here applies **to this run only**; it doesn't change the global setting.
- **Recording on:** the browser sends `X-Explainify-Trace: 1` with the run, exactly as for any other request. The player then replays the run's trace on the pipeline canvas.
- **Recording off:**
  - The browser sends no header, so the server creates no trace.
  - The run still executes, and the player shows only what the response itself contains: the outcome, the answer or error, verification status and retries.
  - The player says plainly that the step-by-step replay needs recording.
  - Nothing is replayed from another source in its place.
- **The server never forces tracing for scenarios:**
  - `/api/scenarios/{id}/run` is traced only with the header, like every other traced route.
  - A test checks that a run without the header creates no trace and returns no trace id.

**Scripted model.** `ScriptedOllama(OllamaClient)` overrides **only** `_chat_json`, returning the scenario's scripted raw strings. Retry, parsing, validation, the graph, the verifier and the tracing are the real production code. Its spans carry `scripted=true` and the model name `scripted`.

### 8.2 Playground labs: the bridge back to concepts

| Lab | Runs | Concept(s) |
|---|---|---|
| Prompt | `OllamaClient.chat_text` (new); allowlisted models; 1B models labelled experimental and picked by hand | 1, 3 |
| Tokenisation | BM25 `tokenize`; MiniLM WordPiece; the local Llama 3 tokenizer only when checked against Ollama's own count | 2 |
| Embeddings | `EmbeddingService`: real vectors and cosine; PCA labelled as an illustration | 4 |
| Retrieval | Existing `/search` plus a fusion breakdown from `reciprocal_rank_fusion`'s own output; reuses `retrieval-comparison.ts` | 5, 6, 7 |
| Reranking | `CrossEncoderReranker.score` vs. bi-encoder cosine | 8 |
| RAG | Real `answer_question`, plus an optional labelled "no document" answer | 9, 13 |
| LangGraph | Real `route_after_*` on state you set, plus the real graph | 10 |
| MCP | In-process `build_server`: real tools, schemas and one controlled call (conversation arguments refused) | 11 |
| Memory | `detect_intent`, `resolve_follow_up`, `profile_lines` on **synthetic** turns and preferences; nothing saved | 12 |
| Fine-tuning | Committed Stage 6 results with file hashes; negative and mixed results stated plainly | 15 |

Every lab result links to "See this concept" and "Code that ran". Every concept links to its lab.

---

## 9. Backend and frontend architecture

### 9.1 Backend: new modules (all additive)
```
backend/app/api/routes/playground.py     labs (contracts in §10)
backend/app/api/routes/scenarios.py      scenario list and run
backend/app/schemas/playground.py, scenarios.py
backend/app/services/playground/         one module per lab, limits.py (concurrency), sample.py
backend/app/services/scenarios/          catalogue.py (definitions), scripted.py (ScriptedOllama), runner.py
backend/app/services/sample/             the synthetic sample document text and its ingestion
backend/learning_tools/build_catalogue.py   dev-time generator (not part of the app)
learning/                                concept manifests (TOML) and content (Markdown)
```

### 9.2 Backend: small changes to existing files
- `llm_service.py`: add `chat_text()`. The existing methods are untouched.
- `config.py`: add `playground_*` and `scenario_*` settings. No production setting changes.
- `tracing.py`: add the new routes to `TRACED_ROUTES`.
- `main.py`: include the routers; create the limiter; count production LLM requests in flight.
- `errors.py`: the new error classes.
- `documents_repo.py`: keep the sample out of `list_all`; add sample create and delete.
- `schema.sql`: one additive column, depending on decision 1 (§15).

### 9.3 Frontend
```
features/learn/            (new) explorer, concept page, scenario player, provenance, code panel
   content/                generated JSON (lazy-loaded per concept)
   pipeline-canvas/        the animated journey component (used by Journey, Scenario, Ask panel)
features/under-the-hood/   (existing) the trace viewer, now the Journey's detail layer
features/playground/       (new) lab pages
shared/components/behind-the-scenes/   the inline panel for Learn and Documents
```
- Every route is lazy-loaded.
- Signals and standalone components, as today.
- No new runtime dependency.

### 9.4 Isolation (unchanged from the Milestone 4 plan, extended to scenarios)
- **Settings:** never changed at runtime.
- **Models:** each run builds its own client. `llama3.1` stays the default; the 1B models run only when named in the request.
- **Memory:** no lab or scenario reads the session or writes memory.
- **Documents:** scenarios use the **sample document only**. Labs read user documents only when the learner picks one. The sample never appears in `/api/documents`, the Documents page, or MCP's document choice.
- **Scripted client:** `ScriptedOllama` is constructed only inside `services/scenarios/`. A test checks that the production dependencies never return it.

### 9.5 Sample document isolation (decision 1, as approved)
**Schema.** These additive, repeatable statements go in `backend/app/db/schema.sql`, which is applied at every start like the rest of the schema:
```sql
ALTER TABLE documents ADD COLUMN IF NOT EXISTS is_sample BOOLEAN NOT NULL DEFAULT false;
-- At most one sample document, enforced by the database rather than by application code.
CREATE UNIQUE INDEX IF NOT EXISTS documents_single_sample_idx ON documents (is_sample) WHERE is_sample;
```
- `ADD COLUMN … DEFAULT false` gives every existing row `false`. No row is rewritten by hand, and no existing column changes.
- Creating the sample is idempotent. `INSERT … ON CONFLICT DO NOTHING` against the unique index, then select the row.

**Where the sample is excluded.** Every normal listing filters `WHERE NOT is_sample`:
- `DocumentsRepository.list_all`, which serves `GET /api/documents`, the Documents page and MCP's `_only_ready_document` choice.
- MCP `ask_document` with an explicit id refuses the sample with the same "not found" error a missing document gets. The sample is only reachable through the Playground and scenario routes.

**Deleting the sample.** `DELETE /api/playground/sample` runs `DELETE FROM documents WHERE is_sample RETURNING id`. Its chunks go through the existing `ON DELETE CASCADE`, and the sample's BM25 cache entry is evicted. No statement can match a user document.

**Tests**, run against the Docker test database on port 5433:
- **Migration on an existing database:** create the pre-change schema with user documents and chunks, then apply the new `schema.sql`. Existing rows read `is_sample = false`, their chunks and vectors are unchanged, and applying the schema a second time is a no-op.
- **Single sample:** a second create returns the same row. A direct second `INSERT … is_sample = true` fails on the unique index.
- **Listings:** `GET /api/documents` and MCP document selection never include the sample, with and without user documents present. MCP `ask_document` with the sample's id gets "not found".
- **Deletion:** removing the sample deletes exactly one document row and only its chunks. Every user document's row and chunk count is unchanged, compared before and after.
- **Upload path:** a normal PDF upload always stores `is_sample = false`.

---

## 10. API contracts

**Existing endpoints, unchanged:**
- `GET /api/traces/{id}`
- `GET /api/workflows/answer-graph`
- `POST /api/documents/{id}/search`, `POST /api/documents/{id}/ask`

**New endpoints.** All are JSON in camelCase, as the API is today. Errors keep the `{error: {code, message}}` shape.

| Endpoint | Request | Response |
|---|---|---|
| `GET /api/scenarios` | – | `[{id, title, kind, provenance, scripted: string[], expectation, needsModel}]` |
| `POST /api/scenarios/{id}/run` | `{model: 'scripted' \| 'llama3.1'}` (only where offered) | `{scenarioId, provenance, scripted[], outcome: 'ok' \| 'abstained' \| 'error', response \| error, matchedExpectation: bool}`. Traced **only** when the request carries `X-Explainify-Trace: 1` (the learner's explicit choice, §8.3); the trace id then comes back in the usual `X-Explainify-Trace-Id` header. Synthetic inputs only |
| `GET/POST/DELETE /api/playground/sample` | – | The sample's status; create it (idempotent); remove it |
| `GET /api/playground/documents` | – | Ready documents to pick from, each labelled `source: 'yours' \| 'sample'` |
| Lab endpoints | as in the Milestone 4 plan: `models`, `prompt/templates`, `prompt`, `tokenize`, `tokenize/verify`, `embeddings`, `rerank`, `retrieval/fusion`, `rag/compare`, `graph/state`, `graph/route`, `mcp/tools`, `mcp/call`, `memory/resolve`, `finetuning` | Real values only. Input limits as in that plan (e.g. prompts ≤ 4,000 characters, `max_tokens` ≤ 512, 2–8 sentences, 2–20 passages) |

The frontend data models are `Journey` and `Station` (§6.1), `SystemComponent` (§4.1), `Concept` (§4.3), `CodeEntry` (§5.2), and `Provenance = 'code' | 'live' | 'recorded' | 'simulated' | 'illustration'`.

---

## 11. Milestones

Milestones 1–3 are done. Each milestone below is one review and one commit. The previous Milestone 4 plan (Playground backend) becomes M8 with its content unchanged.

| M | Delivers | Depends on | Verified by |
|---|---|---|---|
| **4. Journeys: "What happened behind the scenes?"** | `journey()` mapping; the pipeline canvas with replay (both paces, reduced motion); browser timings; the inline panel on Learn, quiz and Documents (including the recording-off state); the Journey page (canvas + side panel + existing viewer sections); redirect from the old URL | M1–3 | Unit tests: stations only from existing spans; unknown spans shown as-is; parallel tracks from real overlap; retry and abstention runs. The explain journey contains no retrieval station. A real browser run: explanation vs. document answer show different paths; recording off shows no journey |
| **5. Code catalogue and Architecture Explorer** | Manifest format; the all-or-nothing generator (ast, the TypeScript scanner, Pygments, anchors, callers, repository verification, `--check`; §5.5); the code viewer showing commit and blob hash; the system map with its span-name mapping; the Explorer page with the journey overlay; the code panel and provenance component; concept pages for **Path 2** (6 concepts, the most code-backed) | M4 (canvas, overlay) | Drift test; every symbol and anchor resolves; every backend span name maps to one component; secret scan; allowed-files check; frontend tests that a component lights only for its spans; your review of the Path 2 content |
| **6. All 15 concepts** | Paths 1, 3, 4 and 5 content; self-check questions; prev/next path navigation; "general concept" labels where §4.2 says so | M5 | The same catalogue tests; content checks (all three layers present, beginner and technical text present, provenance on every visual, decision sources exist); your review |
| **7. Sample document, scenario runner, limiter** | The `is_sample` column and index (§9.5); a synthetic sample ingested through real `chunk_pages` and `embed_documents`; isolation; `ScriptedOllama`; fault injection; the 12 scenario definitions; the runner with opt-in tracing only (§8.3); the shared playground/scenario limiter (production first) | M1–2 | The §9.5 migration and isolation tests against an existing database; a scenario run without the header creates no trace; scripted spans are flagged; production dependencies never return the scripted client; each scenario's trace, when recorded, really contains the expected stages; limiter and timeout tests. A live-model test (deselected by default) checks the reranking and poor-ranking scenarios with real models |
| **8. Playground backend** | The lab endpoints, as in the Milestone 4 plan | M7 (sample, limiter) | The test list from that plan (real-value checks against the underlying functions, isolation, limits, tracing, leak tests) |
| **9. Scenarios UI** | Gallery and player on the pipeline canvas; expected vs. actual | M4, M7 | Component tests per scenario using exported real scenario traces; a browser run of all 12 |
| **10. Playground UI, labs A–E** | Prompt, Tokenisation, Embeddings, Retrieval, Reranking; links to concepts both ways | M5, M8 | Component tests with fake APIs; a browser run with real models |
| **11. Playground UI, labs F–J** | RAG, LangGraph, MCP, Memory, Fine-tuning | M6, M8 | Same; the Fine-tuning lab states the negative and mixed results with numbers from the committed files |
| **12. Polish and final checks** | Accessibility (keyboard paths on the canvas and map, labels), mobile layouts, a performance pass, README and docs, a full live end-to-end run | all | Full suites, build budget, an axe-style audit by hand, the live script, a final review |

If you want Playground experimenting earlier, M7 and M8 can move ahead of M5 and M6. The trade-off is that the labs would then ship without their concept pages for a while.

---

## 12. Testing and acceptance criteria

### Throughout Part 2
- The existing suites keep passing unchanged: currently 903 backend and 130 frontend tests.
- The production build succeeds, within a per-route chunk budget (proposed: no Under the Hood route over 150 kB).
- **What is shown is what ran:** a station or lit component never appears without its span. A test runs on every recorded and scripted trace fixture.
- **Nothing is invented:** every number shown traces back to a field of a trace, API response or committed file. Frontend tests feed fixtures and check that values pass through unchanged; there are no hard-coded numbers in learning components outside illustrations (a check flags numeric literals in template text).
- **References:** every file path, symbol and line shown comes from the generated catalogue, which the drift test keeps in step with the code.
- **Provenance:** every learning block renders with exactly one provenance badge. Simulated runs name the scripted parts.
- **Privacy:** recording stays off by default; traces are sanitised and session-bound, with the 30-minute and 200-trace limits; leak tests cover the new routes. Browser timings never leave the browser.

### Acceptance per entry point
- **Ask a Question:** a real explanation shows browser → API → prompt → model → validation → answer and nothing else. A real document answer shows its real retrieval branches, verification and (when it happened) a retry or abstention. Both are checked by a live run and screenshots.
- **Under the Hood:**
  - All 15 concepts have three layers in both modes.
  - Each code entry opens with file, lines and commit.
  - Every concept links to a lab; every lab links back.
  - All 12 scenarios run and report expected vs. actual.

---

## 13. Privacy, security and performance
- **Privacy:**
  - Tracing stays opt-in.
  - Journeys show your own text from the page, never from the trace.
  - Recorded runs and scenarios use synthetic data only.
  - The sample document is labelled synthetic everywhere and never mixed into your documents.
  - The memory lab is synthetic only.
- **Security:**
  - No endpoint reads source files at runtime; the code catalogue is generated and secret-scanned.
  - Model names, tools, routers and scenario ids are allowlists or enums.
  - Inputs have Pydantic limits and `extra="forbid"`.
  - The app stays localhost-only; CORS is unchanged.
  - Trace ids are still not authentication.
- **Resources:**
  - Playground and scenario model calls share one limiter: one LLM call at a time, CPU model work at most 2 at a time, and production first.
  - Experimental models use a short `keep_alive`.
  - Timeouts are separate from production settings.
- **Front-end performance:**
  - Concept content is lazy-loaded per concept.
  - Animation uses transforms and opacity only.
  - The canvas draws at most about 40 stations; the full timeline stays in the detail layer.

## 14. Risks, constraints and trade-offs
- **Content volume is the biggest cost.** It's 15 concepts × 3 layers × 2 modes, and accuracy matters more than breadth. That's why M5 ships one path for review before M6 writes the rest.
- **Keeping the catalogue in step.** The drift test makes any change to a catalogued function a two-step change: edit the code, then regenerate and re-check the notes. That's the price of never showing stale code.
- **Real models are non-deterministic.** "Reranking changes order" and "Poor initial ranking" depend on the real models and the sample text. Such a scenario reports what actually happened, and the deselected live test warns us if the sample stops demonstrating the effect.
- **Scripted scenarios teach real behaviour with unreal inputs.** The labelling has to be impossible to miss. That's why the Simulated badge names the scripted parts, and scripted stations show no model metrics.
- **The 30-minute server TTL** limits revisiting journeys. The sessionStorage copy (decision 4) fixes this within the tab at no privacy cost beyond what the tab already received.
- **No highlighter or animation library:** less polish for free, but no new dependencies, a smaller bundle, and full control over honesty labels.
- **Static caller analysis** misses calls made through dependency injection (FastAPI `Depends`, the services container). The panel says "found by static analysis", and the manifest can add verified edges.
- **Ollama contention:** playground, scenario and production calls share one local Ollama. The limiter and "production first" bound the impact but can make the Playground say "busy".

## 15. Decisions (approved)
1. **Sample document:** the additive `documents.is_sample` column with a single-sample unique index (§9.5).
2. **Playground and scenarios yield to production:** they refuse while a production LLM request is running.
3. **Llama 3 token counts:** shown only after a check against Ollama's own count.
4. **Sanitised traces in `sessionStorage`:** journeys outlive the 30-minute server TTL within the tab.
5. **Scenarios with the real model:** "Run with llama3.1 instead" is offered where meaningful.
6. **Milestone order:** as in §11.

Review corrections incorporated: scenario recording consent (§8.3), sample isolation and its tests (§9.5), and catalogue reliability (§5.5).
