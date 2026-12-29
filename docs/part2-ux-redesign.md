# Part 2: product UX redesign (approved plan)

Approved on 2026-12-29, after Milestone 6. This plan changes §1 (information architecture) of
`docs/part2-redesign-spec.md`; Milestones 7–12 are otherwise unchanged and come after it.

## Why

Explainify exposed its features side by side, so a first-time visitor couldn't tell what it is for,
where to start or what to do next. The product is **learning**: you ask about a topic and get it
explained your way. Everything else should support that.

## Decisions

| | Decision |
|---|---|
| Navigation | **Learn** (primary, highlighted on `/` and `/explain`) · Documents · **How AI works** · Under the Hood, with **Memory** as a quiet setting on the right. On phones: brand, Learn and a Menu sheet |
| A. Name | The AI-learning section is called **How AI works**, with three tabs: Start here, Paths, Playground |
| B. Path order | The spec's order stays: Trust (Path 3) comes before The application around it (Path 4) |
| C. Playground | Built now as a hub of the existing M6 experiments, with their provenance labels unchanged. The labs that run on the real models (M8, M10–11) slot into the same pages later |
| D. Prerequisites | A `builds_on` list per concept, shown as guidance and never as a lock. Memory and MCP build only on LLM fundamentals (see below) |
| Progress | Two states, kept only in this browser (localStorage): **explored** (opened) and **understood** (the learner says so in step 6). Never a lock, no account, a Clear control |
| Concept pages | Six short, visual steps: Why · Understand · See it · Try it · In Explainify · What next. Each step aims at about one screen, with the visual or experiment first |
| Deferred | A first-visit onboarding or welcome tour |

### Prerequisites (`builds_on`)

| Concept | Builds on |
|---|---|
| llm-fundamentals | – |
| tokens | llm-fundamentals |
| prompts-structured-output | llm-fundamentals |
| chunking-ingestion | tokens |
| embeddings | tokens |
| bm25-dense | tokens, embeddings |
| hybrid-rrf | bm25-dense |
| reranking | hybrid-rrf |
| rag | prompts-structured-output, chunking-ingestion, reranking |
| claim-verification | rag |
| evaluation-observability | rag |
| langgraph | rag, claim-verification |
| memory | llm-fundamentals |
| mcp | llm-fundamentals |
| fine-tuning | llm-fundamentals, evaluation-observability |

Memory's idea is that a model forgets between calls; MCP's is that a model can use tools. Neither
needs RAG or structured output to make sense.

## Increments

Each one is a commit on `phase5` (never pushed), with tests, the build and browser screenshots at
1440, 1280, 1024, 768, 390 and 360px, and a review stop.

1. **U1: Learn first.** The header, the Learn home page, "What next?" on the result page, and the
   bridge from an AI topic to the concept that teaches it (a fixed `aliases` list per concept, matched
   as whole words: no model call).
2. **U2: How AI works.** Start here, the path map with prerequisites, explored/understood progress,
   the move of concepts to `/how-ai-works/:conceptId` with redirects from `/under-the-hood/concepts/*`.
3. **U3: Concept pages.** The six steps, Continue buttons, "What next", "Find it on the map".
4. **U4: Playground and connections.** `/playground` and `/playground/:id` from the M6 labs; links
   between lessons, the Playground, the explorer and Documents.

## U2 as built

- **Addresses.** `/how-ai-works` (Start here), `/how-ai-works/paths` (the path map, `#path-N` for
  one path) and `/how-ai-works/:conceptId` (a concept, still with `?layer=`). The old
  `/under-the-hood/concepts` and `/under-the-hood/concepts/:id` addresses redirect there and keep
  their query and fragment. `build_catalogue` refuses a concept id of `paths` or `playground`, so a
  concept can never hide a page.
- **Prerequisites.** `builds_on` in each `learning/concepts/*.toml`. The generator checks that every
  entry is another concept, appears once and comes earlier in the reading order (so there is never a
  cycle), and writes it as `buildsOn` in the system map's concept summaries only.
- **Progress.** `explainify.learn.progress` in localStorage, `{v: 1, explored: [...], understood:
  [...]}`. Opening a concept explores it; only the learner's "I understand this" marks it
  understood, and it can be taken back. Anything malformed is ignored, and progress lasts for the
  tab when storage is blocked. It is never sent to the server.
- **Up next.** The first idea in reading order that isn't understood and whose prerequisites all
  are. It is a suggestion: every concept stays a plain link.
- **Navigation.** How AI works opens Start here. Under the Hood keeps only its own tabs (the map,
  Request journeys); its links to concepts now lead to How AI works. The Playground tab arrives with
  U4.

## Unchanged

Explanation generation, styles, follow-ups, quizzes, documents, memory behaviour, the M5 explorer,
overlays, Request journeys, the recorded-request picker, the code catalogue, the M6 labs, the backend,
prompts, model configuration, retrieval, RAG, LangGraph, MCP, and tracing (off by default, with its
privacy, session binding, sanitisation and expiry).
