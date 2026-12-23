# Explainify backend

FastAPI service that turns `{topic, style}` into a structured explanation and quiz, and answers
questions about uploaded PDFs (RAG), using a local LLM through Ollama, local embeddings and
PostgreSQL + pgvector. Setup, API reference and troubleshooting are in the [main README](../README.md);
concepts and measurements are in [docs/phase3-rag.md](../docs/phase3-rag.md) and
[docs/phase4-retrieval.md](../docs/phase4-retrieval.md).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000     # docs at http://localhost:8000/docs
pytest                                        # fast tests (Ollama simulated)
pytest -m live                                # against the real Ollama model
python -m evaluation.retrieval_eval           # every retrieval mode: P@K, R@K, MRR, nDCG, latency
```

## Layout

```
app/
├── main.py                    app factory, startup checks, CORS, error → JSON handlers
├── core/
│   ├── config.py              settings from EXPLAINIFY_* env vars / .env
│   └── errors.py              AppError + typed errors (status code + code + safe message)
├── db/
│   ├── schema.sql             pgvector extension, documents, document_chunks (vector(384))
│   ├── database.py            async pool, lazy schema setup, dimension check, 503 when down
│   └── documents_repo.py      all SQL (parameterised): CRUD, save chunks, cosine search, list chunks
├── api/
│   ├── deps.py                builds the OllamaClient and RetrievalService per request (tests override them)
│   └── routes/                explain.py, quiz.py, health.py, documents.py: thin HTTP layer
├── schemas/
│   ├── common.py              camelCase base model, error body
│   ├── explanation.py         ExplainRequest, ExplanationDraft (LLM), Explanation (API)
│   ├── quiz.py                QuizRequest, QuizDraft (LLM), Quiz (API)
│   └── documents.py           DocumentOut, AskRequest, RagAnswerDraft (LLM), AskResponse, Search*
├── prompts/
│   ├── explanation_prompts.py system prompt, one StyleGuide per style, user template
│   ├── quiz_prompts.py        grounded, low-temperature quiz prompt
│   └── rag_prompts.py         grounding rules, numbered + datamarked sources
└── services/
    ├── llm_service.py         Ollama client: timeouts, typed errors, schema-constrained JSON, retry
    ├── explanation_service.py prompt → LLM → response; quiz answer shuffling
    ├── pdf_service.py         streamed upload, PDF checks, page-by-page text extraction
    ├── chunking.py            fixed-size chunks with overlap, per page
    ├── embedding_service.py   Sentence Transformers, batched, normalised
    ├── document_service.py    upload → background extract/chunk/embed/store
    ├── rag_service.py         retrieve → select context → prompt → answer with sources; compare modes
    └── retrieval/             Phase 4
        ├── types.py           RetrievalMode, Candidate (per-method scores + ranks), RetrievalResult
        ├── tokenizer.py       one tokenizer for chunks and questions (codes split, stemmed)
        ├── bm25_retriever.py  Lucene-IDF BM25, per-document index, LRU cache
        ├── dense_retriever.py adapter over the Phase 3 pgvector search
        ├── rrf.py             Reciprocal Rank Fusion (by hand) + min-max score fusion
        ├── hybrid_retriever.py both retrievers concurrently, merge, fuse
        ├── reranker.py        local cross-encoder, lazy, batched, typed failures
        ├── retrieval_service.py mode selection, reranking + fallback, per-signal relevance
        └── context.py         relevant only, no near-duplicates, size budget
experiments/                   01 embeddings, 02 chunking, 03 BM25 by hand, 04 RRF + rerankers (learning only)
evaluation/                    dataset.py (2 documents, 43 labelled + 8 unanswerable questions), metrics.py,
                               retrieval_eval.py, results/ (JSON reports)
tests/                         unit, API, pgvector integration, live Ollama
```

## Design notes

- **Two schemas per endpoint.** `*Draft` is what the model writes (and its JSON Schema is sent to
  Ollama as `format`); the API model adds fields the server already knows (topic, style, model).
  The model never gets a chance to get those wrong.
- **Errors are typed.** `llm_service` raises `LLMUnavailableError` (503), `ModelNotFoundError` (503),
  `LLMTimeoutError` (504) or `LLMResponseError` (502); one handler in `main.py` turns them into
  `{"error": {"code", "message"}}`. Only malformed output is retried; retrying a dead connection
  would just fail again, more slowly.
- **Prompts are data.** Each style is a `StyleGuide` (voice, rules, temperature). Tuning a style
  never touches routes or services.
- **Retrieval scores never mix.** Each retrieval method keeps its own score (cosine, BM25, RRF,
  cross-encoder logit) and relevance thresholds are per signal; fusion uses ranks.
- **The reranker is optional at runtime.** If it can't load, retrieval falls back to hybrid order
  and says so in `retrieval.fallback`, instead of failing the request.
- **The backend starts even if Ollama is down.** It logs a warning; `/api/health` and clear 503s
  explain the problem.
