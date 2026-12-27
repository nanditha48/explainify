"""
Application settings, read from environment variables (or a local `.env` file).

Every variable is prefixed with EXPLAINIFY_ so it can't collide with Ollama's own variables
(Ollama itself reads OLLAMA_HOST, OLLAMA_MODELS, ...). See `.env.example` for the full list.

Nothing here is ever sent to the browser: the Angular app only knows the path `/api/...`.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.services.retrieval.types import RetrievalMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EXPLAINIFY_", env_file=".env", extra="ignore")

    # --- Ollama -------------------------------------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    # Any model you have pulled with `ollama pull <name>`. Nothing in the code assumes a family.
    model: str = "llama3.1"
    # Generation on a laptop is slow: allow time for loading the model into memory + writing JSON.
    llm_timeout_seconds: float = 120.0
    # Extra attempts when the model returns JSON that fails validation (0 = no retry).
    llm_max_retries: int = 1
    # Context window to request. Our prompts are short, so a modest window saves memory.
    llm_num_ctx: int = 4096
    # Upper bound on generated tokens, so a rambling model can't run forever.
    llm_max_tokens: int = 2048
    # Stage 5: a fixed sampling seed, for reproducible evaluation runs. None (the default) sends no
    # seed, as before. With a seed, the same prompt on the same model and machine gives the same
    # reply; it is not a guarantee across Ollama versions or hardware.
    llm_seed: int | None = None

    # --- Documents & RAG (Phase 3) -------------------------------------------------------------
    # PostgreSQL with pgvector (see docker-compose.yml). Local-only development credentials.
    database_url: str = "postgresql://explainify:explainify@localhost:5433/explainify"
    # Folder where uploads wait until they are processed; each file is deleted afterwards.
    upload_dir: str = "data/uploads"
    max_upload_mb: int = 20
    max_pdf_pages: int = 500

    # The SAME model must embed both document chunks and questions, or their vectors live in
    # different "spaces" and similarity is meaningless. Changing it means re-uploading documents.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384  # must match the model; checked when the model loads
    embedding_batch_size: int = 32
    embedding_device: str = "cpu"  # "mps" uses the Apple GPU; cpu is plenty for a 22M-param model
    embedding_warmup: bool = True  # load the model at startup (in the background)

    # Chunking, in characters. MiniLM reads at most 256 tokens (~1,100 characters of English) and
    # silently ignores the rest, so chunks must stay below that.
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval: how many chunks to give the LLM, and the cosine similarity below which a chunk is
    # considered unrelated to the question.
    top_k: int = 4
    min_similarity: float = 0.25

    # --- Advanced retrieval (Phase 4) ---------------------------------------------------------
    # dense | bm25 | hybrid | hybrid_with_reranking. A request may override it (retrievalMode).
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_WITH_RERANKING
    # Hybrid: how many candidates each method (BM25, dense) nominates before fusion.
    candidates_per_method: int = 20
    # rrf (rank-based, the default) or normalised (min-max scaled scores, for comparison).
    fusion: Literal["rrf", "normalised"] = "rrf"
    rrf_k: float = 60.0
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    # BM25 parameters (Lucene / Elasticsearch defaults): k1 = term-frequency saturation,
    # b = length normalisation strength.
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    bm25_cache_documents: int = 32  # per-document BM25 indexes kept in memory
    # Relevance thresholds, one per signal, each on its own scale (tuned with
    # `python -m evaluation.retrieval_eval`, see docs/phase4-retrieval.md).
    min_bm25_score: float = 3.0
    min_rerank_score: float = -10.0
    # Cross-encoder reranking: how many fused candidates it re-scores (cost grows linearly).
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20
    reranker_batch_size: int = 16
    reranker_device: str = "cpu"
    reranker_warmup: bool = True
    # Upper bound on source text sent to the LLM, in characters (≈ 4 characters per token, and
    # datamarking adds a little). Keeps prompt + answer inside llm_num_ctx.
    context_max_chars: int = 4000
    # Two passages whose word sets overlap at least this much (Jaccard) count as duplicates.
    context_duplicate_threshold: float = 0.8

    # --- Answer reliability (Phase 5, Stage 1) -------------------------------------------------
    # Verification: every answer sentence is checked against the passages it cites with a local NLI
    # model (entailment / neutral / contradiction) plus exact checks on numbers and codes.
    verification_enabled: bool = True
    verifier_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    verifier_device: str = "cpu"
    verifier_batch_size: int = 32
    verifier_warmup: bool = True
    # Sentences per premise window (0 = whole passage) and whether the document title prefixes it.
    verifier_premise_window: int = 3
    verifier_title_prefix: bool = True
    # Verifier remediation (after Stage 5; docs/phase5-verifier-remediation.md). Normalise currencies,
    # units, ranges and thousands separators on both sides of each NLI pair, and judge a short
    # fragment ("21 days") together with the question it answers. Neither changes a threshold.
    # Defaults after measurement: normalisation ON (removed every wrong-unit/currency false accept on
    # the dev challenge set, no regression on validation); expansion OFF (no measured effect on real
    # validation answers, one false accept on the dev challenge set).
    verifier_normalise: bool = True
    verifier_expand_fragments: bool = False
    # EXPERIMENTAL, not part of the approved remediation: also score 1 … premise_window-sentence
    # windows. Largest measured gain on validation, with a measured precision cost; off unless approved.
    verifier_multi_window: bool = False
    # Calibrated on the validation split: python -m evaluation.verifier_calibration
    verify_entailment_threshold: float = 0.88
    verify_contradiction_threshold: float = 0.97
    # Regenerations after a failed verification. At most one: then the answer is "not enough information".
    verify_max_retries: int = Field(default=1, ge=0, le=1)
    # Abstain without calling the LLM when the question names something (a code, a product, a
    # name) that appears nowhere in the document.
    # A partial answer keeps only statements verified against the passage they cite, and only when
    # at least this share of the checked statements survives (less is a fragment, not an answer).
    verify_partial_min_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    # Phase 5, Stage 2: how /ask is orchestrated. graph = LangGraph (default); sequential = the
    # Stage 1 straight-line version, kept as the reference the graph is tested and timed against.
    answer_orchestrator: Literal["graph", "sequential"] = "graph"
    coverage_check_enabled: bool = True
    # Follow-up questions are rewritten into standalone ones from the last few turns.
    # The answer-generation system prompt: v1 (Stages 1–5) or v2 (complete sentences in the
    # sources' own words and units; verifier remediation).
    answer_prompt_version: Literal["v1", "v2"] = "v2"
    rewrite_enabled: bool = True
    rewrite_history_turns: int = Field(default=3, ge=1, le=3)
    # Raw question text stays out of logs unless this is on (local debugging only).
    log_question_text: bool = False
    # Phase 5, Stage 5: text (key=value, for people) or json (one object per line, for tools).
    log_format: Literal["text", "json"] = "text"

    # --- Memory (Phase 5, Stage 4) -------------------------------------------------------------
    # Off = no conversations, no learner memory: every request is answered on its own, as before.
    memory_enabled: bool = True
    # A conversation not used for this long is gone (follow-ups need a fresh one).
    memory_conversation_ttl_hours: float = Field(default=24.0, gt=0)
    # Turns kept per conversation; older ones are deleted. Only the last rewrite_history_turns
    # (3) are used to resolve a follow-up.
    memory_max_stored_turns: int = Field(default=20, ge=1, le=200)
    # A learner session (and its saved preferences) not seen for this long is deleted.
    memory_session_ttl_days: float = Field(default=90.0, gt=0)
    # Saved preferences per kind (studying, knowledge_gap, learning_preference).
    memory_max_preferences_per_kind: int = Field(default=20, ge=1, le=100)

    # --- HTTP ---------------------------------------------------------------------------------
    # Only needed if the frontend is served from another origin. In development the Angular
    # dev server proxies /api, so the browser never makes a cross-origin request.
    cors_origins: list[str] = ["http://localhost:4200"]

    # --- MCP server (Phase 5, Stage 3: python -m app.mcp_server) ------------------------------
    # stdio: the MCP client starts the server as a subprocess (no port, nothing to secure).
    # streamable-http: a local URL for clients that connect instead; loopback addresses only.
    mcp_transport: Literal["stdio", "streamable-http"] = "stdio"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8765, ge=1, le=65535)
    # The most one tool call may take, model calls included (a quiz without text makes two).
    mcp_tool_timeout_seconds: float = Field(default=300.0, gt=0)

    # --- Execution traces (Part 2: Under the Hood; app/core/tracing.py) ------------------------
    # A request is traced only when it sends X-Explainify-Trace: 1. Traces are sanitised and kept
    # in memory only (lost on restart): at most trace_store_size, each for trace_ttl_minutes.
    tracing_enabled: bool = True
    trace_store_size: int = Field(default=200, ge=1, le=1000)
    trace_ttl_minutes: float = Field(default=30.0, gt=0, le=240)

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")
        if not 1 <= self.top_k <= min(self.candidates_per_method, self.rerank_candidates):
            raise ValueError("top_k must be between 1 and candidates_per_method / rerank_candidates")
        return self


@lru_cache
def get_settings() -> Settings:
    """One Settings instance per process. Tests override this with FastAPI's dependency_overrides."""
    return Settings()
