"""
Test helpers. Unit and API tests never touch a real Ollama: `FakeOllama` plugs into httpx's
MockTransport, so each test scripts exactly what "Ollama" replies (or how it fails).
"""

import hashlib
import json
import os
import re
from collections.abc import Iterator

import httpx
import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_llm
from app.core.config import get_settings
from app.services.llm_service import OllamaClient

VALID_EXPLANATION = {
    "title": "Machines That Learn",
    "summary": "Machine learning lets computers learn patterns from examples.",
    "explanation": ["First paragraph.", "Second paragraph."],
    "analogy": "Like a child learning to recognise dogs.",
    "example": "Email spam filters.",
    "key_takeaways": ["Learns from data", "Improves with feedback", "Finds patterns"],
    "follow_up_questions": ["What is a neural network?", "What is training data?", "What is overfitting?"],
}

VALID_QUIZ = {
    "questions": [
        {
            "question": f"Question {n}?",
            "options": [f"right {n}", f"wrong {n}a", f"wrong {n}b", f"wrong {n}c"],
            "correct_index": 0,
            "rationale": "Because.",
        }
        for n in range(5)
    ]
}


def chat_reply(content: dict | str, *, done_reason: str = "stop") -> tuple[int, dict]:
    """The body Ollama's /api/chat returns when stream=false."""
    text = content if isinstance(content, str) else json.dumps(content)
    return 200, {
        "model": "test-model",
        "message": {"role": "assistant", "content": text},
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": 100,
        "eval_count": 50,
        "eval_duration": 1_000_000_000,
    }


class FakeOllama:
    """
    Scripted replies, consumed in order (the last one repeats). Each item is a (status, body)
    tuple, or an httpx exception class to raise, simulating a network failure.
    """

    def __init__(self, *replies, models: list[str] | None = None):
        self.replies = list(replies)
        self.models = models if models is not None else ["test-model:latest"]
        self.chat_requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        self.chat_requests.append(json.loads(request.content))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, type) and issubclass(reply, Exception):
            raise reply("simulated failure", request=request)
        status, body = reply
        return httpx.Response(status, json=body)

    def client(self, **overrides) -> OllamaClient:
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(self.handler), base_url="http://ollama.test"
        )
        options = {"model": "test-model", "timeout_seconds": 5, "max_retries": 1, **overrides}
        return OllamaClient(http, **options)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def make_client(monkeypatch) -> Iterator:
    """
    Build a TestClient whose LLM dependency is a FakeOllama. Using the client as a context manager
    runs the app's real startup; the real Ollama URL and database point at closed ports, which also
    proves the backend starts (with warnings) and explanations work when both are down.
    """
    monkeypatch.setenv("EXPLAINIFY_OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXPLAINIFY_DATABASE_URL", "postgresql://nobody:x@127.0.0.1:9/none")
    monkeypatch.setenv("EXPLAINIFY_EMBEDDING_WARMUP", "false")
    monkeypatch.setenv("EXPLAINIFY_RERANKER_WARMUP", "false")
    monkeypatch.setenv("EXPLAINIFY_VERIFIER_WARMUP", "false")
    get_settings.cache_clear()
    from app.main import create_app

    clients = []

    def _make(fake: FakeOllama) -> TestClient:
        app = create_app()
        app.dependency_overrides[get_llm] = lambda: fake.client()
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.__exit__(None, None, None)
    get_settings.cache_clear()


# --- Phase 3 helpers --------------------------------------------------------------------------

TEST_DATABASE_URL = os.environ.get(
    "EXPLAINIFY_TEST_DATABASE_URL", "postgresql://explainify:explainify@localhost:5433/explainify_test"
)


class FakeEmbedder:
    """
    Deterministic stand-in for EmbeddingService: hashes each word into one of 384 buckets
    (a "bag of words" vector), then normalises. Texts sharing words get similar vectors, which is
    enough to test plumbing without loading a neural model. Real-model behaviour is covered in
    test_embeddings.py and test_vector_search.py.
    """

    model_name = "fake-embedder"
    dimension = 384

    def load(self) -> None:
        pass

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts]) if texts else np.empty((0, 384), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dimension, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1
        return v / (np.linalg.norm(v) or 1)


class FakeReranker:
    """
    Stand-in for CrossEncoderReranker: scores a passage by how many distinct question terms
    (stopwords removed, stemmed) it contains, minus 5 (so unrelated passages land below the default threshold). Set `fail` to
    simulate a model that can't be loaded.
    """

    model_name = "fake-reranker"
    loaded = True

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls: list[tuple[str, int]] = []

    def load(self) -> None:
        if self.fail:
            from app.core.errors import RerankerError

            raise RerankerError("The reranking model couldn't be loaded.")

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        self.load()
        self.calls.append((question, len(passages)))
        from app.services.retrieval.tokenizer import tokenize

        q = set(tokenize(question))
        return np.array([len(q & set(tokenize(p))) - 5.0 for p in passages], dtype=np.float32)


class FakeNli:
    """
    Stand-in for the NLI model (NliModel.probabilities). A claim is "entailed" when all its terms
    (stopwords removed, stemmed) appear in the premise, "contradicted" when it contains a word
    from `contradict`, otherwise "neutral". Set `fail` to simulate a model that can't be loaded.
    Columns: entailment, neutral, contradiction.
    """

    model_name = "fake-nli"
    loaded = True

    def __init__(self, contradict: tuple[str, ...] = ("never",), fail: bool = False):
        self.contradict = set(contradict)
        self.fail = fail
        self.calls: list[int] = []  # number of pairs per call

    def load(self) -> None:
        if self.fail:
            from app.core.errors import VerifierError

            raise VerifierError("The verification model couldn't be loaded.")

    def probabilities(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        self.load()
        self.calls.append(len(pairs))
        from app.services.retrieval.tokenizer import tokenize

        rows = []
        for premise, claim in pairs:
            words = set(re.findall(r"[a-z]+", claim.lower()))
            if words & self.contradict:
                rows.append([0.01, 0.01, 0.98])
            elif set(tokenize(claim)) <= set(tokenize(premise)):
                rows.append([0.95, 0.04, 0.01])
            else:
                rows.append([0.05, 0.90, 0.05])
        return np.array(rows, dtype=np.float32).reshape(-1, 3)


def _database_available() -> bool:
    try:
        psycopg.connect(TEST_DATABASE_URL, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


@pytest.fixture
def clean_test_db() -> str:
    """The test database URL, with all document and memory tables emptied. Skips if PostgreSQL isn't running."""
    if not _database_available():
        pytest.skip("Test database not reachable (start it with: docker compose up -d)")
    with psycopg.connect(TEST_DATABASE_URL, autocommit=True) as conn:
        tables = [t for t in ("documents", "conversations", "learner_sessions")
                  if conn.execute("SELECT to_regclass(%s) IS NOT NULL", (t,)).fetchone()[0]]
        if tables:  # CASCADE also empties chunks, turns and preferences
            conn.execute(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE")
    return TEST_DATABASE_URL


@pytest.fixture
def documents_client(clean_test_db, monkeypatch, tmp_path) -> Iterator:
    """
    A TestClient wired to the real test database, a FakeEmbedder and a scripted FakeOllama.
    TestClient runs background tasks before returning the response, so after an upload the
    document is already processed.
    """
    monkeypatch.setenv("EXPLAINIFY_DATABASE_URL", clean_test_db)
    monkeypatch.setenv("EXPLAINIFY_OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXPLAINIFY_EMBEDDING_WARMUP", "false")
    monkeypatch.setenv("EXPLAINIFY_RERANKER_WARMUP", "false")
    monkeypatch.setenv("EXPLAINIFY_VERIFIER_WARMUP", "false")
    monkeypatch.setenv("EXPLAINIFY_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EXPLAINIFY_MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()
    from app.api.deps import build_verifier, get_embedder, get_reranker, get_verifier
    from app.main import create_app

    app = create_app()
    app.state.fake_ollama = FakeOllama(chat_reply({"answer": "x", "cited_sources": [], "supported": False}))
    app.dependency_overrides[get_llm] = lambda: app.state.fake_ollama.client()
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    app.state.fake_reranker = FakeReranker()
    app.dependency_overrides[get_reranker] = lambda: app.state.fake_reranker
    app.state.fake_nli = FakeNli()
    app.dependency_overrides[get_verifier] = lambda: build_verifier(app.state.fake_nli, get_settings())
    with TestClient(app) as client:
        yield client
    get_settings.cache_clear()
