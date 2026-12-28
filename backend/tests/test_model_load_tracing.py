"""Model loading versus model use in traces (Part 2, carried into Milestone 3).

The reranker, verifier and embedder load lazily, on their first use. A traced request shows:
* `model.load`, only when that request loaded the model (loaded_here=True) or waited while another
  request loaded it (loaded_here=False): its duration is the real time spent there;
* `model.predict` / `model.encode`, the scoring itself, with model_was_loaded saying whether the
  model was already in memory when the call began.
Loading behaviour is unchanged: these tests replace sentence-transformers' classes with fakes,
so no real model is loaded.
"""

import sys
import threading
import time
import types

import numpy as np
import pytest

from app.core import tracing
from app.core.errors import EmbeddingModelError, RerankerError, VerifierError
from app.services.answering.verifier import NliModel
from app.services.embedding_service import EmbeddingService
from app.services.retrieval.reranker import CrossEncoderReranker

LOAD_SECONDS = 0.05


class FakeCrossEncoder:
    loads = 0

    def __init__(self, model_name, **_kwargs):
        time.sleep(LOAD_SECONDS)
        FakeCrossEncoder.loads += 1
        self.model = types.SimpleNamespace(config=types.SimpleNamespace(
            id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

    def predict(self, pairs, **_kwargs):
        return np.zeros((len(pairs), 3)) if pairs and isinstance(pairs[0][1], str) and "claim" in pairs[0][1] \
            else np.arange(len(pairs), dtype=np.float32)


class FakeSentenceTransformer:
    def __init__(self, model_name, **_kwargs):
        time.sleep(LOAD_SECONDS)

    def get_embedding_dimension(self):
        return 4

    def encode(self, texts, **_kwargs):
        return np.ones((len(texts), 4), dtype=np.float32) / 2


@pytest.fixture(autouse=True)
def fake_sentence_transformers(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeCrossEncoder.loads = 0


def traced(fn):
    trace = tracing.Trace("ask", "r1", None)
    with tracing.trace_scope(trace):
        fn()
    trace.finish(200)
    return trace.to_public()["spans"][1:]


def view(spans):
    return [(s["name"], s["status"], s["meta"].get("loaded_here"), s["meta"].get("model_was_loaded")) for s in spans]


def test_the_first_rerank_loads_the_model_and_the_second_does_not():
    reranker = CrossEncoderReranker("fake/reranker")
    first = traced(lambda: reranker.score("q", ["a", "b"]))
    second = traced(lambda: reranker.score("q", ["a", "b"]))
    assert view(first) == [("model.load", "ok", True, None), ("model.predict", "ok", None, False)]
    assert view(second) == [("model.predict", "ok", None, True)]
    load = first[0]
    assert load["duration_ms"] >= LOAD_SECONDS * 1000 * 0.9  # the real time spent loading
    assert load["meta"] == {"model": "fake/reranker", "purpose": "reranking", "loaded_here": True}
    assert first[1]["meta"]["pairs"] == 2 and first[1]["start_ms"] >= load["end_ms"]  # scoring after loading
    assert FakeCrossEncoder.loads == 1


def test_the_verifier_model_is_traced_the_same_way():
    nli = NliModel("fake/nli")
    spans = traced(lambda: nli.probabilities([("premise", "a claim")]))
    assert view(spans) == [("model.load", "ok", True, None), ("model.predict", "ok", None, False)]
    assert spans[0]["meta"]["purpose"] == "verification"


def test_a_request_that_waited_for_another_requests_load_says_so():
    reranker = CrossEncoderReranker("fake/reranker")
    started = threading.Event()
    original = FakeCrossEncoder.__init__

    def slow_init(self, *args, **kwargs):
        started.set()
        original(self, *args, **kwargs)

    FakeCrossEncoder.__init__ = slow_init
    try:
        loader = threading.Thread(target=reranker.load)
        loader.start()
        started.wait(2)
        spans = traced(lambda: reranker.score("q", ["a"]))
        loader.join()
    finally:
        FakeCrossEncoder.__init__ = original
    assert view(spans) == [("model.load", "ok", False, None), ("model.predict", "ok", None, False)]
    assert FakeCrossEncoder.loads == 1  # still loaded once


def test_a_model_that_cannot_load_fails_in_model_load():
    class Broken(FakeCrossEncoder):
        def __init__(self, *_args, **_kwargs):
            raise OSError("no network: https://huggingface.co/secret-path")

    sys.modules["sentence_transformers"].CrossEncoder = Broken
    reranker = CrossEncoderReranker("fake/reranker")
    with pytest.raises(RerankerError):
        traced(lambda: reranker.score("q", ["a"]))


def test_a_failed_load_is_recorded_with_its_code_and_no_message():
    class Broken(FakeCrossEncoder):
        def __init__(self, *_args, **_kwargs):
            raise OSError("no network: https://huggingface.co/secret-path")

    sys.modules["sentence_transformers"].CrossEncoder = Broken
    nli = NliModel("fake/nli")
    trace = tracing.Trace("ask", "r1", None)
    with tracing.trace_scope(trace), pytest.raises(VerifierError):
        nli.probabilities([("p", "a claim")])
    trace.finish(200)
    spans = trace.to_public()["spans"][1:]
    assert [(s["name"], s["status"], s["error"]) for s in spans] == [
        ("model.load", "error", {"code": "verifier_unavailable"})]
    assert "secret" not in str(spans) and "huggingface" not in str(spans)


def test_a_failed_prediction_is_its_own_failed_stage():
    reranker = CrossEncoderReranker("fake/reranker")
    reranker.load()
    reranker._model.predict = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))
    trace = tracing.Trace("ask", "r1", None)
    with tracing.trace_scope(trace), pytest.raises(RerankerError):
        reranker.score("q", ["a"])
    trace.finish(200)
    spans = trace.to_public()["spans"][1:]
    assert [(s["name"], s["status"], s["error"]["code"]) for s in spans] == [
        ("model.predict", "error", "reranker_unavailable")]


def test_the_embedder_separates_loading_from_encoding():
    embedder = EmbeddingService("fake/embedder", dimension=4)
    first = traced(lambda: embedder.embed_query("q"))
    second = traced(lambda: embedder.embed_query("q"))
    assert view(first) == [("model.load", "ok", True, None), ("model.encode", "ok", None, False)]
    assert view(second) == [("model.encode", "ok", None, True)]
    assert first[1]["meta"] == {"model": "fake/embedder", "purpose": "embedding", "texts": 1,
                                "model_was_loaded": False}


def test_a_wrong_dimension_fails_in_model_load():
    embedder = EmbeddingService("fake/embedder", dimension=384)
    trace = tracing.Trace("ask", "r1", None)
    with tracing.trace_scope(trace), pytest.raises(EmbeddingModelError):
        embedder.embed_query("q")
    trace.finish(200)
    spans = trace.to_public()["spans"][1:]
    assert [(s["name"], s["error"]["code"]) for s in spans] == [("model.load", "embedding_unavailable")]


def test_without_a_trace_nothing_changes():
    reranker = CrossEncoderReranker("fake/reranker")
    assert list(reranker.score("q", ["a", "b"])) == [0.0, 1.0]
    assert reranker.loaded and FakeCrossEncoder.loads == 1
