"""
CrossEncoderReranker: failure handling (with the model mocked out) and real scoring (with the
real ms-marco cross-encoder; skipped if it can't be loaded).
"""

import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import RerankerError
from app.services.retrieval.reranker import CrossEncoderReranker


def test_load_failure_becomes_a_clear_reranker_error(monkeypatch):
    import sentence_transformers

    def broken(*args, **kwargs):
        raise OSError("no internet")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", broken)
    reranker = CrossEncoderReranker("some/missing-model")
    with pytest.raises(RerankerError, match="couldn't be loaded") as info:
        reranker.score("q", ["p"])
    assert info.value.status_code == 503 and not reranker.loaded


class _Model:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.batches = result, error, []

    def predict(self, pairs, batch_size, **kwargs):
        self.batches.append(batch_size)
        if self.error:
            raise self.error
        return self.result if self.result is not None else np.arange(len(pairs), dtype=np.float32)


def with_model(model, batch_size=16) -> CrossEncoderReranker:
    reranker = CrossEncoderReranker("fake", batch_size=batch_size)
    reranker._model = model
    return reranker


def test_inference_failure_becomes_a_reranker_error():
    with pytest.raises(RerankerError, match="failed"):
        with_model(_Model(error=RuntimeError("out of memory"))).score("q", ["a", "b"])


def test_wrong_number_of_scores_or_nan_is_rejected():
    with pytest.raises(RerankerError, match="unexpected"):
        with_model(_Model(result=np.array([1.0]))).score("q", ["a", "b"])
    with pytest.raises(RerankerError, match="unexpected"):
        with_model(_Model(result=np.array([1.0, np.nan]))).score("q", ["a", "b"])


def test_batch_size_is_passed_and_empty_input_skips_the_model():
    model = _Model()
    assert list(with_model(model, batch_size=4).score("q", ["a", "b", "c"])) == [0, 1, 2]
    assert model.batches == [4]
    assert with_model(_Model(error=RuntimeError())).score("q", []).shape == (0,)


# --- Real model ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    s = Settings()
    model = CrossEncoderReranker(s.reranker_model, batch_size=2)
    try:
        model.load()
    except RerankerError as exc:
        pytest.skip(exc.message)
    return model


def test_real_cross_encoder_prefers_the_passage_that_answers(reranker):
    passages = [
        "Error E-217 means the DHCP address pool is exhausted.",
        "Bananas are rich in potassium.",
        "Error E-271 means the upstream DNS server did not answer in time.",
    ]
    scores = reranker.score("What does error E-271 mean?", passages)
    assert int(np.argmax(scores)) == 2
    assert scores[2] - scores[0] > 2  # a clear margin over the look-alike code
    assert scores[1] < -8  # unrelated text gets a very low logit


def test_batching_does_not_change_scores(reranker):
    passages = ["Plants use sunlight to make sugar.", "Vaccines train the immune system.", "Rain falls."]
    batched = reranker.score("How do plants make food?", passages)  # batch_size=2 → two batches
    single = np.array([reranker.score("How do plants make food?", [p])[0] for p in passages])
    assert np.allclose(batched, single, atol=1e-4)
