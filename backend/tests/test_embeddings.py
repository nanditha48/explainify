"""
Tests with the REAL embedding model (all-MiniLM-L6-v2, ~90 MB, cached after first download).
Skipped automatically if the model can't be loaded (e.g. first run without internet).
"""

import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import EmbeddingModelError
from app.services.embedding_service import EmbeddingService

settings = Settings()


@pytest.fixture(scope="module")
def embedder() -> EmbeddingService:
    service = EmbeddingService(settings.embedding_model, settings.embedding_dimension)
    try:
        service.load()
    except EmbeddingModelError as exc:
        pytest.skip(exc.message)
    return service


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """cos(θ) = (A · B) / (||A|| × ||B||)"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_dimensions_are_consistent(embedder):
    vectors = embedder.embed_documents(["one", "two longer sentence", "three " * 50])
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert embedder.embed_query("a question").shape == (384,)


def test_vectors_are_normalised(embedder):
    vectors = embedder.embed_documents(["A dog is playing in the garden.", "Stocks fell."])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_cosine_formula_equals_dot_product_on_unit_vectors(embedder):
    a, b = embedder.embed_documents(["A dog is playing in the garden.", "A puppy is running outside."])
    manual = sum(x * y for x, y in zip(a, b)) / (
        np.sqrt(sum(x * x for x in a)) * np.sqrt(sum(y * y for y in b))
    )
    assert manual == pytest.approx(cosine(a, b), abs=1e-5)
    assert manual == pytest.approx(float(a @ b), abs=1e-5)


def test_similar_meanings_score_higher_than_unrelated(embedder):
    dog, puppy, stocks, cat = embedder.embed_documents([
        "A dog is playing in the garden.",
        "A puppy is running outside.",
        "The stock market is falling.",
        "A cat is sleeping on a sofa.",
    ])
    assert cosine(dog, puppy) > 0.4
    assert cosine(dog, puppy) > cosine(dog, stocks) + 0.3
    assert cosine(dog, puppy) > cosine(dog, cat)


def test_query_and_document_embeddings_are_the_same_function(embedder):
    text = "How do plants make food?"
    assert np.allclose(embedder.embed_query(text), embedder.embed_documents([text])[0], atol=1e-6)


def test_empty_input_returns_empty_matrix(embedder):
    assert embedder.embed_documents([]).shape == (0, 384)


def test_wrong_configured_dimension_is_reported():
    with pytest.raises(EmbeddingModelError, match="384-dimensional"):
        EmbeddingService(settings.embedding_model, dimension=768).load()


def test_missing_model_gives_a_clear_error():
    with pytest.raises(EmbeddingModelError, match="couldn't be loaded"):
        EmbeddingService("explainify/definitely-not-a-model", dimension=384).load()
