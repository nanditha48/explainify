"""
Turns text into embedding vectors with a local Sentence Transformers model.

How the model works, practically:
  1. A tokenizer splits text into word pieces ("embeddings" → "em", "##bed", "##ding", "##s") and
     maps each to an integer ID.
  2. A small transformer (6 layers for MiniLM-L6) turns each token into a context-aware vector:
     the vector for "bank" differs in "river bank" and "bank loan".
  3. Mean pooling averages the token vectors into ONE vector for the whole text.
  4. Normalisation scales it to length 1, so cosine similarity = dot product.
The model was trained on ~1 billion sentence pairs to pull vectors of related texts together and
push unrelated ones apart. That training is why distance in this space tracks meaning.

Both document chunks and questions go through the SAME model: vectors from different models live in
different spaces and can't be compared.
"""

import logging
import threading

import numpy as np

from app.core import tracing
from app.core.errors import EmbeddingModelError

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str, dimension: int, batch_size: int = 32, device: str = "cpu"):
        self.model_name = model_name
        self.dimension = dimension
        self._batch_size = batch_size
        self._device = device
        self._model = None
        self._lock = threading.Lock()  # loading happens in worker threads; load only once

    def load(self) -> None:
        """Load the model (downloading it on first use). Safe to call repeatedly and concurrently."""
        if self._model is not None:
            return
        # A traced request sees this as `model.load` (loaded_here=False: it waited for another's load).
        with tracing.span("model.load", code_ref=f"{__name__}:EmbeddingService.load", model=self.model_name,
                          purpose="embedding") as stage, self._lock:
            if self._model is not None:
                stage.annotate(loaded_here=False)
                return
            stage.annotate(loaded_here=True)
            try:
                from sentence_transformers import SentenceTransformer  # heavy import: only when needed

                model = SentenceTransformer(self.model_name, device=self._device)
            except Exception as exc:
                logger.exception("Could not load embedding model %s", self.model_name)
                raise EmbeddingModelError(
                    f"The embedding model '{self.model_name}' couldn't be loaded. The first run needs "
                    "an internet connection to download it (~90 MB); after that it works offline."
                ) from exc
            actual = model.get_embedding_dimension()
            if actual != self.dimension:
                raise EmbeddingModelError(
                    f"'{self.model_name}' produces {actual}-dimensional vectors, but the database "
                    f"expects {self.dimension}. Set EXPLAINIFY_EMBEDDING_DIMENSION={actual} and "
                    "re-create the database (docker compose down -v)."
                )
            self._model = model
            logger.info("Embedding model %s loaded (%d dimensions).", self.model_name, actual)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed many texts at once. Batching is far faster than one call per text."""
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        was_loaded = self._model is not None
        self.load()
        with tracing.span("model.encode", code_ref=f"{__name__}:EmbeddingService._encode", model=self.model_name,
                          purpose="embedding", texts=len(texts), model_was_loaded=was_loaded):
            vectors = self._model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,  # unit length: cosine similarity == dot product
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
        if vectors.shape != (len(texts), self.dimension):  # defensive: never store a wrong shape
            raise EmbeddingModelError(f"Unexpected embedding shape {vectors.shape}.")
        return vectors
