"""
Cross-encoder reranking: a second, more careful look at a short list of candidates.

Bi-encoder (our embedding model, used for dense retrieval):
    question ─► encoder ─► vector q          chunk ─► encoder ─► vector c      score = cos(q, c)
  The question and the chunk never "see" each other; each is squeezed into 384 numbers
  separately. That is what makes it fast: chunk vectors are computed ONCE at upload, and a search
  is one query embedding plus cheap vector arithmetic.

Cross-encoder (this model, cross-encoder/ms-marco-MiniLM-L-6-v2):
    "[CLS] question [SEP] chunk [SEP]" ─► encoder ─► one relevance score
  The question and the chunk go through the transformer TOGETHER, so attention connects every
  question word to every chunk word ("doubles" ↔ "rule of 72", "not" ↔ the claim it negates).
  It was trained on MS MARCO (real search queries with passages marked relevant by people) to
  output exactly "how well does this passage answer this query?". That makes it a better judge.

Why it's expensive: nothing can be precomputed. Every (question, chunk) pair is a full transformer
pass at question time. Reranking 20 candidates is 20 passes; scoring every chunk of a 2,000-chunk
textbook would be 2,000 passes per question. Hence the two stages: cheap retrieval narrows
thousands of chunks to ~20 candidates, and the expensive model orders only those.

Output: a raw logit (unbounded; for this model about −11 for unrelated text to about +10 for a
direct answer). Only the ORDER and a threshold are used, never arithmetic with other methods' scores.
"""

import logging
import threading

import numpy as np

from app.core.errors import RerankerError

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 16, device: str = "cpu", max_length: int = 512):
        self.model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._max_length = max_length
        self._model = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model once (downloading ~90 MB on first use). Raises RerankerError on failure."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                from sentence_transformers import CrossEncoder  # heavy import: only when needed

                self._model = CrossEncoder(self.model_name, device=self._device, max_length=self._max_length)
            except Exception as exc:
                logger.exception("Could not load reranker %s", self.model_name)
                raise RerankerError(
                    f"The reranking model '{self.model_name}' couldn't be loaded. The first run needs "
                    "an internet connection to download it (~90 MB); after that it works offline."
                ) from exc
            logger.info("Reranker %s loaded.", self.model_name)

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        """One relevance logit per passage (higher = more relevant). Runs in batches."""
        if not passages:
            return np.empty(0, dtype=np.float32)
        self.load()
        try:
            scores = self._model.predict(
                [(question, p) for p in passages],
                batch_size=self._batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.exception("Reranker inference failed")
            raise RerankerError("The reranking model failed while scoring passages.") from exc
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if scores.shape != (len(passages),) or not np.all(np.isfinite(scores)):
            raise RerankerError("The reranking model returned unexpected scores.")
        return scores
