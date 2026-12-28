"""
Shared loading and inference for local cross-encoder models.

Two models in Explainify read a (text A, text B) pair through one transformer:
  * the reranker (Phase 4): "how well does passage B answer question A?"  → one logit
  * the verifier (Phase 5): "does passage A state claim B?"              → three NLI logits
Both are loaded lazily (the first call downloads the weights once), shared across requests, and
turn any failure into a typed AppError the API can report. This base class holds that plumbing so
the two don't duplicate it.
"""

import logging
import threading

import numpy as np

from app.core import tracing
from app.core.errors import AppError

logger = logging.getLogger(__name__)


class LazyCrossEncoder:
    """Subclasses set `error_class`, `description` (for messages) and `download_size`."""

    error_class: type[AppError] = AppError
    description = "cross-encoder"
    download_size = "~100 MB"

    def __init__(self, model_name: str, batch_size: int = 16, device: str = "cpu", max_length: int = 512):
        self.model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._max_length = max_length
        self._model = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model once. Raises `error_class` on failure (and retries on the next call)."""
        if self._model is not None:
            return
        # Traced requests see this as a `model.load` stage: loaded_here=False means another request
        # was loading it and this one waited. (Startup warm-ups have no trace: nothing is recorded.)
        with tracing.span("model.load", code_ref=f"{__name__}:LazyCrossEncoder.load", model=self.model_name,
                          purpose=self.description) as stage, self._lock:
            if self._model is not None:
                stage.annotate(loaded_here=False)
                return
            stage.annotate(loaded_here=True)
            try:
                from sentence_transformers import CrossEncoder  # heavy import: only when needed

                self._model = CrossEncoder(self.model_name, device=self._device, max_length=self._max_length)
            except Exception as exc:
                logger.exception("Could not load %s %s", self.description, self.model_name)
                raise self.error_class(
                    f"The {self.description} model '{self.model_name}' couldn't be loaded. The first run "
                    f"needs an internet connection to download it ({self.download_size}); after that it "
                    "works offline."
                ) from exc
            logger.info("%s %s loaded.", self.description.capitalize(), self.model_name)

    def _predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Raw model outputs for each pair, in batches. Raises `error_class` if inference fails."""
        was_loaded = self.loaded
        self.load()
        with tracing.span("model.predict", code_ref=f"{__name__}:LazyCrossEncoder._predict", model=self.model_name,
                          purpose=self.description, pairs=len(pairs), batch_size=self._batch_size,
                          model_was_loaded=was_loaded) as stage:
            try:
                out = self._model.predict(
                    pairs, batch_size=self._batch_size, convert_to_numpy=True, show_progress_bar=False
                )
            except Exception as exc:
                logger.exception("%s inference failed", self.description.capitalize())
                error = self.error_class(f"The {self.description} model failed while scoring text.")
                stage.fail(error.code)
                raise error from exc
            return np.asarray(out, dtype=np.float32)
