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

import numpy as np

from app.core.errors import RerankerError
from app.services.cross_encoder import LazyCrossEncoder


class CrossEncoderReranker(LazyCrossEncoder):
    error_class = RerankerError
    description = "reranking"
    download_size = "~90 MB"

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        """One relevance logit per passage (higher = more relevant). Runs in batches."""
        if not passages:
            return np.empty(0, dtype=np.float32)
        scores = self._predict([(question, p) for p in passages]).reshape(-1)
        if scores.shape != (len(passages),) or not np.all(np.isfinite(scores)):
            raise RerankerError("The reranking model returned unexpected scores.")
        return scores
