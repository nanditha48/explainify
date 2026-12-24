"""
Choosing which retrieved passages actually go into the LLM prompt.

Retrieval returns the best-ranked passages; this step makes sure the prompt is a good use of the
model's limited context window:
  1. Keep only passages that passed the relevance check (weak matches tempt the model to "answer"
     from unrelated text).
  2. Drop near-duplicates: PDFs repeat headers, footers and boilerplate, and overlapping chunks
     repeat text. A duplicate adds tokens but no information. Two passages are near-duplicates
     when their sets of terms overlap by at least `duplicate_threshold` (Jaccard similarity:
     |A ∩ B| / |A ∪ B|). The higher-ranked one is kept.
  3. Respect a character budget, in rank order, so the prompt plus the answer fit in the model's
     context window (llm_num_ctx). The best passage is always kept.
The passages stay in rank order, and each keeps its page number, so citations still work.
"""

from dataclasses import dataclass, field

from app.services.retrieval.tokenizer import tokenize
from app.services.retrieval.types import Candidate


@dataclass
class ContextSelection:
    passages: list[Candidate]
    dropped_duplicates: int = 0
    dropped_for_budget: int = 0
    # One per input candidate, for tracing: "selected" | "not_relevant" | "duplicate" | "budget".
    decisions: list[str] = field(default_factory=list)


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def select_context(
    candidates: list[Candidate],
    relevant: list[bool],
    *,
    max_chars: int,
    duplicate_threshold: float = 0.8,
) -> ContextSelection:
    selection = ContextSelection([])
    kept_terms: list[set[str]] = []
    used = 0
    for candidate, ok in zip(candidates, relevant, strict=True):
        if not ok:
            selection.decisions.append("not_relevant")
            continue
        terms = set(tokenize(candidate.content))
        if any(jaccard(terms, seen) >= duplicate_threshold for seen in kept_terms):
            selection.dropped_duplicates += 1
            selection.decisions.append("duplicate")
            continue
        size = len(candidate.content)
        if selection.passages and used + size > max_chars:
            selection.dropped_for_budget += 1
            selection.decisions.append("budget")
            continue
        selection.decisions.append("selected")
        selection.passages.append(candidate)
        kept_terms.append(terms)
        used += size
    return selection
