"""
Live memory evaluation data (Phase 5, Stage 5): explanation conversations whose follow-up needs the
LLM rewriter (a pronoun or a follow-up opener), topic changes that must be left alone, and topics
for measuring whether a saved learning preference is used.

Written before the run it is used in and not adjusted after (its hash is recorded in the result).
Same-author data, like the rest: see docs/phase5-stage5-evaluation-observability.md.
Fixed phrasings ("make it simpler", "compare the two") are matched in code and are covered by the
deterministic scorecard (evaluation/memory_scorecard.py), so they are not repeated here.
"""

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Reference:
    id: str
    first: str  # the earlier topic
    follow_up: str
    referent: tuple[str, ...]  # the resolved topic must name one (stem match); empty: a topic change
    should_rewrite: bool = True


REFERENCES = [
    Reference("ref-01", "Photosynthesis", "Why does it need sunlight?", ("photosynthesis",)),
    Reference("ref-02", "Volcanoes", "How do they form?", ("volcano",)),
    Reference("ref-03", "Black holes", "Can anything escape from them?", ("black hole",)),
    Reference("ref-04", "The French Revolution", "Why did it start?", ("french revolution",)),
    Reference("ref-05", "Vaccines", "How long does their protection last?", ("vaccine",)),
    Reference("ref-06", "Compound interest", "What about its formula?", ("compound interest", "interest")),
    Reference("ref-07", "Neural networks", "How do they learn?", ("neural network",)),
    Reference("ref-08", "Plate tectonics", "What happens when they collide?", ("plate", "tectonic")),
    Reference("ref-09", "Inflation", "Why is it bad for savers?", ("inflation",)),
    Reference("ref-10", "The water cycle", "What drives it?", ("water cycle",)),
    # Topic changes: a new, self-contained topic must be explained as typed, without the old one.
    Reference("chg-01", "Photosynthesis", "Gravity", (), should_rewrite=False),
    Reference("chg-02", "Volcanoes", "How do magnets work?", (), should_rewrite=False),
    Reference("chg-03", "Black holes", "What is DNA?", (), should_rewrite=False),
    Reference("chg-04", "Inflation", "Explain the water cycle", (), should_rewrite=False),
]

PREFERENCE = ("learning_preference", "examples from cooking")
PREFERENCE_TOPICS = ["Photosynthesis", "Gravity", "Electric circuits", "Plate tectonics"]
# A response USES the preference if its example or analogy mentions cooking (stem match).
COOKING_TERMS = ("cook", "kitchen", "recipe", "bake", "baking", "oven", "chef", "ingredient", "stove",
                 "frying", "saucepan", "simmer")


def sha256() -> str:
    data = {"references": [asdict(r) for r in REFERENCES], "preference": PREFERENCE,
            "topics": PREFERENCE_TOPICS, "terms": COOKING_TERMS}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
