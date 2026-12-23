"""
The Phase 4 retrieval evaluation set: two documents, labelled queries, unanswerable questions.

Each query records:
  * document: which document it is asked against (Explainify searches one document at a time),
  * evidence: short phrases from the passages that answer it. A chunk counts as relevant if it
    contains one of them, which labels relevance per PASSAGE, not per page, and keeps the labels
    valid if the chunk size changes (the evaluation checks every phrase exists in some chunk),
  * kind: exact | paraphrase | mixed | multi,
  * expected: the behaviour we expect, written BEFORE running the evaluation.
"""

from dataclasses import dataclass

from evaluation import corpus, router_manual


@dataclass(frozen=True)
class EvalDocument:
    key: str
    filename: str
    title: str
    pages: list[str]


@dataclass(frozen=True)
class EvalQuery:
    query: str
    document: str
    evidence: tuple[str, ...]
    kind: str
    expected: str


DOCUMENTS = [
    EvalDocument("science", "eval-science-guide.pdf", corpus.TITLE, corpus.PAGES),
    EvalDocument("router", "eval-router-handbook.pdf", router_manual.TITLE, router_manual.PAGES),
]

_SCIENCE: list[tuple[str, tuple[str, ...], str, str]] = [
    # The 17 Phase 3 questions (everyday wording, avoiding the documents' key terms).
    ("How do plants turn sunshine into something they can eat?", ("chlorophyll absorbs light",), "paraphrase", "dense"),
    ("Where does the air we breathe originally come from?", ("produced this way",), "paraphrase", "dense"),
    ("How does an injection prepare my body for an illness I've never had?", ("trains the immune system",), "paraphrase", "dense"),
    ("Why do my savings grow faster the longer I leave them alone?", ("interest on the interest",), "paraphrase", "dense"),
    ("How long until my money doubles?", ("rule of 72",), "paraphrase", "dense; BM25 has 'double'"),
    ("What happens to light that gets too close to a collapsed star?", ("not even light, can escape",), "paraphrase", "dense"),
    ("How can scientists find something that gives off no light?", ("astronomers detect them",), "paraphrase", "dense"),
    ("Why does the ground suddenly shake in some regions?", ("the fault slips suddenly",), "paraphrase", "dense"),
    ("What organ keeps the blood moving and how does it stop it flowing the wrong way?", ("Valves between the chambers",), "paraphrase", "both: shares 'blood'"),
    ("Why does my weekly shopping cost more every year?", ("general rise in prices",), "paraphrase", "dense"),
    ("Where does rain come from?", ("fall as precipitation",), "paraphrase", "both: shares 'rain'"),
    ("Why do some germs survive the medicine meant to kill them?", ("resistant survivors multiply",), "paraphrase", "dense"),
    ("How does a computer model get better by correcting its errors?", ("backpropagation",), "paraphrase", "dense"),
    ("Why is our planet heating up?", ("trapping heat near the surface",), "paraphrase", "dense"),
    ("Does a good night's rest help me remember what I studied?", ("people who sleep after studying",), "paraphrase", "dense"),
    ("How do our bodies defend us against bacteria and viruses?", ("trains the immune system", "Antibiotics kill bacteria"), "multi", "two pages"),
    ("Which processes involve water moving through plants?", ("draws water up from the soil", "release more through their leaves"), "multi", "two pages"),
    # Exact terms from the science guide.
    ("What is Sagittarius A*?", ("Sagittarius A*",), "exact", "rare name: BM25"),
    ("What does the sinoatrial node do?", ("sinoatrial node",), "exact", "rare term: BM25"),
    ("What are stomata?", ("tiny pores called stomata",), "exact", "rare term: BM25"),
    ("Where is the Pacific Ring of Fire?", ("Pacific Ring of Fire",), "exact", "name: BM25"),
]

QUERIES: list[EvalQuery] = [
    *(EvalQuery(q, "science", e, k, x) for q, e, k, x in _SCIENCE),
    *(EvalQuery(q, "router", e, k, x) for q, e, k, x in router_manual.QUERIES),
]

UNANSWERABLE: list[tuple[str, str]] = [
    *((q, "science") for q in corpus.UNANSWERABLE),
    ("How much does a heart transplant cost?", "science"),  # shares 'heart'
    *((q, "router") for q in router_manual.UNANSWERABLE),
]


def normalise(text: str) -> str:
    """Lowercase and collapse whitespace, so PDF line breaks don't break phrase matching."""
    return " ".join(text.lower().replace("’", "'").split())
