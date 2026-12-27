"""
Stage 6 leakage audit: training and validation data against every evaluation and historical dataset.
READ-ONLY on every dataset.

    python -m training.evaluation.leakage_audit        # backend venv; no LLM

Two kinds of finding, never mixed:
  EXACT     the same text after normalisation (lower case, punctuation and spacing removed)
  SEMANTIC  cosine similarity >= THRESHOLD between sentence embeddings (all-MiniLM-L6-v2, the
            project's own local embedding model, revision recorded), and not exact

Every flagged pair is written to experiments/audit/leakage-pairs.json and must have a recorded
review (datasets/leakage_review.json: does the answer or intended behaviour overlap, disposition,
reason). Nothing is excluded by the threshold alone; the script reports pairs without a review.

Comparisons (left side = data that trains or selects the model):
  topics      train / validation explanation topics  vs  each other, the Stage 6 test topics, the
              Stage 4 memory-evaluation topics
  questions   train / validation document questions  vs  each other, the Stage 6 test questions
              and follow-ups, dev, validation, the retired locked test, the verifier challenge set
  documents   train / validation document pages      vs  each other, the Stage 6 test documents,
              every earlier evaluation document and challenge passage
  test_inputs train explanation and quiz texts       vs  the fixed Stage 6 test quiz-source texts
"""

import hashlib
import json
import re
from pathlib import Path

from evaluation import memory_set, splits, verifier_challenge_set
from training.datasets import rag_documents, rag_test, topics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "audit" / "leakage-pairs.json"
REVIEW = ROOT / "datasets" / "leakage_review.json"
THRESHOLD = 0.80
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def item(id_: str, split: str, text: str, document: str = "") -> dict:
    return {"id": id_, "split": split, "text": text, "document": document}


def collections() -> dict[str, dict[str, list[dict]]]:
    def raw(name):
        p = ROOT / "datasets" / "raw" / f"{name}.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

    hist_q, hist_docs = [], []
    for name in ("dev", "validation", "test"):
        s = splits.get(name)
        label = {"test": "retired_locked_test"}.get(name, name)
        hist_q += [item(c.id, label, c.question, c.document) for c in s.cases]
        hist_q += [item(f.id + ":q", label, f.question, f.document) for f in s.follow_ups]
        hist_q += [item(f.id, label, f.follow_up, f.document) for f in s.follow_ups]
        hist_docs += [item(f"{d.key}-p{i + 1}", label, p, d.title) for d in s.documents for i, p in enumerate(d.pages)]
    hist_q += [item(c.id, "verifier_challenge", c.question, c.passage) for c in verifier_challenge_set.CLAIMS if c.question]
    hist_docs += [item(k, "verifier_challenge", text, title) for k, (title, text) in verifier_challenge_set.PASSAGES.items()]
    memory_topics = [item(r.id + ":first", "stage4_memory", r.first) for r in memory_set.REFERENCES]
    memory_topics += [item(r.id, "stage4_memory", r.follow_up) for r in memory_set.REFERENCES if not r.should_rewrite]
    memory_topics += [item(f"pref-{i}", "stage4_memory", t) for i, t in enumerate(memory_set.PREFERENCE_TOPICS)]

    def doc_pages(keys, split):
        return [item(f"{k}-p{i + 1}", split, p, rag_documents.DOCUMENTS[k].title)
                for k in keys for i, p in enumerate(rag_documents.DOCUMENTS[k].pages)]

    train_texts = []
    for r in raw("explain-train") + raw("explain-train-regenerated"):  # regenerated: Stage 6 datamark fix
        if r["target"]:
            d = json.loads(r["target"])
            train_texts.append(item(r["id"], "train", " ".join([d["summary"], *d["explanation"]]), r["spec"]["topic"]))
    return {
        "topics": {
            "train": [item(t.text, "train", t.text) for t in topics.TRAIN],
            "validation": [item(t.text, "validation", t.text) for t in topics.VALIDATION],
            "finetune_test": [item(t.text, "finetune_test", t.text) for t in topics.TEST],
            "stage4_memory": memory_topics,
        },
        "questions": {
            "train": [item(c.id, "train", c.question, c.document) for c in rag_documents.TRAIN_CASES],
            "validation": [item(c.id, "validation", c.question, c.document) for c in rag_documents.VALIDATION_CASES],
            "finetune_test": [item(c.id, "finetune_test", c.question, c.document) for c in rag_test.CASES]
            + [item(f.id + ":q", "finetune_test", f.question, f.document) for f in rag_test.FOLLOW_UPS]
            + [item(f.id, "finetune_test", f.follow_up, f.document) for f in rag_test.FOLLOW_UPS],
            "historical": hist_q,
        },
        "documents": {
            "train": doc_pages(rag_documents.TRAIN_DOCUMENTS, "train"),
            "validation": doc_pages(rag_documents.VALIDATION_DOCUMENTS, "validation"),
            "finetune_test": [item(f"{d.key}-p{i + 1}", "finetune_test", p, d.title)
                              for d in rag_test.DOCUMENTS for i, p in enumerate(d.pages)],
            "historical": hist_docs,
        },
        "test_inputs": {
            "train": train_texts,
            "finetune_test": [item(r["id"], "finetune_test", r["text"], r["topic"]) for r in raw("quiz-sources-test")],
        },
    }


COMPARISONS = {  # kind: [(left, right)]
    "topics": [("train", "validation"), ("train", "finetune_test"), ("validation", "finetune_test"),
               ("train", "stage4_memory"), ("validation", "stage4_memory")],
    "questions": [("train", "validation"), ("train", "finetune_test"), ("validation", "finetune_test"),
                  ("train", "historical"), ("validation", "historical")],
    "documents": [("train", "validation"), ("train", "finetune_test"), ("validation", "finetune_test"),
                  ("train", "historical"), ("validation", "historical")],
    "test_inputs": [("train", "finetune_test")],
}


def pair_key(kind: str, a: dict, b: dict) -> str:
    return f"{kind}|{a['split']}:{a['id']}|{b['split']}:{b['id']}"


def main() -> None:
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu")
    reviews = json.loads(REVIEW.read_text()) if REVIEW.exists() else {}
    data = collections()
    result = {"embedding_model": EMBEDDING_MODEL, "embedding_revision": EMBEDDING_REVISION,
              "sentence_transformers": sentence_transformers.__version__, "threshold": THRESHOLD,
              "normalisation_for_exact": "lower case, punctuation removed, whitespace collapsed",
              "sizes": {k: {s: len(v) for s, v in c.items()} for k, c in data.items()},
              "exact": [], "semantic": [], "max_similarity": {}, "unreviewed": []}
    for kind, pairs in COMPARISONS.items():
        cache = {s: model.encode([x["text"] for x in v], normalize_embeddings=True, convert_to_numpy=True)
                 for s, v in data[kind].items() if v}
        for left, right in pairs:
            a_items, b_items = data[kind][left], data[kind][right]
            if not a_items or not b_items:
                continue
            sims = cache[left] @ cache[right].T
            result["max_similarity"][f"{kind}:{left}-vs-{right}"] = round(float(sims.max()), 3)
            for i, a in enumerate(a_items):
                for j, b in enumerate(b_items):
                    exact = norm(a["text"]) == norm(b["text"])
                    if not exact and sims[i, j] < THRESHOLD:
                        continue
                    key = pair_key(kind, a, b)
                    row = {"key": key, "kind": kind, "a": {k: a[k] for k in ("id", "split", "document")}, "a_text": a["text"][:300],
                           "b": {k: b[k] for k in ("id", "split", "document")}, "b_text": b["text"][:300],
                           "cosine": round(float(sims[i, j]), 3), "review": reviews.get(key)}
                    result["exact" if exact else "semantic"].append(row)
                    if key not in reviews:
                        result["unreviewed"].append(key)
    for k in ("exact", "semantic"):
        result[k].sort(key=lambda r: (r["kind"], -r["cosine"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1, ensure_ascii=False) + "\n"
    OUT.write_text(text)
    print(json.dumps({"sizes": result["sizes"], "max_similarity": result["max_similarity"],
                      "exact": len(result["exact"]), "semantic": len(result["semantic"]),
                      "unreviewed": len(result["unreviewed"]), "sha256": hashlib.sha256(text.encode()).hexdigest()}, indent=1))


if __name__ == "__main__":
    main()
