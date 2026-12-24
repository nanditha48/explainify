"""
The evaluation splits (Phase 5, Stage 5), in one registry, so every runner uses the same data and
records exactly which version it used.

    dev         Phases 3–5 development data: what the pipeline was built, debugged and calibrated
                on (evaluation/dataset.py, followup_set.py, verification_set.py). Answer labels are
                evidence phrases only (no key facts), so answer correctness isn't scored on dev.
    validation  new questions with key-fact labels on the dev documents (validation_set.py): for
                checking the harness and metrics, and for any configuration choice
    test        the LOCKED final set (evaluation/test_set/): two new documents, questions, follow-ups
                and labelled claims. Locked by a SHA-256 of its content in test_set/LOCK.json; the
                runners refuse a test run if the content no longer matches, and a unit test fails.

Every split's content hash goes into every result file, so a number can be traced to the exact
data it was measured on. `python -m evaluation.splits` prints the splits, hashes and checks;
`--lock` re-locks the test set (only for a deliberate, documented change: never to tune).
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from evaluation import dataset, followup_set, validation_set, verification_set
from evaluation.cases import ANSWER, REFUSE, AnswerCase, FollowUpCase
from evaluation.test_set import claims as test_claims
from evaluation.test_set import documents as test_documents
from evaluation.test_set import questions as test_questions

LOCK_PATH = Path(__file__).parent / "test_set" / "LOCK.json"
SPLITS = ("dev", "validation", "test")
NEAR_DUPLICATE_JACCARD = 0.8


@dataclass(frozen=True)
class Split:
    name: str
    purpose: str
    documents: list  # EvalDocument | EvalDocumentSpec: key, filename, title, pages
    cases: list[AnswerCase]
    follow_ups: list[FollowUpCase]
    claims: list[verification_set.LabelledClaim]

    @property
    def answerable(self) -> list[AnswerCase]:
        """Cases with evidence: what the retrieval evaluation ranks."""
        return [c for c in self.cases if c.evidence and c.expect != REFUSE]

    @property
    def unanswerable(self) -> list[AnswerCase]:
        return [c for c in self.cases if c.expect == REFUSE]

    def content(self) -> dict:
        return {"name": self.name,
                "documents": [{"key": d.key, "title": d.title, "pages": list(d.pages)} for d in self.documents],
                "cases": [dataclasses.asdict(c) for c in self.cases],
                "follow_ups": [dataclasses.asdict(f) for f in self.follow_ups],
                "claims": [dataclasses.asdict(c) for c in self.claims]}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.content(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def counts(self) -> dict:
        by_category: dict[str, int] = {}
        for c in self.cases:
            by_category[c.category] = by_category.get(c.category, 0) + 1
        return {"documents": len(self.documents), "cases": len(self.cases), "by_category": by_category,
                "follow_ups": len(self.follow_ups), "claims": len(self.claims)}

    def describe(self) -> dict:
        return {"split": self.name, "sha256": self.sha256(), **self.counts()}


_DEV_KIND = {"paraphrase": "paraphrase", "exact": "exact", "mixed": "mixed", "multi": "multi_hop"}


def _dev() -> Split:
    cases = [AnswerCase(id=f"dev-{i:02d}", document=q.document, question=q.query, category=_DEV_KIND[q.kind],
                        expect=ANSWER, evidence=q.evidence, note=q.expected)
             for i, q in enumerate(dataset.QUERIES, 1)]
    cases += [AnswerCase(id=f"dev-u{i:02d}", document=doc, question=q, category="unanswerable", expect=REFUSE)
              for i, (q, doc) in enumerate(dataset.UNANSWERABLE, 1)]
    follow_ups = [FollowUpCase(f"dev-fu-{i:02d}", c.document, c.question, c.answer, c.follow_up, c.evidence,
                               should_rewrite=c.should_rewrite) for i, c in enumerate(followup_set.CHAINS, 1)]
    return Split("dev", "development and calibration (Phases 3–5)", list(dataset.DOCUMENTS), cases, follow_ups,
                 list(verification_set.CLAIMS))


@cache
def get(name: str) -> Split:
    if name == "dev":
        return _dev()
    if name == "validation":
        return Split("validation", "harness and metric checks; configuration choice", list(dataset.DOCUMENTS),
                     list(validation_set.CASES), list(validation_set.FOLLOW_UPS), [])
    if name == "test":
        return Split("test", "final evaluation only (locked)", list(test_documents.DOCUMENTS),
                     list(test_questions.CASES), list(test_questions.FOLLOW_UPS), list(test_claims.CLAIMS))
    raise KeyError(f"unknown split {name!r}; one of {SPLITS}")


# --- The lock -----------------------------------------------------------------------------------------


class TestSetChanged(RuntimeError):
    pass


def lock_status() -> dict:
    lock = json.loads(LOCK_PATH.read_text()) if LOCK_PATH.exists() else None
    current = get("test").sha256()
    return {"locked": lock is not None, "matches": bool(lock) and lock["sha256"] == current,
            "lock": lock, "current_sha256": current}


def require_locked_test_set() -> dict:
    status = lock_status()
    if not status["matches"]:
        raise TestSetChanged(
            "The test set does not match evaluation/test_set/LOCK.json. It is locked so that no result "
            "is measured on data changed after seeing results. Restore it, or (for a deliberate, "
            "documented correction) re-lock with `python -m evaluation.splits --lock` and say so in the docs.")
    return status["lock"]


def write_lock(reason: str) -> dict:
    test = get("test")
    lock = {"split": "test", "sha256": test.sha256(), "locked_on": datetime.date.today().isoformat(),
            "reason": reason, **test.counts()}
    LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


# --- Overlap between splits --------------------------------------------------------------------------------


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9.\-]*", dataset.normalise(text)))


def overlaps() -> dict:
    """Exact and near-duplicate questions shared between splits (the splits must not reuse questions).
    Near-duplicate: token Jaccard ≥ 0.8 (e.g. one word changed in a ten-word question)."""
    questions = {s: [(c.id, c.question) for c in get(s).cases] + [(f.id, f.follow_up) for f in get(s).follow_ups
                                                                     if f.should_rewrite]
                 for s in SPLITS}
    exact, near = [], []
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            for ida, qa in questions[a]:
                for idb, qb in questions[b]:
                    ta, tb = _tokens(qa), _tokens(qb)
                    if dataset.normalise(qa) == dataset.normalise(qb):
                        exact.append((ida, idb))
                    elif ta and tb and len(ta & tb) / len(ta | tb) >= NEAR_DUPLICATE_JACCARD:
                        near.append((ida, idb))
    shared_docs = {d.key for d in get("test").documents} & {d.key for d in get("dev").documents}
    return {"exact": exact, "near_duplicates": near, "test_documents_shared_with_dev": sorted(shared_docs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", metavar="REASON", help="re-lock the test set (documented changes only)")
    args = parser.parse_args()
    if args.lock:
        print(json.dumps(write_lock(args.lock), indent=2))
    for name in SPLITS:
        print(json.dumps(get(name).describe()))
    print("lock:", json.dumps({k: v for k, v in lock_status().items() if k != "lock"}))
    print("overlaps:", json.dumps(overlaps()))


if __name__ == "__main__":
    main()
