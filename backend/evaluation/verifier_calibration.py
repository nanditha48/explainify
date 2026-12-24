"""
Calibrate the answer verifier on labelled claims (evaluation/verification_set.py).

    python -m evaluation.verifier_calibration [--verbose] [--json PATH]

1. Both evaluation documents go through the REAL ingestion path (PDF → extract → chunk with the
   production settings), and each claim is paired with the chunk(s) containing its anchor phrase.
2. DEV split: compare premise designs (whole chunk vs sentence windows, with or without the
   document title) by how well the NLI entailment score separates true claims from the rest.
3. VALIDATION split, chosen design only: pick the entailment threshold = the highest recall of
   true claims while at least 95% of accepted claims are true (accepting a false claim is worse
   than rejecting a true one); then the contradiction threshold that best separates contradicted
   from merely unsupported claims.
No test data is used here. Numbers printed are measured, not estimated.
"""

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings
from app.services.answering.verifier import AnswerVerifier, NliModel
from app.services.chunking import chunk_pages
from app.services.pdf_service import extract_pages
from app.services.retrieval.tokenizer import tokenize
from evaluation import corpus, router_manual
from evaluation.corpus import build_pdf
from evaluation.verification_set import CLAIMS, CONTRADICTION, ENTAILMENT, LabelledClaim

TARGET_PRECISION = 0.95
DESIGNS = [(w, t) for w in (0, 1, 2, 3) for t in (False, True)]  # (premise_window, title_prefix)


@dataclass
class Scored:
    item: LabelledClaim
    entailment: float  # 0 when a deterministic check rejected the claim before the model ran
    contradiction: float
    fabricated: list[str]


def documents(settings: Settings) -> dict[str, tuple[str, list[str]]]:
    out = {}
    for key, pages, title in [("router", router_manual.PAGES, router_manual.TITLE),
                              ("science", corpus.PAGES, corpus.TITLE)]:
        pdf = build_pdf(Path(tempfile.mkdtemp()) / f"{key}.pdf", pages, title)
        chunks = chunk_pages([p for p in extract_pages(pdf) if p.text], settings.chunk_size, settings.chunk_overlap)
        out[key] = (title, [c.text for c in chunks])
    return out


def passages_for(item: LabelledClaim, chunks: list[str]) -> list[str]:
    """For each anchor, the chunk containing it that shares the most terms with the claim. Chunks
    overlap, so an anchor can be in two chunks while the evidence is only in one; retrieval would
    pick the better-matching one, and so does this."""
    claim_terms = set(tokenize(item.claim))
    found = []
    for anchor in item.anchors:
        matches = [c for c in chunks if anchor in c]
        if not matches:
            raise SystemExit(f"Anchor not found in any chunk: {anchor!r}")
        best = max(matches, key=lambda c: len(claim_terms & set(tokenize(c))))
        if best not in found:
            found.append(best)
    return found


def score_all(verifier: AnswerVerifier, items: list[LabelledClaim], docs) -> list[Scored]:
    out = []
    for item in items:
        title, chunks = docs[item.document]
        sources = passages_for(item, chunks)
        answer = item.claim + " " + "".join(f"[{n}]" for n in range(1, len(sources) + 1))
        result = verifier.verify(answer, sources, document_title=title)
        checks = [c for c in result.checks if c.verdict != "skipped"]
        if len(checks) != 1:
            raise SystemExit(f"Claim split into {len(checks)} parts: {item.claim!r}")
        c = checks[0]
        out.append(Scored(item, c.entailment or 0.0, c.contradiction or 0.0, c.fabricated))
    return out


def pr_at(scored: list[Scored], threshold: float) -> tuple[float, float, int]:
    accepted = [s for s in scored if s.entailment >= threshold and not s.fabricated]
    true = sum(s.item.label == ENTAILMENT for s in accepted)
    positives = sum(s.item.label == ENTAILMENT for s in scored)
    precision = true / len(accepted) if accepted else 1.0
    return precision, true / positives if positives else 0.0, len(accepted)


def best_threshold(scored: list[Scored]) -> tuple[float, float, float]:
    """Highest recall with precision ≥ target; ties → the higher (stricter) threshold."""
    best = None
    for t in [i / 100 for i in range(1, 100)]:
        p, r, _ = pr_at(scored, t)
        if p >= TARGET_PRECISION and (best is None or r >= best[2]):
            best = (t, p, r)
    if best is None:  # target unreachable: fall back to the best F0.5 (precision-weighted)
        def f05(t):
            p, r, _ = pr_at(scored, t)
            return 1.25 * p * r / (0.25 * p + r) if p + r else 0.0
        t = max((i / 100 for i in range(1, 100)), key=f05)
        p, r, _ = pr_at(scored, t)
        best = (t, p, r)
    return best


def auc(scored: list[Scored]) -> float:
    """Probability that a random true claim outscores a random false one (ties count half)."""
    pos = [s.entailment if not s.fabricated else 0.0 for s in scored if s.item.label == ENTAILMENT]
    neg = [s.entailment if not s.fabricated else 0.0 for s in scored if s.item.label != ENTAILMENT]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg)) if pos and neg else 0.0


def contradiction_threshold(scored: list[Scored], entail_t: float) -> tuple[float, float, int]:
    rejected = [s for s in scored if (s.entailment < entail_t or s.fabricated) and s.item.label != ENTAILMENT]
    if not rejected:
        return 0.5, 1.0, 0

    def accuracy(t):
        return sum((s.contradiction >= t) == (s.item.label == CONTRADICTION) for s in rejected) / len(rejected)

    t = max([i / 100 for i in range(1, 100)], key=lambda t: (accuracy(t), t))
    return t, accuracy(t), len(rejected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true", help="list misclassified dev claims")
    parser.add_argument("--json", type=Path, help="write the results here")
    args = parser.parse_args()

    settings = Settings()
    docs = documents(settings)
    nli = NliModel(settings.verifier_model, batch_size=settings.verifier_batch_size, device=settings.verifier_device)
    nli.load()
    dev = [c for c in CLAIMS if c.split == "dev"]
    val = [c for c in CLAIMS if c.split == "validation"]
    count = lambda items, lab: sum(i.label == lab for i in items)  # noqa: E731
    print(f"{len(CLAIMS)} labelled claims: dev {len(dev)} ({count(dev, ENTAILMENT)} entailed), "
          f"validation {len(val)} ({count(val, ENTAILMENT)} entailed). Model: {settings.verifier_model}\n")

    print("DEV: premise design comparison")
    print(f"{'window':>8} {'title':>6} {'AUC':>6} {'thresh':>7} {'prec':>6} {'recall':>7} {'ms/claim':>9}")
    designs = []
    for window, title in DESIGNS:
        v = AnswerVerifier(nli, entailment_threshold=2.0, contradiction_threshold=2.0,
                           premise_window=window, title_prefix=title)
        start = time.perf_counter()
        scored = score_all(v, dev, docs)
        ms = (time.perf_counter() - start) * 1000 / len(dev)
        t, p, r = best_threshold(scored)
        a = auc(scored)
        designs.append({"window": window, "title_prefix": title, "auc": round(a, 4), "threshold": t,
                        "precision": round(p, 4), "recall": round(r, 4), "ms_per_claim": round(ms, 1),
                        "_scored": scored})
        print(f"{window or 'whole':>8} {str(title):>6} {a:6.3f} {t:7.2f} {p:6.2f} {r:7.2f} {ms:9.1f}")
    chosen = max(designs, key=lambda d: (d["recall"], d["auc"], -d["ms_per_claim"]))
    print(f"\nChosen on dev: window={chosen['window']}, title_prefix={chosen['title_prefix']} "
          "(highest recall at ≥95% precision, then AUC, then speed)")

    if args.verbose:
        print("\nDev claims the chosen design gets wrong at its dev threshold:")
        for s in chosen["_scored"]:
            accepted = s.entailment >= chosen["threshold"] and not s.fabricated
            if accepted != (s.item.label == ENTAILMENT):
                why = f"fabricated {s.fabricated}" if s.fabricated else f"entail {s.entailment:.2f}"
                print(f"  [{s.item.label[:7]}] {why}: {s.item.claim}")

    v = AnswerVerifier(nli, entailment_threshold=2.0, contradiction_threshold=2.0,
                       premise_window=chosen["window"], title_prefix=chosen["title_prefix"])
    scored = score_all(v, val, docs)
    t, p, r = best_threshold(scored)
    ct, cacc, n_rej = contradiction_threshold(scored, t)
    false_accepts = [s for s in scored if s.entailment >= t and not s.fabricated and s.item.label != ENTAILMENT]
    false_rejects = [s for s in scored if (s.entailment < t or s.fabricated) and s.item.label == ENTAILMENT]
    print("\nVALIDATION (chosen design): threshold calibration")
    print(f"  entailment threshold {t:.2f}: precision {p:.3f}, recall {r:.3f}, AUC {auc(scored):.3f}")
    print(f"  contradiction threshold {ct:.2f}: separates contradicted from unsupported in {cacc:.0%} "
          f"of {n_rej} rejected false claims")
    print(f"  false accepts {len(false_accepts)}, false rejects {len(false_rejects)} "
          f"(of {count(val, ENTAILMENT)} true claims)")
    for s in false_accepts:
        print(f"    accepted [{s.item.label}] entail {s.entailment:.2f}: {s.item.claim}")
    for s in false_rejects:
        why = f"fabricated {s.fabricated}" if s.fabricated else f"entail {s.entailment:.2f}"
        print(f"    rejected [entailment] {why}: {s.item.claim}")
    print("\nThese thresholds are tuned on validation, so these validation numbers are optimistic; the "
          "locked test set measures them without that bias.")

    if args.json:
        report = {
            "model": settings.verifier_model, "claims": len(CLAIMS), "dev": len(dev), "validation": len(val),
            "designs": [{k: v for k, v in d.items() if k != "_scored"} for d in designs],
            "chosen": {"premise_window": chosen["window"], "title_prefix": chosen["title_prefix"]},
            "validation_result": {"entailment_threshold": t, "precision": p, "recall": r,
                                  "contradiction_threshold": ct, "contradiction_accuracy": cacc,
                                  "false_accepts": [s.item.claim for s in false_accepts],
                                  "false_rejects": [s.item.claim for s in false_rejects]},
        }
        args.json.write_text(json.dumps(report, indent=2))
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
