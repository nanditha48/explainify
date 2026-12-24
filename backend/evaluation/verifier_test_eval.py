"""
Verifier precision and recall at the CALIBRATED thresholds, on a split's labelled claims (Phase 5,
Stage 5). Nothing is chosen here: thresholds come from the settings (entailment 0.88,
contradiction 0.97, calibrated in Stage 1 on the dev claims' validation split) and are only
measured.

    python -m evaluation.verifier_test_eval --split test [--json PATH]

Reports, against human labels:
  * production verifier: precision and recall of "supported" (accepting a false claim is the
    costly error), how many contradictions it labels contradicted, per-document results
  * independent auditor (answer_metrics.IndependentAuditor): the same, so the trust placed in
    the auditor's faithfulness numbers is itself measured
"""

import argparse
import json
import tempfile
from pathlib import Path

from app.core.config import get_settings
from app.services.answering.verifier import AnswerVerifier, NliModel
from app.services.chunking import chunk_pages
from app.services.pdf_service import extract_pages
from evaluation import splits
from evaluation.auditor_selection import evaluate as evaluate_auditor
from evaluation.corpus import build_pdf
from evaluation.verification_set import CONTRADICTION, ENTAILMENT
from evaluation.verifier_calibration import pr_at, score_all


def documents(split, settings) -> dict[str, tuple[str, list[str]]]:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for d in split.documents:
            pages = [p for p in extract_pages(build_pdf(Path(tmp) / d.filename, d.pages, d.title)) if p.text]
            out[d.key] = (d.title, [c.text for c in chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)])
    return out


def production(scored, settings) -> dict:
    t, c = settings.verify_entailment_threshold, settings.verify_contradiction_threshold
    p, r, accepted = pr_at(scored, t)
    contradicted = [s for s in scored if s.item.label == CONTRADICTION]
    caught = sum((s.entailment < t or s.fabricated) and s.contradiction >= c for s in contradicted)
    false_accepts = [s.item.claim for s in scored if s.entailment >= t and not s.fabricated
                     and s.item.label != ENTAILMENT]
    return {"n": len(scored), "entailment_threshold": t, "contradiction_threshold": c,
            "precision_supported": round(p, 3), "recall_supported": round(r, 3), "accepted": accepted,
            "contradictions_labelled_contradicted": caught, "contradictions": len(contradicted),
            "false_accepts": false_accepts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=splits.SPLITS, default="test")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    split = splits.get(args.split)
    lock = splits.require_locked_test_set() if split.name == "test" else None
    if not split.claims:
        raise SystemExit(f"split {split.name} has no labelled claims")
    settings = get_settings()
    docs = documents(split, settings)
    nli = NliModel(settings.verifier_model, batch_size=settings.verifier_batch_size, device=settings.verifier_device)
    nli.load()
    verifier = AnswerVerifier(nli, entailment_threshold=settings.verify_entailment_threshold,
                              contradiction_threshold=settings.verify_contradiction_threshold,
                              premise_window=settings.verifier_premise_window,
                              title_prefix=settings.verifier_title_prefix)
    scored = score_all(verifier, split.claims, docs)
    report = {"split": split.describe(), "test_lock": lock, "verifier_model": settings.verifier_model,
              "production": production(scored, settings),
              "production_by_document": {k: production([s for s in scored if s.item.document == k], settings)
                                         for k in docs}}
    from evaluation.answer_metrics import AUDITOR_MODEL, AUDITOR_WINDOW, IndependentAuditor
    report["independent_auditor"] = {"model": AUDITOR_MODEL, "window": AUDITOR_WINDOW,
                                     **evaluate_auditor(IndependentAuditor(), split.claims, docs)}
    print(json.dumps(report, indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
