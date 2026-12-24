"""
Choose the independent auditor's premise design on DEV data (Phase 5, Stage 5).

    python -m evaluation.auditor_selection [--json PATH]

The auditor (evaluation/answer_metrics.py: nli-deberta-v3-small, argmax rule) judges each claim
against windows of N sentences of a passage. N is chosen here, on the labelled claims of
evaluation/verification_set.py (written in Stage 1 for the production verifier):

  * the "dev" split of those claims picks N (highest accuracy of supported-vs-not)
  * the "validation" split (the production verifier's calibration claims) reports the chosen
    design's accuracy, as an estimate of how far the auditor agrees with a person

The locked test claims are NOT used here: the auditor's accuracy on them is reported once, by
evaluation/verifier_test_eval.py, after this choice is fixed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from app.core.config import Settings
from evaluation.answer_metrics import AUDITOR_MODEL, IndependentAuditor
from evaluation.verification_set import CLAIMS, CONTRADICTION, ENTAILMENT
from evaluation.verifier_calibration import documents, passages_for

WINDOWS = (0, 1, 2, 3)  # 0 = the whole chunk as one premise


def evaluate(auditor: IndependentAuditor, items, docs) -> dict:
    predicted = []
    for item in items:
        _, chunks = docs[item.document]
        predicted.append(auditor.judge(item.claim, passages_for(item, chunks)))
    gold = [{"entailment": "supported", "contradiction": "contradicted"}.get(i.label, "unsupported") for i in items]
    tp = sum(p == g == "supported" for p, g in zip(predicted, gold, strict=True))
    accepted = sum(p == "supported" for p in predicted)
    positives = sum(g == "supported" for g in gold)
    binary = sum((p == "supported") == (g == "supported") for p, g in zip(predicted, gold, strict=True))
    return {
        "n": len(items),
        "binary_accuracy": round(binary / len(items), 3),
        "precision_supported": round(tp / accepted, 3) if accepted else None,
        "recall_supported": round(tp / positives, 3) if positives else None,
        "three_way_accuracy": round(sum(p == g for p, g in zip(predicted, gold, strict=True)) / len(items), 3),
        "contradictions_caught": sum(p == "contradicted" and i.label == CONTRADICTION
                                     for p, i in zip(predicted, items, strict=True)),
        "contradictions": sum(i.label == CONTRADICTION for i in items),
        "confusion": dict(Counter(f"{g}->{p}" for p, g in zip(predicted, gold, strict=True))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    docs = documents(Settings())
    dev = [c for c in CLAIMS if c.split == "dev"]
    calibration = [c for c in CLAIMS if c.split == "validation"]
    auditor = IndependentAuditor(window=0)
    on_dev = {}
    for w in WINDOWS:
        auditor.window = w
        on_dev[w] = evaluate(auditor, dev, docs)
        print(f"window {w}: dev {json.dumps(on_dev[w])}")
    chosen = max(WINDOWS, key=lambda w: (on_dev[w]["binary_accuracy"], -w))  # ties: the shorter window
    auditor.window = chosen
    held_out = evaluate(auditor, calibration, docs)
    print(f"chosen window {chosen}; on the calibration claims: {json.dumps(held_out)}")
    report = {"model": AUDITOR_MODEL, "labels": {"entailment": ENTAILMENT}, "dev": on_dev, "chosen_window": chosen,
              "chosen_on_calibration_claims": held_out}
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
