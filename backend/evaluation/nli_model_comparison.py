"""
Experiment: does a larger NLI model verify claims better? (Phase 5, Stage 1 improvement pass.)

    python -m evaluation.nli_model_comparison [--models A B] [--json PATH]

Each model runs in its OWN process (so peak memory is that model's, not the sum) through exactly
the procedure that calibrated the production verifier (evaluation/verifier_calibration.py):

  1. DEV split: choose the premise design (window, title prefix) the same way.
  2. VALIDATION split:
       * calibrated: thresholds picked on validation (how production was calibrated). In-sample,
         so optimistic, equally for every model.
       * dev thresholds: the threshold picked on dev, applied to validation. Out-of-sample: the
         honest comparison of how each model generalises.
       * AUC: threshold-free separation of true from false claims.
  3. Cost: model load time, ms per claim on this machine, peak process memory (RSS).

The production verifier is not changed by this experiment. No test data is used.
"""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_MODELS = ["cross-encoder/nli-deberta-v3-xsmall", "cross-encoder/nli-deberta-v3-small"]


def _rss_mb() -> float:
    # macOS reports ru_maxrss in bytes, Linux in kilobytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024, 1)


def worker(model: str) -> dict:
    from app.core.config import Settings
    from app.services.answering.verifier import AnswerVerifier, NliModel
    from evaluation.verification_set import CLAIMS, ENTAILMENT
    from evaluation.verifier_calibration import (
        DESIGNS,
        auc,
        best_threshold,
        contradiction_threshold,
        documents,
        pr_at,
        score_all,
    )

    settings = Settings()
    docs = documents(settings)
    rss_before = _rss_mb()
    nli = NliModel(model, batch_size=settings.verifier_batch_size, device=settings.verifier_device)
    started = time.perf_counter()
    nli.load()
    load_s = time.perf_counter() - started
    dev = [c for c in CLAIMS if c.split == "dev"]
    val = [c for c in CLAIMS if c.split == "validation"]

    designs = []
    for window, title in DESIGNS:
        v = AnswerVerifier(nli, entailment_threshold=2.0, contradiction_threshold=2.0,
                           premise_window=window, title_prefix=title)
        scored = score_all(v, dev, docs)
        t, p, r = best_threshold(scored)
        designs.append({"window": window, "title_prefix": title, "auc": round(auc(scored), 4),
                        "threshold": t, "precision": round(p, 4), "recall": round(r, 4)})
    chosen = max(designs, key=lambda d: (d["recall"], d["auc"]))

    v = AnswerVerifier(nli, entailment_threshold=2.0, contradiction_threshold=2.0,
                       premise_window=chosen["window"], title_prefix=chosen["title_prefix"])
    timings = []
    for _ in range(3):  # warm, then the median of three passes over the validation claims
        started = time.perf_counter()
        scored = score_all(v, val, docs)
        timings.append((time.perf_counter() - started) * 1000 / len(val))
    ms_per_claim = sorted(timings)[1]

    def outcome(threshold: float) -> dict:
        p, r, n = pr_at(scored, threshold)
        accepted = lambda s: s.entailment >= threshold and not s.fabricated  # noqa: E731
        return {
            "threshold": threshold, "precision": round(p, 4), "recall": round(r, 4), "accepted": n,
            "true_accepted": sum(accepted(s) and s.item.label == ENTAILMENT for s in scored),
            "false_accepts": [s.item.claim for s in scored if accepted(s) and s.item.label != ENTAILMENT],
            "false_rejects": [s.item.claim for s in scored if not accepted(s) and s.item.label == ENTAILMENT],
        }

    t_val, _, _ = best_threshold(scored)
    ct, cacc, n_rej = contradiction_threshold(scored, t_val)
    return {
        "model": model,
        "dev_designs": designs,
        "chosen_design": {"premise_window": chosen["window"], "title_prefix": chosen["title_prefix"]},
        "validation": {
            "n": len(val), "true_claims": sum(c.label == ENTAILMENT for c in val),
            "auc": round(auc(scored), 4),
            "calibrated": outcome(t_val),
            "dev_threshold": outcome(chosen["threshold"]),
            "production_thresholds": outcome(settings.verify_entailment_threshold),
            "contradiction": {"threshold": ct, "accuracy": round(cacc, 4), "rejected_false_claims": n_rej},
            "scores": [{"claim": s.item.claim, "label": s.item.label, "entailment": round(s.entailment, 4),
                        "contradiction": round(s.contradiction, 4), "fabricated": s.fabricated} for s in scored],
        },
        "cost": {"load_s": round(load_s, 1), "ms_per_claim": round(ms_per_claim, 1),
                 "rss_before_model_mb": rss_before, "peak_rss_mb": _rss_mb(),
                 "model_rss_mb": round(_rss_mb() - rss_before, 1)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker)))
        return

    results = []
    for model in args.models:
        print(f"Running {model} …", flush=True)
        out = subprocess.run([sys.executable, "-m", "evaluation.nli_model_comparison", "--worker", model],
                             capture_output=True, text=True, check=True)
        results.append(json.loads(out.stdout.strip().splitlines()[-1]))

    print(f"\n{'model':38} {'design':>10} {'AUC':>6} | {'calibrated t / P / R':>22} | "
          f"{'dev t on val / P / R':>22} | {'ms/claim':>8} {'model MB':>8} {'load s':>6}")
    for r in results:
        v, c = r["validation"], r["cost"]
        d = r["chosen_design"]
        cal, dt = v["calibrated"], v["dev_threshold"]
        print(f"{r['model']:38} {'w' + str(d['premise_window']) + ('+title' if d['title_prefix'] else ''):>10} "
              f"{v['auc']:6.3f} | {cal['threshold']:5.2f} {cal['precision']:7.3f} {cal['recall']:7.3f} | "
              f"{dt['threshold']:5.2f} {dt['precision']:7.3f} {dt['recall']:7.3f} | "
              f"{c['ms_per_claim']:8.1f} {c['model_rss_mb']:8.0f} {c['load_s']:6.1f}")
    for r in results:
        cal = r["validation"]["calibrated"]
        print(f"\n{r['model']}: {len(cal['false_accepts'])} false accepts, {len(cal['false_rejects'])} false "
              f"rejects of {r['validation']['true_claims']} true claims (calibrated threshold)")
        for claim in cal["false_accepts"]:
            print(f"   accepted, false: {claim}")
        for claim in cal["false_rejects"]:
            print(f"   rejected, true:  {claim}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
