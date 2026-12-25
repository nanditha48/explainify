"""
Why the relevance gate rejects so few unanswerable questions (verifier remediation, item 5).

The gate runs before the LLM: if no retrieved chunk passes its relevance threshold (reranker score
≥ min_rerank_score in the default mode), the question is refused without generating. Stage 5 saw it
reject 0 of 9 unanswerable questions on the locked test set. That set is NOT used here: this reads
the saved DEV and VALIDATION retrieval runs (phase5-stage5-retrieval-{dev,validation}.json) and asks
whether ANY threshold, for any signal, separates answerable from unanswerable questions, and what
each threshold would cost in answerable questions refused.

    python -m evaluation.gate_diagnostic [--json PATH]

No model runs: the scores are the ones recorded by retrieval_eval.
"""

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from evaluation import splits

RESULTS = Path(__file__).parent / "results"
SIGNALS = {"hybrid_with_reranking": "min_rerank_score", "bm25": "min_bm25_score", "dense": "min_similarity"}


def _kind(case) -> str:
    return case.category if case.category in ("near_miss", "unanswerable") else "unanswerable"


def analyse(split_name: str) -> dict:
    saved = json.loads((RESULTS / f"phase5-stage5-retrieval-{split_name}.json").read_text())
    split = splits.get(split_name)
    unanswerable_kind = {c.question: _kind(c) for c in split.unanswerable}
    settings = get_settings()
    out = {"split": split_name, "data_sha256": saved["split"]["sha256"], "signals": {}}
    for mode, setting in SIGNALS.items():
        g = saved["gate"][mode]
        answerable = [v for v in g["answerable_by_question"].values() if v is not None]
        unanswerable = {q: v for q, v in g["unanswerable_top_scores"].items() if v is not None}
        current = getattr(settings, setting)
        candidates = sorted({*answerable, *unanswerable.values(), current})
        table = []
        for t in candidates:
            kept = sum(a >= t for a in answerable)
            rejected = sum(u < t for u in unanswerable.values())
            table.append({"threshold": round(t, 3), "answerable_kept": kept, "unanswerable_rejected": rejected})
        # Thresholds that refuse no answerable question: the most they can reject.
        safe = [r for r in table if r["answerable_kept"] == len(answerable)]
        out["signals"][mode] = {
            "setting": setting, "current": current,
            "answerable": len(answerable), "unanswerable": len(unanswerable),
            "current_rejects": sum(u < current for u in unanswerable.values()),
            "lowest_answerable_top_score": round(min(answerable), 3),
            "unanswerable_top_scores": {unanswerable_kind.get(q, "?"): [] for q in unanswerable},
            "unanswerable_above_lowest_answerable": sum(u >= min(answerable) for u in unanswerable.values()),
            "best_without_refusing_answerable": max((r["unanswerable_rejected"] for r in safe), default=0),
            "table": table,
        }
        for q, v in unanswerable.items():
            out["signals"][mode]["unanswerable_top_scores"].setdefault(unanswerable_kind.get(q, "?"), []).append(
                round(v, 3))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = {name: analyse(name) for name in ("dev", "validation")}
    for name, r in report.items():
        for mode, s in r["signals"].items():
            print(f"{name:10} {mode:22} current {s['setting']}={s['current']}: rejects {s['current_rejects']}/"
                  f"{s['unanswerable']}; lowest answerable top score {s['lowest_answerable_top_score']}; "
                  f"unanswerable scoring at or above it {s['unanswerable_above_lowest_answerable']}/"
                  f"{s['unanswerable']}; best possible without refusing an answerable question "
                  f"{s['best_without_refusing_answerable']}/{s['unanswerable']}")
            print(f"{'':34} unanswerable top scores by kind: {s['unanswerable_top_scores']}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
