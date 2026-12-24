"""Post-hoc diagnostic over a saved answers run (no LLM calls; reads rows, re-judges a few claims).

Why: on the locked test set the NLI models (the production verifier and the independent auditor)
reject many claims that the deterministic key-fact check says are correct. This script measures
how much of that is explained by the *form* of the claim rather than its content:

  * currency  - the claim writes "£2.40" where the documents only say "2.40 pounds";
  * fragment  - a terse answer of four words or fewer ("5 km", "40 minutes or more").

For currency claims it re-judges the claim with the amount written out ("2.40 pounds"), using the
same auditor and the production verifier at its locked thresholds. It also links each Phase 5 false
refusal to the production verifier's verdicts on the Phase 4 answer to the same case and run (Phase 5
does not keep rejected drafts, by design, so the drafts that were refused cannot be inspected
directly; Phase 4's answers to the same questions are the closest evidence).

This is a diagnostic, not tuning: nothing here changes a threshold, a prompt or the verifier, and
its output is reported as an explanation with its own caveats. Usage (from backend/):

    python -m evaluation.claim_form_diagnostic \
        --answers evaluation/results/phase5-stage5-answers-test.json \
        --json evaluation/results/phase5-stage5-claim-form-diagnostic.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

POUND = re.compile(r"£\s?(\d+(?:\.\d+)?)(\s*pounds)?")


def write_out_currency(text: str) -> str:
    """'£2.40' -> '2.40 pounds' (and '£3.10 pounds' -> '3.10 pounds')."""
    return POUND.sub(lambda m: f"{m.group(1)} pounds", text)


def claim_form(text: str) -> str:
    if "£" in text:
        return "currency"
    if len(text.split()) <= 4:
        return "fragment"
    return "sentence"


def _claims(row: dict) -> list[tuple[dict, dict]]:
    """(production claim, independent verdict) pairs, in the order both audits judged them."""
    prod = [c for c in (row.get("audit") or {}).get("claims", []) if c["verdict"] != "skipped"]
    return list(zip(prod, row["independent"]["claims"])) if row.get("independent") else []


def _premises(row: dict, claim: dict) -> list[str]:
    sources = {s["sourceNumber"]: s["excerpt"] for s in row["response"]["sources"]}
    cited = [s["sourceNumber"] for s in row["response"]["sources"] if s["cited"]]
    own = [n for n in claim["citations"] if n in sources]
    return [sources[n] for n in (own or cited or list(sources))]


def analyse(report: dict, auditor=None) -> dict:
    out: dict = {"configs": {}}
    by_config = {res["config"]: res for res in report["results"]}
    for name, res in by_config.items():
        forms = Counter()
        rejected = Counter()
        rejected_correct = Counter()
        rescued = Counter()
        for row in res["rows"]:
            for prod, ind in _claims(row):
                form = claim_form(prod["text"])
                forms[form] += 1
                if ind["verdict"] == "supported":
                    continue
                rejected[form] += 1
                if (row.get("score") or {}).get("correct"):
                    rejected_correct[form] += 1
                if form == "currency" and auditor is not None:
                    verdict = auditor.judge(write_out_currency(prod["text"]), _premises(row, prod))
                    rescued["auditor"] += verdict == "supported"
        out["configs"][name] = {
            "claims_by_form": dict(forms),
            "auditor_rejected_by_form": dict(rejected),
            "auditor_rejected_in_correct_answers_by_form": dict(rejected_correct),
            "currency_rejections_supported_once_written_out": rescued.get("auditor") if auditor else None,
        }

    # Phase 5 false refusals vs the production verifier's verdicts on Phase 4's answer (same case, run).
    if "phase4" in by_config and "phase5" in by_config:
        p4 = {(r["case_id"], r["run"]): r for r in by_config["phase4"]["rows"] if r.get("case_id")}
        links = []
        for r in by_config["phase5"]["rows"]:
            if not (r.get("score") or {}).get("false_refusal"):
                continue
            twin = p4.get((r["case_id"], r["run"]))
            claims = [c for c in ((twin or {}).get("audit") or {}).get("claims", []) if c["verdict"] != "skipped"]
            links.append({
                "case_id": r["case_id"], "run": r["run"],
                "phase4_correct": bool((twin or {}).get("score", {}).get("correct")),
                "phase4_claim_forms": sorted({claim_form(c["text"]) for c in claims}),
                "phase4_production_rejected": any(c["verdict"] != "supported" for c in claims),
            })
        rejected_twins = [x for x in links if x["phase4_correct"] and x["phase4_production_rejected"]]
        out["phase5_false_refusals"] = {
            "n": len(links),
            "phase4_answer_correct": sum(x["phase4_correct"] for x in links),
            "phase4_correct_answer_rejected_by_production_verifier": len(rejected_twins),
            "forms_of_those_rejected_answers": dict(Counter(f for x in rejected_twins for f in x["phase4_claim_forms"])),
            "cases": links,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--no-rejudge", action="store_true", help="skip re-judging (no NLI model load)")
    args = parser.parse_args()
    auditor = None
    if not args.no_rejudge:
        from evaluation.answer_metrics import IndependentAuditor

        auditor = IndependentAuditor()
    result = {"answers": str(args.answers), **analyse(json.loads(args.answers.read_text()), auditor)}
    text = json.dumps(result, indent=1)
    if args.json:
        args.json.write_text(text)
    summary = {k: v for k, v in result.items() if k != "phase5_false_refusals"}
    print(json.dumps(summary, indent=1))
    if "phase5_false_refusals" in result:
        print(json.dumps({k: v for k, v in result["phase5_false_refusals"].items() if k != "cases"}, indent=1))


if __name__ == "__main__":
    main()
