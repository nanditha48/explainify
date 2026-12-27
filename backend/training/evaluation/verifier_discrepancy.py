"""
Verifier discrepancy analysis (Stage 6 dataset audit). READ-ONLY on the datasets.

    python -m training.evaluation.verifier_discrepancy

For every teacher RAG answer that passed the deterministic checks (labelled key facts present,
the evidence passage cited, no forbidden value) and so reached the NLI stage, this records:
  * the teacher answer (as generated), its labelled facts and citations;
  * the PRODUCTION verifier's verdict per claim, with entailment / contradiction scores, the
    premise sources and any fabricated-number flags (production settings, thresholds unchanged);
  * the independent auditor's verdict per claim (Stage 5 auditor, nli-deberta-v3-small).

Two populations, kept apart:
  kept      accepted examples (the attempt that became the target)
  rejected  attempts that passed the deterministic checks but that NEITHER model accepted (dropped)

Nothing is changed: not the verifier, not its thresholds, not any dataset. The validation split is
only described here, never used to tune anything.
"""

import json
import re
from collections import Counter
from pathlib import Path

from app.prompts.rag_prompts import unmark
from training.datasets import rag_documents as rd
from training.scripts import teacher

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "audit" / "verifier-discrepancy.json"


def _claims(verifier, auditor, spec: dict, answer: str, cited: list[int]) -> dict:
    v = verifier.verify(answer, spec["passages"], document_title=spec["title"], listed_sources=cited,
                        question=spec["question"])
    rows = []
    for c in v.checks:
        evidence = [spec["passages"][n - 1] for n in c.evidence if 1 <= n <= len(spec["passages"])] or spec["passages"]
        rows.append({"claim": c.claim.text, "verdict": c.verdict.value, "evidence_sources": c.evidence,
                     "evidence_from": c.evidence_from,
                     "entailment": round(c.entailment, 4) if c.entailment is not None else None,
                     "contradiction": round(c.contradiction, 4) if c.contradiction is not None else None,
                     "fabricated": c.fabricated, "auditor": auditor.judge(c.claim.text, evidence)})
    return {"status": v.status.value, "claims": rows}


def main() -> None:
    verifier, auditor = teacher.production_verifier(), teacher.auditor()
    by_id = {c.id: c for c in rd.CASES}
    report = {"thresholds": {"entailment": verifier.entailment_threshold if hasattr(verifier, "entailment_threshold") else None},
              "splits": {}}
    for split in ("train", "validation"):
        specs = {s["id"]: s for s in teacher.rag_specs(split)}
        records = [json.loads(line) for line in (teacher.RAW_DIR / f"rag-{split}.jsonl").read_text().splitlines()]
        items, reached = [], Counter()
        for r in records:
            if r["spec"]["expect"] == "refuse":
                continue
            spec, case = specs[r["id"]], by_id[r["id"]]
            attempts = []
            if r["target"]:
                t = json.loads(r["target"])
                attempts.append(("kept", t["answer"], t["cited_sources"]))
            for a in r["teacher"]["rejections"]:
                reasons = [x for x in a["reasons"] if isinstance(x, str)]
                raws = [x["raw"] for x in a["reasons"] if isinstance(x, dict)]
                if raws and all(x.startswith("verifier_") for x in reasons):  # passed the deterministic checks
                    try:
                        d = json.loads(raws[0])
                        attempts.append(("rejected", unmark(d["answer"]), d.get("cited_sources", [])))
                    except (json.JSONDecodeError, KeyError):
                        reached["rejected_unparsable_truncated"] += 1
            for kind, answer, cited in attempts:
                result = _claims(verifier, auditor, spec, answer, cited)
                reached[f"{kind}_reached_nli"] += 1
                if result["status"] != "supported":
                    reached[f"{kind}_verifier_rejected"] += 1
                    items.append({"id": r["id"], "split": split, "population": kind, "category": spec["category"],
                                  "expect": spec["expect"], "question": spec["question"],
                                  "facts": [list(f) for f in case.facts], "answer": answer, "cited_sources": cited,
                                  "inline_citations": [int(n) for n in re.findall(r"\[(\d+)\]", answer)],
                                  "gold_sources": spec["gold_sources"], "verifier_status": result["status"],
                                  "claims": result["claims"]})
        report["splits"][split] = {"counts": dict(reached), "items": items}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    for split, s in report["splits"].items():
        print(split, s["counts"])


if __name__ == "__main__":
    main()
