"""
Stage 6 dataset quality and training-readiness audit. READ-ONLY: it changes no dataset file.

    python -m training.evaluation.dataset_audit          # backend venv; no LLM calls

Writes training/experiments/audit/dataset-audit.json and review-sample.json:
  * inventory: every file, its SHA-256, record counts
  * schema: every record has every field; every target parses and validates against its
    production schema; every target re-passes the checks it was kept under
  * duplicates: identical inputs, identical targets, near-identical targets (word Jaccard >= 0.9)
  * (leakage is audited separately and in full: training/evaluation/leakage_audit.py)
  * distributions: topics by domain, styles, prompt kinds, quiz counts and difficulties,
    answerability (answer / refuse / ambiguous / false premise), refusal share, correct-option
    positions, teacher attempts and rejection reasons
  * a seeded, stratified review sample (explanations by style, quizzes by difficulty) for the
    subjective review, which is recorded separately in the audit document
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from app.schemas.documents import RagAnswerDraft
from training.datasets import topics
from training.scripts import teacher
from training.validators import check_explanation, check_quiz, jaccard, parse_json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
OUT = ROOT / "experiments" / "audit"
FIELDS = ("id", "split", "task", "spec", "input", "schema", "target", "teacher", "measures")
SEED = 6


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str) -> list[dict]:
    path = RAW / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def recheck(r: dict) -> list[str]:
    if r["target"] is None:
        return []
    if r["task"] == "explain":
        return check_explanation(r["target"], r["spec"]["style"], tuple(tuple(g) for g in r["spec"]["senses"])).failures
    if r["task"] == "quiz":
        return check_quiz(r["target"], r["spec"]["question_count"]).failures
    data = parse_json(r["target"])
    if data is None:
        return ["invalid_json"]
    try:
        RagAnswerDraft.model_validate(data)
    except ValidationError:
        return ["schema"]
    return []


def main() -> None:
    files = sorted(RAW.glob("*.jsonl"))
    report: dict = {"inventory": {}, "schema": {}, "duplicates": {}, "distributions": {}}
    records: dict[str, list[dict]] = {}
    for f in files:
        rs = load(f.stem)
        records[f.stem] = rs
        report["inventory"][str(f.relative_to(ROOT.parent))] = {
            "sha256": sha256(f), "records": len(rs),
            "with_target": sum(1 for r in rs if r.get("target")) if f.stem != "quiz-sources-test" else None}

    # --- schema -------------------------------------------------------------------------------------
    for name, rs in records.items():
        if name == "quiz-sources-test":
            report["schema"][name] = {"missing_fields": sum(1 for r in rs if not {"id", "topic", "text"} <= r.keys()),
                                      "empty_text": sum(1 for r in rs if not r.get("text"))}
            continue
        report["schema"][name] = {
            "missing_fields": [r.get("id") for r in rs if not set(FIELDS) <= r.keys()],
            "duplicate_ids": [i for i, n in Counter(r["id"] for r in rs).items() if n > 1],
            "targets_failing_recheck": {r["id"]: f for r in rs if (f := recheck(r))},
            "split_field_mismatch": [r["id"] for r in rs if r["split"] != name.split("-", 1)[1]],
        }

    # --- duplicates (all records with a target, within and across splits) ------------------------------
    kept = [r for name, rs in records.items() if name != "quiz-sources-test" for r in rs if r.get("target")]
    inputs = Counter(r["input"]["system"] + "\x00" + r["input"]["user"] for r in kept)
    targets = Counter(r["target"] for r in kept)
    near = []
    for task in ("explain", "quiz", "rag"):
        ts = [r for r in kept if r["task"] == task and not (task == "rag" and r["spec"]["expect"] == "refuse")]
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                if jaccard(a["target"], b["target"]) >= 0.9:
                    near.append((a["id"], b["id"], round(jaccard(a["target"], b["target"]), 3)))
    report["duplicates"] = {
        "identical_inputs": sum(n - 1 for n in inputs.values() if n > 1),
        "identical_targets_excluding_refusals": sum(n - 1 for t, n in targets.items()
                                                    if n > 1 and teacher.NOT_ENOUGH_INFORMATION not in t),
        "identical_refusal_targets": targets.get(json.dumps(teacher.REFUSAL_TARGET, ensure_ascii=False), 0),
        "near_identical_targets": near,
    }

    # --- distributions --------------------------------------------------------------------------------
    for split in ("train", "validation"):
        ex = [r for r in records.get(f"explain-{split}", [])]
        qz = [r for r in records.get(f"quiz-{split}", [])]
        rg = [r for r in records.get(f"rag-{split}", [])]
        kex, kqz, krg = ([r for r in x if r["target"]] for x in (ex, qz, rg))
        positions = Counter(q["correct_index"] for r in kqz for q in json.loads(r["target"])["questions"])
        report["distributions"][split] = {
            "explain": {"examples": len(ex), "kept": len(kex),
                        "kept_by_style": dict(Counter(r["spec"]["style"] for r in kex)),
                        "dropped_by_style": dict(Counter(r["spec"]["style"] for r in ex if not r["target"])),
                        "kept_by_kind": dict(Counter(r["spec"].get("kind", "plain") for r in kex)),
                        "kept_by_domain": dict(Counter(r["spec"]["domain"] for r in kex)),
                        "ambiguous_kept_of_total": [sum(1 for r in kex if r["spec"]["senses"]),
                                                    sum(1 for r in ex if r["spec"]["senses"])],
                        "rejection_reasons": dict(Counter(x for r in ex for a in r["teacher"]["rejections"]
                                                          for x in a["reasons"] if isinstance(x, str))),
                        "first_attempt_pass": sum(1 for r in kex if r["teacher"]["attempts"] == 1)},
            "quiz": {"examples": len(qz), "kept": len(kqz),
                     "kept_by_count": dict(Counter(str(r["spec"]["question_count"] or "default 5") for r in kqz)),
                     "kept_by_difficulty": dict(Counter(str(r["spec"]["difficulty"]) for r in kqz)),
                     "questions": sum(len(json.loads(r["target"])["questions"]) for r in kqz),
                     "correct_index_positions": dict(sorted(positions.items())),
                     "rationale_support_mean": round(sum(r["measures"]["rationale_support"] for r in kqz) / len(kqz), 3)
                     if kqz else None,
                     "rejection_reasons": dict(Counter(x for r in qz for a in r["teacher"]["rejections"]
                                                       for x in a["reasons"] if isinstance(x, str)))},
            "rag": {"examples": len(rg), "kept": len(krg),
                    "kept_by_expect": dict(Counter(r["spec"]["expect"] for r in krg)),
                    "dropped_by_expect": dict(Counter(r["spec"]["expect"] for r in rg if not r["target"])),
                    "kept_by_category": dict(Counter(r["spec"]["category"] for r in krg)),
                    "refusal_share_of_kept": round(sum(1 for r in krg if r["spec"]["expect"] == "refuse") / len(krg), 3) if krg else None,
                    "second_opinion_used": sum(1 for r in krg if (r["measures"] or {}).get("auditor_second_opinion")),
                    "rejection_reasons": dict(Counter(x for r in rg for a in r["teacher"]["rejections"]
                                                      for x in a["reasons"] if isinstance(x, str)))},
        }

    # --- review sample (seeded, stratified) -------------------------------------------------------------
    rng = random.Random(SEED)
    sample = {"explain": [], "quiz": []}
    ktrain = [r for r in records.get("explain-train", []) if r["target"]]
    for style in teacher.STYLES:
        pool = [r for r in ktrain if r["spec"]["style"] == style and not r["spec"]["senses"]]
        sample["explain"] += rng.sample(pool, min(4, len(pool)))
    sample["explain"] += [r for r in ktrain if r["spec"]["senses"]][:5]
    sample["explain"] += [r for r in ktrain if r["spec"].get("kind") == "compare"][:2]
    kq = [r for r in records.get("quiz-train", []) if r["target"]]
    for diff in (None, "easy", "medium", "hard"):
        pool = [r for r in kq if r["spec"]["difficulty"] == diff]
        sample["quiz"] += rng.sample(pool, min(4, len(pool)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review-sample.json").write_text(json.dumps(
        {k: [{"id": r["id"], "spec": {x: r["spec"][x] for x in r["spec"] if x != "explanation"},
              "target": json.loads(r["target"])} for r in v] for k, v in sample.items()}, indent=1, ensure_ascii=False) + "\n")
    (OUT / "dataset-audit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("inventory", "duplicates")}, indent=1))
    print(json.dumps(report["distributions"], indent=1))


if __name__ == "__main__":
    main()
