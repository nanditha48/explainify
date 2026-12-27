"""
Assemble the SFT dataset (Stage 6) from the teacher records:

    python -m training.scripts.prepare            # backend venv; no model calls

1. Keep records with a target, and RE-VALIDATE every target with the same checks (a record that
   was edited by hand or by a changed validator fails loudly here, not silently in training).
2. Deduplicate: identical inputs (system + user) keep the first; near-identical targets within a task
   (word Jaccard >= 0.9) keep the first.
3. Leakage checks, which fail the build: no TEST topic, Stage 6 test document title or test question
   appears in a train or validation input; the leakage audit (training/evaluation/leakage_audit.py)
   has been run, every flagged pair has a review, and no pair is an exact match with the Stage 6 test.
   Approved exclusions (datasets/exclusions.json, "applied") are removed and counted; the raw
   records are never edited.
4. Token lengths with the model's own tokenizer and chat template; an example longer than
   MAX_SEQ_LENGTH is dropped and counted (mlx-lm would otherwise truncate it silently).
5. Write datasets/sft/{train,valid}.jsonl in mlx-lm's chat format, one UNIQUE record per example:
   {"id", "task", "review", "messages": [system, user, assistant]} (mlx-lm reads "messages" and
   ignores the rest), the ids in the same order (*.ids.json), datasets/sft/sampling.json (per-task
   sampling weights, applied by scripts/train.py without duplicating records), and
   datasets/manifest.json with counts, drop reasons, review labels and SHA-256 hashes of every file.

Regenerated records (datasets/raw/explain-<split>-regenerated.jsonl, written by
`teacher explain --regenerate`) replace a dropped original of the same id; the original stays in its
file unchanged.

There is no sft/test.jsonl on purpose: the test set is never given to the trainer.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from app.schemas.documents import RagAnswerDraft
from training.datasets import rag_documents, rag_test, topics
from training.validators import check_explanation, check_quiz, jaccard

ROOT = Path(__file__).resolve().parents[1]
RAW, SFT = ROOT / "datasets" / "raw", ROOT / "datasets" / "sft"
MODEL_DIR = ROOT / "models" / "llama32-1b-explainify"
MAX_SEQ_LENGTH = 2048
TASKS = ("explain", "quiz", "rag")
SEED = 6
# Sampling weight per task in the TRAIN split (approved 2026-12-27): each RAG example is drawn three
# times per epoch because its assistant targets are short (about 3% of trained tokens otherwise).
SAMPLING_WEIGHTS = {"explain": 1, "quiz": 1, "rag": 3}
AUDIT = ROOT / "experiments" / "audit"
SOURCE_FILES = ["datasets/exclusions.json", "datasets/leakage_review.json", "experiments/audit/narrative-review.json",
                "experiments/audit/explain-review.json", "experiments/audit/rag-review.json", "experiments/audit/quiz-review.json", "datasets/topics.py", "datasets/rag_documents.py", "datasets/rag_test.py", "datasets/general_probe.py",
                "scripts/teacher.py", "validators.py"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def load(task: str, split: str) -> list[dict]:
    records = _read(RAW / f"{task}-{split}.jsonl")
    regenerated = {r["id"]: r for r in _read(RAW / f"{task}-{split}-regenerated.jsonl")}
    out = []
    for r in records:
        if r["id"] in regenerated:
            if r["target"] is not None:
                raise SystemExit(f"{r['id']}: regenerated, but the original was kept")
            r = regenerated.pop(r["id"])
        out.append(r)
    if regenerated:
        raise SystemExit(f"regenerated records without an original: {sorted(regenerated)}")
    return out


def review_labels() -> dict[str, str]:
    """What human-style review each kept example has had (all reviews: the assistant, not independent).
    Anything not listed is 'unreviewed'."""
    labels: dict[str, str] = {}
    for item in json.loads((AUDIT / "explain-review.json").read_text())["items"]:
        labels[item["id"]] = "reviewed (27-item sample)"
    for item in json.loads((AUDIT / "narrative-review.json").read_text())["items"]:
        labels[item["id"]] = "reviewed (bollywood/gossip review)"
    rag = json.loads((AUDIT / "rag-review.json").read_text())
    labels["__rag__"] = "reviewed (all kept non-refusal answers)"
    quiz = json.loads((AUDIT / "quiz-review.json").read_text())
    for q in quiz["train_sample"]["quizzes"]:
        labels[q] = "reviewed (12-quiz sample)"
    for qid in {x.split("#")[0] for x in quiz["train_flag_review"]["wrong_key"] + quiz["train_flag_review"]["contestable"]
                + quiz["train_flag_review"]["story_only"]}:
        labels.setdefault(qid, "partly reviewed (flagged questions only)")
    for n in range(19):
        labels[f"quiz-validation-{n:03d}"] = "reviewed (all validation quizzes)"
    assert rag["scope"]
    return labels


def review_of(r: dict, labels: dict[str, str]) -> str:
    if r["task"] == "rag":
        return "fixed production refusal" if (r.get("measures") or {}).get("rule") == "refusal" else labels["__rag__"]
    return labels.get(r["id"], "unreviewed")


def revalidate(r: dict) -> list[str]:
    if r["task"] == "explain":
        spec = r["spec"]
        return check_explanation(r["target"], spec["style"], tuple(tuple(g) for g in spec["senses"])).failures
    if r["task"] == "quiz":
        return check_quiz(r["target"], r["spec"]["question_count"]).failures
    RagAnswerDraft.model_validate_json(r["target"])
    return []


def leaks(user: str) -> list[str]:
    low = user.lower()
    found = [f"test topic: {t.text}" for t in topics.TEST if f"<topic>{t.text.lower()}</topic>" in low
             or f"topic: {t.text.lower()}\n" in low]
    found += [f"test document: {d.title}" for d in rag_test.DOCUMENTS if d.title.lower() in low or d.filename in low]
    found += [f"test question: {c.id}" for c in rag_test.CASES if f"<question>{c.question.lower()}</question>" in low]
    return found


def messages(r: dict) -> list[dict]:
    return [{"role": "system", "content": r["input"]["system"]}, {"role": "user", "content": r["input"]["user"]},
            {"role": "assistant", "content": r["target"]}]


def near_duplicate_target(r: dict, kept: list[dict]) -> bool:
    """Near-duplicate targets catch a teacher repeating itself. The fixed production refusal is the
    same string for different questions by design, so it is exempt (inputs are still deduplicated).
    Found in the Stage 6 audit: without the exemption, 20 of 21 train refusals were dropped."""
    if (r.get("measures") or {}).get("rule") == "refusal":
        return False
    return any(jaccard(r["target"], k["target"]) >= 0.9 for k in kept)


def leakage_gate() -> dict:
    path = ROOT / "experiments" / "audit" / "leakage-pairs.json"
    if not path.exists():
        raise SystemExit("Run the leakage audit first: python -m training.evaluation.leakage_audit")
    audit = json.loads(path.read_text())
    if audit["unreviewed"]:
        raise SystemExit(f"Leakage pairs without a review: {audit['unreviewed']}")
    confirmed = [p["key"] for p in audit["exact"] if "finetune_test" in (p["a"]["split"], p["b"]["split"])]
    if confirmed:
        raise SystemExit(f"Exact matches with the Stage 6 test: {confirmed}")
    return {"file": "experiments/audit/leakage-pairs.json", "sha256": sha256_bytes(path.read_bytes()),
            "embedding_model": audit["embedding_model"], "embedding_revision": audit["embedding_revision"],
            "sentence_transformers": audit["sentence_transformers"], "semantic_threshold": audit["threshold"],
            "exact_pairs": len(audit["exact"]), "semantic_pairs": len(audit["semantic"]),
            "exact_pairs_with_finetune_test": 0,
            "semantic_pairs_with_finetune_test": sum(1 for p in audit["semantic"] if "finetune_test" in (p["a"]["split"], p["b"]["split"])),
            "dispositions": dict(Counter(p["review"]["disposition"] for p in audit["exact"] + audit["semantic"]))}


def main() -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    exclusions = json.loads((ROOT / "datasets" / "exclusions.json").read_text())
    excluded_ids = {e["id"] for e in exclusions["applied"]}
    labels = review_labels()
    manifest: dict = {"splits": {}, "dropped": {}, "teacher": {}, "leakage": leakage_gate(),
                      "exclusions": {"applied": exclusions["applied"],
                                     "proposed_pending_approval": exclusions["proposed_pending_approval"]},
                      "counts": {}}
    for split, out_name in (("train", "train"), ("validation", "valid")):
        kept, dropped = [], Counter()
        before = 0
        seen_inputs: set[str] = set()
        for task in TASKS:
            records = load(task, split)
            manifest["teacher"][f"{task}-{split}"] = {
                "examples": len(records), "with_target": sum(1 for r in records if r["target"]),
                "rejection_reasons": dict(Counter(reason for r in records for a in r["teacher"]["rejections"]
                                                  for reason in a["reasons"] if isinstance(reason, str))),
                "attempts": sum(r["teacher"]["attempts"] for r in records)}
            task_kept: list[dict] = []
            for r in records:
                if not r["target"]:
                    dropped[f"{task}:teacher_never_passed"] += 1
                    continue
                before += 1
                if r["id"] in excluded_ids:
                    dropped[f"{task}:excluded"] += 1
                    continue
                if failures := revalidate(r):
                    raise SystemExit(f"{r['id']}: target fails re-validation {failures}")
                if found := leaks(r["input"]["user"]):
                    raise SystemExit(f"{r['id']}: test data leaked into {split}: {found}")
                key = r["input"]["system"] + "\x00" + r["input"]["user"]
                if key in seen_inputs:
                    dropped[f"{task}:duplicate_input"] += 1
                    continue
                if near_duplicate_target(r, task_kept):
                    dropped[f"{task}:near_duplicate_target"] += 1
                    continue
                tokens = tokenizer.apply_chat_template(messages(r), tokenize=True, return_dict=False)
                prompt = tokenizer.apply_chat_template(messages(r)[:-1], tokenize=True, add_generation_prompt=True,
                                                       return_dict=False)
                if len(tokens) > MAX_SEQ_LENGTH:
                    dropped[f"{task}:too_long"] += 1
                    continue
                seen_inputs.add(key)
                r["_tokens"], r["_prompt_tokens"] = len(tokens), len(prompt)
                task_kept.append(r)
            kept += task_kept
        random.Random(f"{SEED}-{split}").shuffle(kept)
        SFT.mkdir(parents=True, exist_ok=True)
        for r in kept:
            r["_review"] = review_of(r, labels)
        lines = [json.dumps({"id": r["id"], "task": r["task"], "review": r["_review"], "messages": messages(r)},
                            ensure_ascii=False) for r in kept]
        data = ("\n".join(lines) + "\n").encode()
        (SFT / f"{out_name}.jsonl").write_bytes(data)
        (SFT / f"{out_name}.ids.json").write_text(json.dumps([r["id"] for r in kept], indent=0) + "\n")
        target_tokens = [r["_tokens"] - r["_prompt_tokens"] for r in kept]
        manifest["splits"][split] = {
            "file": f"datasets/sft/{out_name}.jsonl", "sha256": sha256_bytes(data), "examples": len(kept),
            "by_task": dict(Counter(r["task"] for r in kept)),
            "review_by_task": {t: dict(Counter(r["_review"] for r in kept if r["task"] == t)) for t in TASKS},
            "regenerated": [r["id"] for r in kept if "regenerated" in r],
            "explain_by_style": dict(Counter(r["spec"]["style"] for r in kept if r["task"] == "explain")),
            "explain_by_kind": dict(Counter(r["spec"].get("kind", "plain") for r in kept if r["task"] == "explain")),
            "explain_ambiguous": sum(1 for r in kept if r["task"] == "explain" and r["spec"]["senses"]),
            "quiz_by_count": dict(Counter(str(r["spec"]["question_count"] or "default(5)") for r in kept if r["task"] == "quiz")),
            "quiz_by_difficulty": dict(Counter(str(r["spec"]["difficulty"]) for r in kept if r["task"] == "quiz")),
            "rag_by_expect": dict(Counter(r["spec"]["expect"] for r in kept if r["task"] == "rag")),
            "rag_second_opinion_used": sum(1 for r in kept if r["task"] == "rag" and r["measures"]
                                           and "auditor_second_opinion" in r["measures"]),
            "tokens": {"total": sum(r["_tokens"] for r in kept), "trained (assistant) tokens": sum(target_tokens),
                       "max_example": max(r["_tokens"] for r in kept), "mean_example": round(sum(r["_tokens"] for r in kept) / len(kept)),
                       "mean_target": round(sum(target_tokens) / len(kept))}}
        manifest["dropped"][split] = dict(dropped)
        manifest["counts"][split] = {"teacher_records": sum(manifest["teacher"][f"{t}-{split}"]["examples"] for t in TASKS),
                                     "with_target_before_exclusions": before,
                                     "excluded": sum(v for k, v in dropped.items() if k.endswith(":excluded")),
                                     "removed_as_duplicate_or_too_long": sum(v for k, v in dropped.items()
                                                                            if k.split(":")[1] in ("duplicate_input", "near_duplicate_target", "too_long")),
                                     "final": len(kept)}
    by_task = manifest["splits"]["train"]["by_task"]
    sampling = {"split": "train", "weights": SAMPLING_WEIGHTS,
                "how": "scripts/train.py lists each train example's index `weight` times; records are not duplicated",
                "unique_examples": sum(by_task.values()),
                "draws_per_epoch": sum(n * SAMPLING_WEIGHTS[t] for t, n in by_task.items()),
                "validation": "unweighted (each example once)"}
    (SFT / "sampling.json").write_text(json.dumps(sampling, indent=2) + "\n")
    manifest["sampling"] = {**sampling, "sha256": sha256_bytes((SFT / "sampling.json").read_bytes())}
    manifest["exclusion_counts"] = exclusions.get("counts")
    manifest["sources_sha256"] = {f: sha256_bytes((ROOT / f).read_bytes()) for f in SOURCE_FILES}
    manifest["test_inputs"] = {"explain_topics": len(topics.TEST), "explain_prompts": len(topics.TEST) * 5,
                               "quiz_sources_sha256": sha256_bytes((RAW / "quiz-sources-test.jsonl").read_bytes())
                               if (RAW / "quiz-sources-test.jsonl").exists() else None,
                               "finetune_test_lock": json.loads((ROOT / "datasets" / "LOCK.json").read_text())["sha256"]}
    manifest["max_seq_length"] = MAX_SEQ_LENGTH
    (ROOT / "datasets" / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: manifest[k] for k in ("counts", "dropped", "leakage")}, indent=2))


if __name__ == "__main__":
    main()
