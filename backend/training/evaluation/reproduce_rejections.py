"""
Reproduce rejected explanation attempts so they can be read (Phase 5, Stage 6 dataset audit).

The explanation teacher stored only the rejection REASONS, not the rejected text. This regenerates
each rejected attempt with the same teacher model, prompt, guidance and seed, re-runs the same
validator, and records the raw output, the recomputed failures and whether they match the stored
ones. Read-only with respect to the datasets: it writes only experiments/audit/rejected-explanations.json.

Ollama with a fixed seed is normally, but not guaranteed to be, deterministic, so a reproduced text
is evidence about the rejected attempt only when its recomputed failures match the stored ones.

    PYTHONPATH=. .venv/bin/python -m training.evaluation.reproduce_rejections
"""

import asyncio
import json
from pathlib import Path

import httpx


from app.prompts.explanation_prompts import build_explanation_prompt
from app.schemas.explanation import ExplanationDraft, ExplanationStyle
from app.services.llm_service import LLMError, OllamaClient
from training.scripts.teacher import TEACHER_MODEL, _raw, _with_guidance, explanation_guidance, ollama_digest
from training.validators import check_explanation

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
OUT = ROOT / "experiments" / "audit" / "rejected-explanations.json"


def targets() -> list[tuple[dict, dict]]:
    """Every rejected attempt of every dropped example, plus rejected attempts that mention
    datamark_leak in examples that were later kept."""
    out = []
    for split in ("train", "validation"):
        for line in (RAW / f"explain-{split}.jsonl").open():
            r = json.loads(line)
            rej = r["teacher"]["rejections"]
            if r["target"] is None:
                out += [(r, a) for a in rej]
            else:
                out += [(r, a) for a in rej if "datamark_leak" in a["reasons"]]
    return out


async def main() -> None:
    todo = targets()
    digest = ollama_digest(TEACHER_MODEL)
    print(f"{len(todo)} rejected attempts to reproduce (teacher {TEACHER_MODEL} {digest})", flush=True)
    results = []
    async with httpx.AsyncClient(base_url="http://localhost:11434") as http:
        client = OllamaClient(http, model=TEACHER_MODEL, timeout_seconds=300)
        schema = ExplanationDraft.model_json_schema()
        for n, (r, attempt) in enumerate(todo, 1):
            s = r["spec"]
            student = build_explanation_prompt(s["topic"], ExplanationStyle(s["style"]), s["extra"])
            assert student.user == r["input"]["user"], f"{r['id']}: production prompt changed since generation"
            teacher = _with_guidance(student, explanation_guidance(s["style"], bool(s["senses"])))
            try:
                raw = await _raw(client, teacher, schema, attempt["seed"])
                failures = check_explanation(raw, s["style"], tuple(tuple(g) for g in s["senses"])).failures
            except LLMError as exc:
                raw, failures = None, [type(exc).__name__]
            match = sorted(failures) == sorted(attempt["reasons"])
            results.append({"id": r["id"], "split": r["split"], "style": s["style"], "kind": s["kind"],
                            "topic": s["topic"], "senses": s["senses"], "kept_later": r["target"] is not None,
                            "seed": attempt["seed"], "stored_reasons": attempt["reasons"],
                            "reproduced_reasons": failures, "reasons_match": match, "raw": raw})
            print(f"  [{n}/{len(todo)}] {r['id']} seed {attempt['seed']}: stored {attempt['reasons']} "
                  f"reproduced {failures} {'MATCH' if match else 'DIFFERENT'}", flush=True)
    OUT.write_text(json.dumps({"teacher": TEACHER_MODEL, "digest": digest,
                               "matched": sum(x["reasons_match"] for x in results),
                               "attempts": len(results), "results": results}, indent=2, ensure_ascii=False))
    print(f"matched {sum(x['reasons_match'] for x in results)}/{len(results)}; wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
