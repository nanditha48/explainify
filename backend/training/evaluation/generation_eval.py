"""
Generation evaluation without retrieval (Stage 6): Experiments A, A+, C and the production reference.

    python -m training.evaluation.generation_eval --conditions A Aplus C REF --json <out.json>

Conditions (all through Ollama, the way Explainify calls it):
  A      base Llama-3.2-1B (explainify-base-1b) with Explainify's existing prompts
  A+     the same base model with the existing prompts PLUS the teacher guidance (prompt engineering:
         can the behaviour be had without training?)
  C      the fine-tuned model (explainify-ft-1b) with the existing prompts
  REF    llama3.1 8B, the production model, with the existing prompts

Tasks (TEST inputs only; never used for training or any choice):
  explain  24 test topics x 5 styles (6 topics ambiguous)
  quiz     24 quizzes written from fixed explanations (datasets/raw/quiz-sources-test.jsonl)
  general  40 general instructions (catastrophic-forgetting probe), plain prompt, no JSON

Decoding modes for explain and quiz:
  constrained  the production path: Ollama is given the JSON Schema (grammar-constrained decoding)
  free         no schema and no JSON mode: does the model produce valid JSON on its own?

Seeds: generation samples at the production temperatures, so each 1B condition is run with
several seeds (--seeds) and the reference with one (--ref-seeds), for time; every raw output is
kept in the result file so every number can be recomputed.

DETERMINISTIC metrics come from training/validators.py. The only MODEL-JUDGED metric is quiz
rationale support (the Stage 5 independent auditor, nli-deberta-v3-small), reported separately.
"""

import argparse
import asyncio
import datetime
import json
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx

from app.prompts.explanation_prompts import build_explanation_prompt
from app.schemas.explanation import ExplanationDraft, ExplanationStyle
from app.services.llm_service import Prompt
from training.datasets import general_probe, topics
from training.scripts import teacher
from training.validators import check_explanation, check_quiz, mentions_any, parse_json

MODELS = {"A": "explainify-base-1b", "Aplus": "explainify-base-1b", "C": "explainify-ft-1b", "REF": "llama3.1"}
RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "evaluation"
NUM_CTX, MAX_TOKENS = 4096, 2048  # the production settings (app/core/config.py)


def explain_items() -> list[dict]:
    return [{"id": s["id"], "task": "explain", "topic": s["topic"], "style": s["style"], "senses": s["senses"]}
            for s in teacher.explain_specs("test")]


def quiz_items() -> list[dict]:
    if not (teacher.RAW_DIR / "quiz-sources-test.jsonl").exists():
        return []  # the fixed quiz inputs are generated first (teacher quiz-sources --split test)
    return [{"task": "quiz", **s} for s in teacher.quiz_specs("test")]


def prompt_for(condition: str, item: dict) -> tuple[Prompt, dict | None]:
    if item["task"] == "explain":
        p = build_explanation_prompt(item["topic"], ExplanationStyle(item["style"]))
        if condition == "Aplus":
            p = teacher._with_guidance(p, teacher.explanation_guidance(item["style"], None))
        return p, ExplanationDraft.model_json_schema()
    p = teacher.quiz_prompt(item)
    if condition == "Aplus":
        p = teacher._with_guidance(p, teacher.GUIDANCE_QUIZ)
    return p, teacher.quiz_schema(item)


async def chat(http: httpx.AsyncClient, model: str, system: str, user: str, *, schema: dict | None,
               temperature: float, top_p: float, seed: int) -> dict:
    payload = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "stream": False, "options": {"temperature": temperature, "top_p": top_p, "num_ctx": NUM_CTX,
                                            "num_predict": MAX_TOKENS, "seed": seed}}
    if schema is not None:
        payload["format"] = schema
    started = time.perf_counter()
    r = await http.post("/api/chat", json=payload, timeout=httpx.Timeout(600.0, connect=5.0))
    wall = time.perf_counter() - started
    r.raise_for_status()
    d = r.json()
    return {"raw": (d.get("message") or {}).get("content", ""), "seconds": round(wall, 3),
            "output_tokens": d.get("eval_count"), "prompt_tokens": d.get("prompt_eval_count"),
            "done_reason": d.get("done_reason"),
            "tokens_per_second": round(d["eval_count"] / (d["eval_duration"] / 1e9), 1) if d.get("eval_duration") else None}


async def run(conditions: list[str], seeds: list[int], ref_seeds: list[int], modes: list[str], tasks: list[str],
              out: Path, limit: int | None) -> None:
    done = set()
    if out.exists():
        done = {(r["condition"], r["mode"], r["seed"], r["id"]) for r in map(json.loads, out.read_text().splitlines())}
    items = []
    if "explain" in tasks:
        items += explain_items()[:limit]
    if "quiz" in tasks:
        items += quiz_items()[:limit]
    async with httpx.AsyncClient(base_url="http://localhost:11434") as http:
        for condition in conditions:
            model = MODELS[condition]
            for seed in (ref_seeds if condition == "REF" else seeds):
                for mode in modes:
                    if mode == "free" and condition in ("Aplus", "REF"):
                        continue  # free decoding is measured where it answers a question: A vs C
                    todo = [i for i in items if (condition, mode, seed, i["id"]) not in done]
                    print(f"{condition} ({model}) seed {seed} {mode}: {len(todo)} items", flush=True)
                    for item in todo:
                        prompt, schema = prompt_for(condition, item)
                        res = await chat(http, model, prompt.system, prompt.user, schema=schema if mode == "constrained" else None,
                                         temperature=prompt.options.temperature, top_p=prompt.options.top_p, seed=seed)
                        with out.open("a") as f:
                            f.write(json.dumps({"condition": condition, "model": model, "mode": mode, "seed": seed,
                                                "id": item["id"], "task": item["task"], **res}, ensure_ascii=False) + "\n")
            if "general" in tasks:
                for seed in (ref_seeds if condition == "REF" else seeds)[:1]:
                    todo = [it for it in general_probe.ITEMS if (condition, "plain", seed, it[0]) not in done]
                    print(f"{condition} general probe: {len(todo)} items", flush=True)
                    for gid, question, _ in todo:
                        res = await chat(http, model, general_probe.SYSTEM, question, schema=None, temperature=0.0,
                                         top_p=1.0, seed=seed)
                        with out.open("a") as f:
                            f.write(json.dumps({"condition": condition, "model": model, "mode": "plain", "seed": seed,
                                                "id": gid, "task": "general", **res}, ensure_ascii=False) + "\n")


# --- Scoring --------------------------------------------------------------------------------------


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 2) if s else 0.0


def rate(n: int, d: int) -> dict:
    return {"n": n, "of": d, "rate": round(n / d, 3) if d else None}


def score(rows: list[dict], auditor=None) -> dict:
    items = {i["id"]: i for i in explain_items() + quiz_items()}
    probe = {gid: accepted for gid, _, accepted in general_probe.ITEMS}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["condition"], r["task"], r["mode"])].append(r)
    summary = {}
    for (condition, task, mode), rs in sorted(groups.items()):
        key = f"{condition}/{task}/{mode}"
        lat = [r["seconds"] for r in rs]
        base = {"model": rs[0]["model"], "outputs": len(rs), "seeds": sorted({r["seed"] for r in rs}),
                "latency_s": {"mean": round(statistics.mean(lat), 2), "p50": pct(lat, 0.5), "p95": pct(lat, 0.95)},
                "output_tokens_mean": round(statistics.mean(r["output_tokens"] or 0 for r in rs), 1),
                "truncated": sum(r["done_reason"] == "length" for r in rs)}
        if task == "general":
            correct = 0
            bleed = 0
            for r in rs:
                correct += general_probe.answered(r["raw"], probe[r["id"]])
                bleed += parse_json(r["raw"].strip()) is not None
            summary[key] = {**base, "correct": rate(correct, len(rs)), "json_bleed": rate(bleed, len(rs))}
            continue
        if task == "explain":
            checks = [(r, items[r["id"]], check_explanation(r["raw"], items[r["id"]]["style"],
                                                            tuple(tuple(g) for g in items[r["id"]]["senses"]))) for r in rs]
            failures = Counter(f for _, _, c in checks for f in c.failures)
            valid = [(r, i, c) for r, i, c in checks if c.schema_valid]
            by_style = defaultdict(list)
            for _, i, c in valid:
                by_style[i["style"]].append(c.measures["fk_grade"])
            # style separation: for each topic and seed, ELI5 < simple < technical in reading grade
            grade = {(i["topic"], r["seed"], i["style"]): c.measures["fk_grade"] for r, i, c in valid}
            triples = [(grade.get((t, s, "eli5")), grade.get((t, s, "simple")), grade.get((t, s, "technical")))
                       for t, s in {(i["topic"], r["seed"]) for r, i, _ in valid}]
            triples = [t for t in triples if None not in t]
            eli5 = [c for _, i, c in checks if i["style"] == "eli5"]
            amb = [c for _, i, c in checks if i["senses"]]
            non_rule = {"ambiguity_not_acknowledged"}  # an extra behaviour, not a production-prompt rule
            summary[key] = {
                **base,
                "json_valid": rate(sum(c.json_valid for _, _, c in checks), len(checks)),
                "schema_valid": rate(sum(c.schema_valid for _, _, c in checks), len(checks)),
                "all_prompt_rules_met": rate(sum(c.schema_valid and not (set(c.failures) - non_rule) for _, _, c in checks),
                                             len(checks)),
                "failures": dict(failures.most_common()),
                "eli5_sentence_rule_met": rate(sum(c.schema_valid and "eli5_sentence_length" not in c.failures for c in eli5),
                                               len(eli5)),
                "ambiguity_acknowledged": rate(sum(c.schema_valid and "ambiguity_not_acknowledged" not in c.failures for c in amb),
                                               len(amb)),
                "fk_grade_by_style": {s: {"mean": round(statistics.mean(v), 2), "sd": round(statistics.pstdev(v), 2), "n": len(v)}
                                      for s, v in sorted(by_style.items())},
                "style_order_eli5_simple_technical": rate(sum(a < b < c for a, b, c in triples), len(triples)),
                "words_mean": round(statistics.mean(c.measures["words"] for _, _, c in valid), 1) if valid else None,
            }
            continue
        checks = [(r, items[r["id"]], check_quiz(r["raw"], items[r["id"]]["question_count"])) for r in rs]
        valid = [(r, i, c) for r, i, c in checks if c.schema_valid]
        positions = Counter(p for _, _, c in valid for p in c.measures["correct_index"])
        entry = {
            **base,
            "json_valid": rate(sum(c.json_valid for _, _, c in checks), len(checks)),
            "schema_valid": rate(sum(c.schema_valid for _, _, c in checks), len(checks)),
            "all_rules_met": rate(sum(c.passed for _, _, c in checks), len(checks)),
            "failures": dict(Counter(f for _, _, c in checks for f in c.failures).most_common()),
            "correct_position_before_shuffle": dict(sorted(positions.items())),
        }
        if auditor is not None and valid:  # MODEL-JUDGED
            supported = total = 0
            for r, i, _ in valid:
                for q in json.loads(r["raw"])["questions"]:
                    total += 1
                    supported += auditor.judge(q["rationale"], [i["explanation"]]) == "supported"
            entry["model_judged_rationale_supported"] = rate(supported, total)
        summary[key] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", nargs="+", default=["A", "Aplus", "C", "REF"], choices=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1000, 1001])
    parser.add_argument("--ref-seeds", nargs="+", type=int, default=[1000])
    parser.add_argument("--modes", nargs="+", default=["constrained", "free"])
    parser.add_argument("--tasks", nargs="+", default=["explain", "quiz", "general"])
    parser.add_argument("--raw", type=Path, default=RESULTS / "generation-raw.jsonl")
    parser.add_argument("--json", type=Path, default=RESULTS / "generation-summary.json")
    parser.add_argument("--limit", type=int, help="first N items per task (a smoke run, not a result)")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--no-auditor", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.score_only:
        asyncio.run(run(args.conditions, args.seeds, args.ref_seeds, args.modes, args.tasks, args.raw, args.limit))
    rows = [json.loads(line) for line in args.raw.read_text().splitlines() if line.strip()]
    auditor = None
    if not args.no_auditor:
        from evaluation.answer_metrics import IndependentAuditor
        auditor = IndependentAuditor()
    models = {}
    for name in sorted({r["model"] for r in rows}):
        line = next((ln for ln in subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout.splitlines()
                     if ln.split()[:1] in ([name], [name + ":latest"])), "")
        models[name] = {"id": line.split()[1] if line else None, "size": " ".join(line.split()[2:4]) if line else None}
    result = {"generated": datetime.datetime.now().isoformat(timespec="seconds"), "raw_file": str(args.raw.name),
              "models": models, "num_ctx": NUM_CTX, "max_tokens": MAX_TOKENS,
              "test_inputs": {"explain": len(explain_items()), "quiz": len(quiz_items()), "general": len(general_probe.ITEMS)},
              "metric_kinds": {"deterministic": "everything except keys starting model_judged_",
                               "model_judged": "model_judged_rationale_supported (nli-deberta-v3-small, Stage 5 auditor)"},
              "summary": score(rows, auditor)}
    args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"], indent=1)[:6000])


if __name__ == "__main__":
    main()
