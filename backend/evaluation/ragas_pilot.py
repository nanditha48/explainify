"""
RAGAS pilot (Phase 5, Stage 5): does RAGAS add genuine value here?

RAGAS is NOT a project dependency. It runs in a separate, throwaway virtual environment, because it
pulls in the OpenAI and LangChain client libraries, `instructor` and `datasets` (about 600 MB) that
Explainify doesn't otherwise need. Nothing here calls a paid service: the judge is the local
llama3.1, through Ollama's OpenAI-compatible endpoint (http://localhost:11434/v1).

    python3.12 -m venv /tmp/ragas-venv && /tmp/ragas-venv/bin/pip install ragas==0.4.4
    /tmp/ragas-venv/bin/python evaluation/ragas_pilot.py \
        --answers evaluation/results/phase5-stage5-answers-test.json --config phase5 --sample 20 \
        --json evaluation/results/phase5-stage5-ragas-pilot.json

It scores a fixed sample (every k-th answered row of round 1, so the sample is reproducible) with
RAGAS Faithfulness (the LLM splits the answer into statements, then judges each against the
retrieved contexts), and puts it next to what the run already measured for the same answers: the
production verifier, the independent NLI auditor and the deterministic key-fact check. It reads only
the saved answers: it does not import the app.

Known limitation, before any result: the RAGAS judge here is llama3.1, the SAME model that wrote the
answers, so its judgement is not independent; and an 8B model is a weak judge of its own JSON-heavy
judging prompts (parse failures are counted, not hidden).
"""

import argparse
import asyncio
import json
import time
from pathlib import Path


def sample_rows(report: dict, config: str, n: int) -> list[dict]:
    result = next(r for r in report["results"] if r["config"] == config)
    answered = [r for r in result["rows"] if r["run"] == 0 and r["response"].get("supported") is True
                and r.get("independent")]
    step = max(1, len(answered) // n)
    return answered[::step][:n]


async def score(rows: list[dict], model: str, base_url: str) -> list[dict]:
    from openai import AsyncOpenAI
    from ragas.llms.base import llm_factory
    from ragas.metrics.collections import Faithfulness

    llm = llm_factory(model, provider="openai", client=AsyncOpenAI(base_url=base_url, api_key="local-ollama"))
    metric = Faithfulness(llm=llm)
    out = []
    for row in rows:
        body = row["response"]
        started = time.perf_counter()
        try:
            result = await metric.ascore(user_input=row["question"], response=body["answer"],
                                         retrieved_contexts=[s["excerpt"] for s in body["sources"]])
            value, error = float(result.value), None
        except Exception as exc:  # parse failures of the judge are part of the finding
            value, error = None, type(exc).__name__
        ind = row["independent"]
        out.append({
            "case_id": row["case_id"], "seconds": round(time.perf_counter() - started, 1),
            "ragas_faithfulness": value, "ragas_error": error,
            "independent_supported_share": round(sum(c["verdict"] == "supported" for c in ind["claims"])
                                                 / len(ind["claims"]), 3) if ind["claims"] else None,
            "production_status": row.get("status"),
            "deterministic_correct": (row.get("score") or {}).get("correct"),
            "unsupported_numbers": (row.get("score") or {}).get("unsupported_numbers"),
        })
        print(f"  {row['case_id']}: ragas={value} ({out[-1]['seconds']}s) independent="
              f"{out[-1]['independent_supported_share']} correct={out[-1]['deterministic_correct']}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--config", default="phase5")
    parser.add_argument("--sample", type=int, default=20)
    parser.add_argument("--model", default="llama3.1")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    import ragas

    report = json.loads(args.answers.read_text())
    rows = sample_rows(report, args.config, args.sample)
    started = time.perf_counter()
    scored = asyncio.run(score(rows, args.model, args.base_url))
    ok = [s for s in scored if s["ragas_faithfulness"] is not None]
    both = [s for s in ok if s["independent_supported_share"] is not None]

    def agree(a, b):  # "fully faithful" by both measures, or by neither
        return sum((s[a] >= 0.999) == (s[b] >= 0.999) for s in both)

    summary = {
        "ragas_version": ragas.__version__, "judge": args.model, "sample": len(scored),
        "judge_failures": len(scored) - len(ok),
        "seconds_per_answer": round(sum(s["seconds"] for s in scored) / len(scored), 1) if scored else None,
        "mean_ragas_faithfulness": round(sum(s["ragas_faithfulness"] for s in ok) / len(ok), 3) if ok else None,
        "fully_faithful_agreement_with_independent_auditor": {"count": agree("ragas_faithfulness",
                                                                             "independent_supported_share"),
                                                              "of": len(both)},
        "wall_clock_min": round((time.perf_counter() - started) / 60, 1),
    }
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps({"source": str(args.answers), "summary": summary, "rows": scored}, indent=1))
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
