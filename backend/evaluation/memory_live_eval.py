"""
Live memory evaluation (Phase 5, Stage 5): memory behaviour that depends on the MODEL, measured with
the real llama3.1 through the real API (in-process, on the evaluation database).

    python -m evaluation.memory_live_eval [--repeat 2] [--seed 2000] [--json PATH]

  1. reference resolution: a topic, then a follow-up with a pronoun or opener ("Why does it need
     sunlight?"). Resolved if the explained topic names the earlier one (stem match). Topic changes
     ("Gravity" after "Photosynthesis") must be explained as typed: isolation.
  2. preference uptake: the same topics explained in a session that saved "examples from cooking"
     and in a control session with no preferences; uptake = share whose example or analogy mentions
     cooking, against the control's base rate.

Document follow-ups with memory on vs off are measured by answer_eval (--followups none /
conversation). Deterministic memory rules: evaluation/memory_scorecard.py.
"""

import argparse
import datetime
import json
import os
import tempfile
import time
from pathlib import Path

from evaluation import memory_set
from evaluation.answer_eval import _environment, _git, mentions
from evaluation.retrieval_eval import DEFAULT_DB

HEADER = "X-Explainify-Session"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    os.environ["EXPLAINIFY_DATABASE_URL"] = os.environ.get("EXPLAINIFY_EVAL_DATABASE_URL", DEFAULT_DB)
    os.environ["EXPLAINIFY_UPLOAD_DIR"] = tempfile.mkdtemp()
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    get_settings.cache_clear()
    from app.main import create_app

    settings = get_settings()
    started = time.perf_counter()
    refs, prefs = [], []
    with TestClient(create_app()) as client:
        def session(preference: bool) -> dict:
            h = {HEADER: client.post("/api/memory/session").json()["sessionToken"]}
            client.put("/api/memory/settings", json={"memoryEnabled": True}, headers=h)
            if preference:
                kind, value = memory_set.PREFERENCE
                assert client.post("/api/memory/preferences", json={"kind": kind, "value": value},
                                   headers=h).status_code == 201
            return h

        def explain(body: dict, h: dict) -> tuple[dict, float]:
            t = time.perf_counter()
            r = client.post("/api/explain", json=body, headers=h)
            return (r.json() if r.status_code == 200 else {"error": r.json(), "status": r.status_code}), \
                (time.perf_counter() - t) * 1000

        try:
            for run in range(args.repeat):
                settings.llm_seed = args.seed + run
                h = session(preference=False)
                for ref in memory_set.REFERENCES:
                    conversation = client.post("/api/conversations", json={"kind": "explain"}, headers=h).json()["id"]
                    explain({"topic": ref.first, "conversationId": conversation}, h)
                    body, ms = explain({"topic": ref.follow_up, "conversationId": conversation}, h)
                    topic = body.get("topic", "")
                    resolved = mentions(topic, ref.referent) if ref.referent else None
                    isolated = (not mentions(topic, [ref.first]) and body.get("followUp", {}).get("intent") is None) \
                        if not ref.should_rewrite else None
                    refs.append({"id": ref.id, "run": run, "ms": round(ms), "error": body.get("error"),
                                 "resolved": resolved, "isolated": isolated, "topic": topic,
                                 "based_on": (body.get("followUp") or {}).get("basedOn")})
                    client.delete(f"/api/conversations/{conversation}", headers=h)
                client.delete("/api/memory", headers=h)

                for with_pref in (True, False):
                    h = session(preference=with_pref)
                    for topic in memory_set.PREFERENCE_TOPICS:
                        body, ms = explain({"topic": topic, "style": "simple"}, h)
                        text = f"{body.get('example', '')} {body.get('analogy', '')}"
                        prefs.append({"topic": topic, "run": run, "with_preference": with_pref, "ms": round(ms),
                                      "error": body.get("error"), "personalised": body.get("personalised"),
                                      "mentions_cooking": mentions(text, memory_set.COOKING_TERMS)})
                    client.delete("/api/memory", headers=h)
                print(f"  round {run + 1}/{args.repeat} done", flush=True)
        finally:
            settings.llm_seed = None

    def rate(rows, key):
        values = [r[key] for r in rows if r[key] is not None and not r["error"]]
        return {"count": sum(values), "of": len(values), "rate": round(sum(values) / len(values), 3) if values else None}

    report = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"), "git": _git(), "environment": _environment(),
        "data_sha256": memory_set.sha256(), "repeat": args.repeat, "seeds": [args.seed + n for n in range(args.repeat)],
        "model": settings.model, "rewrite_enabled": settings.rewrite_enabled,
        "summary": {
            "reference_resolved": rate([r for r in refs if r["resolved"] is not None], "resolved"),
            "topic_change_isolated": rate([r for r in refs if r["isolated"] is not None], "isolated"),
            "unresolved_ids": sorted({r["id"] for r in refs if r["resolved"] is False}),
            "preference_uptake": rate([p for p in prefs if p["with_preference"]], "mentions_cooking"),
            "control_base_rate": rate([p for p in prefs if not p["with_preference"]], "mentions_cooking"),
            "marked_personalised": rate([p for p in prefs if p["with_preference"]], "personalised"),
            "errors": sum(bool(r["error"]) for r in refs + prefs),
        },
        # Topics here are the dataset's own (no user data); kept so a reader can check each verdict.
        "references": refs, "preferences": prefs,
        "wall_clock_min": round((time.perf_counter() - started) / 60, 1),
    }
    print(json.dumps(report["summary"], indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
