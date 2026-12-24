"""
Read an answer_eval JSON (with --repeat rounds) and print the comparison tables and examples.
Nothing is re-run: every number comes from the saved rows.

    python -m evaluation.answer_report evaluation/results/phase5-stage1-answers-3rounds.json [--examples]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def fmt(r: dict) -> str:
    return f"{r['count']}/{r['of']} ({r['rate']:.1%})" if r["of"] else "n/a"


def spread(rounds: list[dict], path: tuple[str, ...]) -> str:
    values = []
    for rd in rounds:
        v = rd
        for p in path:
            v = v[p]
        values.append(v["count"] if isinstance(v, dict) else v)
    return f"{min(values)}–{max(values)}" if min(values) != max(values) else f"{values[0]} every round"


ROWS = [
    ("Answerable answered", ("answerable", "answered")),
    ("Answerable grounded (cited the evidence passage)", ("answerable", "grounded")),
    ("Unanswerable refused", ("unanswerable", "abstained")),
    ("Abstention precision", ("abstention", "precision")),
    ("Abstention recall", ("abstention", "recall")),
    ("Final-answer claims supported (audit)", ("claims_final_answers", "supported")),
    ("Final-answer claims unsupported (audit)", ("claims_final_answers", "unsupported")),
    ("Final-answer claims contradicted (audit)", ("claims_final_answers", "contradicted")),
    ("Citation coverage (claims tied to a credited source)", ("claims_final_answers", "citation_coverage")),
    ("Inline [n] citations", ("claims_final_answers", "inline_citations")),
    ("Citation correctness (credited source entails claim)", ("claims_final_answers", "citation_correctness")),
    ("Follow-ups: evidence given to the LLM", ("follow_up", "evidence_given")),
    ("Follow-ups: grounded", ("follow_up", "grounded")),
    ("Retry success (retried → supported)", ("retries", "success")),
]


def summary_table(results: list[dict]) -> None:
    names = [r["config"] for r in results]
    print("| Metric (all rounds) | " + " | ".join(f"{n} total | {n} per round" for n in names) + " |")
    print("|---|" + "---|---|" * len(names))
    for label, path in ROWS:
        cells = []
        for res in results:
            v = res["summary"]
            for p in path:
                v = v[p]
            cells += [fmt(v), spread(res["rounds"], path)]
        print(f"| {label} | " + " | ".join(cells) + " |")
    for res in results:
        s = res["summary"]
        print(f"\n{res['config']}: answerable statuses {s['answerable']['statuses']}")
        print(f"  unanswerable by reason {s['unanswerable']['by_reason']}; retries {s['retries']}")
        print(f"  first drafts (as the pipeline verified them): {s['claims_first_drafts']}")
        print(f"  final answers: statuses {s['claims_final_answers']['answer_status']}, "
              f"evidence_from {s['claims_final_answers']['evidence_from']}")
        print(f"  follow-ups {s['follow_up']['decisions']} rejected_for {s['follow_up']['rejected_for']}; "
              f"controls left alone {s['controls']['left_alone']}/{s['controls']['n']}")
        print(f"  LLM calls/question {s['llm_calls_mean']}, errors {s['errors']}")
        lat = s["latency_ms"]
        print(f"  latency all {lat['all']} answerable {lat['answerable']} unanswerable {lat['unanswerable']} "
              f"follow-up {lat['follow_up']}")
        print("  stages (ms): " + ", ".join(f"{k} p50 {v['p50']:.0f} / p95 {v['p95']:.0f} (n={v['n']})"
                                           for k, v in lat["stages"].items()))


def per_question(results: list[dict]) -> None:
    by = {res["config"]: res for res in results}
    if not {"phase4", "phase5"} <= set(by):
        return
    table: dict[tuple[str, str], dict] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for name, res in by.items():
        for r in res["rows"]:
            key = (r["group"], r["question"])
            cell = table[key][name]
            cell[0] += 1
            cell[1] += bool(r["supported"])
            cell[2] += bool(r.get("grounded"))
    print("\nPer question, answered/grounded out of rounds (only where phase4 and phase5 differ):")
    print("| Group | Question | Phase 4 answered · grounded | Phase 5 answered · grounded |")
    print("|---|---|---|---|")
    for (group, q), cells in table.items():
        a, b = cells["phase4"], cells["phase5"]
        if a[1:] != b[1:]:
            print(f"| {group} | {q} | {a[1]}/{a[0]} · {a[2]}/{a[0]} | {b[1]}/{b[0]} · {b[2]}/{b[0]} |")


def examples(results: list[dict]) -> None:
    res = next((r for r in results if r["config"] == "phase5"), None)
    if not res:
        return
    print("\nExamples (phase5):")
    shown: dict[str, int] = defaultdict(int)

    def show(kind: str, r: dict, limit: int = 2) -> None:
        if shown[kind] >= limit:
            return
        shown[kind] += 1
        body, trace = r["response"], r["response"].get("trace") or {}
        print(f"\n--- {kind}: [{r['group']}, round {r['run'] + 1}] {r['question']}")
        rw = trace.get("rewrite") or {}
        if rw.get("decision") not in (None, "disabled", "no_history", "not_needed"):
            print(f"    rewrite {rw.get('decision')} ({rw.get('rejectedFor')}): candidate={rw.get('candidate')!r} "
                  f"dropped={rw.get('droppedTerms')} new={rw.get('newTerms')}")
        for a in trace.get("attempts") or []:
            print(f"    attempt {a['attempt']}: {a['status']}  answer={a['answer'][:220]!r}")
            for c in a.get("claims") or []:
                if c["verdict"] != "skipped":
                    print(f"        [{c['verdict']}] e={c['entailment']} c={c['contradiction']} "
                          f"from={c['evidenceFrom']}{c['evidence']} fab={c['fabricated']}: {c['text'][:150]}")
        v = body.get("verification") or {}
        print(f"    final: {v.get('status')}/{v.get('reason')} missing={v.get('missingTerms')} "
              f"partialRejected={trace.get('partialRejected')} grounded={r.get('grounded')} "
              f"answer={body.get('answer', '')[:200]!r}")

    for r in res["rows"]:
        trace = r["response"].get("trace") or {}
        status, reason = r["status"], r["reason"]
        if status == "supported" and r["retries"]:
            show("successful retry", r)
        elif status == "supported" and r["group"] == "answerable":
            show("verified first time", r, 1)
        elif status == "partial":
            show("partial answer", r)
        elif reason == "failed_verification":
            show("rejected after retry (failed_verification)", r, 6)
        elif reason == "model_abstained" and r["group"] == "answerable":
            show("model abstained on an answerable question", r, 3)
        elif reason == "not_in_document":
            show("coverage abstention", r, 1)
        if (trace.get("rewrite") or {}).get("decision") == "rejected":
            show("rewrite rejected", r, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.path.read_text())
    results = report["results"] if isinstance(report, dict) else report
    if isinstance(report, dict):
        print(f"started {report['started']}, repeat {report['repeat']}, git {report['git']}, "
              f"wall clock {report.get('wall_clock_min')} min, data: {report['data']}\n")
    summary_table(results)
    per_question(results)
    if args.examples:
        examples(results)


if __name__ == "__main__":
    main()
