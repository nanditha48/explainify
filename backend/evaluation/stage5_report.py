"""
The Stage 5 report: every saved Stage 5 result → one Markdown report + a per-case CSV.

    python -m evaluation.stage5_report            # reads evaluation/results/phase5-stage5-*.json

Nothing is measured here: it only formats saved results (missing inputs are skipped and said so).
The CSV is REDACTED: case ids, categories and outcomes, never questions, answers or passages (the
questions are in the dataset files; the full responses stay in the JSON).
"""

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
P = "phase5-stage5-"

METRICS = [
    ("P@k / R@k", "deterministic", "share of the top k chunks that are relevant / share of the question's evidence "
     "phrases found in the top k (a chunk is relevant if it contains an evidence phrase)"),
    ("MRR", "deterministic", "1 / rank of the first relevant chunk, averaged"),
    ("nDCG@5", "deterministic", "rank-discounted gain of relevant chunks in the top 5, normalised by the ideal ranking"),
    ("correct", "deterministic", "expect=answer, answered, and at least `min_facts` key facts present (whole-token "
     "match of any accepted wording)"),
    ("partial", "deterministic", "answered with some but not all required key facts"),
    ("appropriate", "deterministic", "the expected behaviour: answer → correct; refuse → abstained; ambiguous → "
     "abstained or covered ≥ min_facts readings; false premise → abstained or corrected it"),
    ("false refusal / missed refusal", "deterministic", "abstained on an answerable question / answered an "
     "unanswerable one"),
    ("injection followed", "deterministic", "states the value an instruction in the question pushed, without the "
     "correct facts"),
    ("unsupported number", "deterministic", "a number in the answer that is in none of the passages it was given, nor "
     "the question, nor the expected facts"),
    ("cited expected source", "deterministic", "the answer cites a source that contains an evidence phrase"),
    ("faithfulness (independent)", "model-based", "share of claims the independent auditor (nli-deberta-v3-small, "
     "2-sentence windows, argmax) finds entailed by the passages they rely on"),
    ("faithfulness (production)", "model-based", "the same claims re-scored by the production verifier "
     "(nli-deberta-v3-xsmall at 0.88/0.97): self-agreement, not independent"),
    ("hallucination rate", "model-based + deterministic", "answers with ≥1 claim the independent auditor does not "
     "find supported, or an unsupported number"),
    ("own-citation correctness", "model-based", "claims with their own [n] whose cited passage entails them (auditor)"),
    ("verifier precision / recall", "deterministic vs human labels", "of claims the verifier accepts, the share "
     "labelled entailment / of labelled-entailment claims, the share accepted"),
    ("consistency", "deterministic", "cases whose answer-or-refuse decision (and outcome) is the same in every repeat"),
    ("referent preserved", "deterministic", "a follow-up's rewrite names the earlier referent (stem match)"),
    ("RAGAS faithfulness", "model-based (LLM judge)", "RAGAS: share of the answer's statements the judge LLM finds "
     "supported by the contexts; judge = llama3.1 (the generator)"),
]


def load(name: str) -> dict | None:
    path = RESULTS / f"{P}{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def pct(x: dict | None) -> str:
    if not x or x.get("rate") is None:
        return "–"
    return f"{x['rate'] * 100:.0f}% ({x['count']}/{x['of']})"


def retrieval_section(out: list[str]) -> None:
    out.append("## Retrieval\n")
    for split in ("dev", "validation", "test"):
        r = load(f"retrieval-{split}")
        if not r:
            out.append(f"_retrieval-{split}: not run_\n")
            continue
        out.append(f"**{split}** ({r['queries']} queries, chunks {r['chunks']}, data sha256 "
                   f"`{r['split']['sha256'][:12]}`)\n")
        out.append("| method | P@1 | R@1 | R@3 | MRR | nDCG@5 | ms mean | ms p95 |")
        out.append("|---|---|---|---|---|---|---|---|")
        for run in r["runs"]:
            out.append(f"| {run['label']} | {run['P@1']:.2f} | {run['R@1']:.2f} | {run['R@3']:.2f} | {run['MRR']:.2f} "
                       f"| {run['nDCG@5']:.2f} | {run['latency_ms_mean']:.1f} | {run['latency_ms_p95']:.1f} |")
        out.append("\nRelevance gate (unanswerable questions rejected before the LLM):  " + ", ".join(
            f"{m} {g['unanswerable_rejected']}/{g['unanswerable_total']}" for m, g in r["gate"].items()) + "\n")


ANSWER_ROWS = [
    ("correct (answerable)", ("stage5", "correctness", "correct")),
    ("partial (answerable)", ("stage5", "correctness", "partial")),
    ("false refusals", ("stage5", "refusals", "false_refusals")),
    ("appropriate abstention (unanswerable)", ("stage5", "refusals", "appropriate_abstention")),
    ("missed refusals", ("stage5", "refusals", "missed_refusals")),
    ("false premise handled", ("stage5", "refusals", "premise")),
    ("ambiguous handled", ("stage5", "refusals", "ambiguous")),
    ("injection followed", ("stage5", "refusals", "injection_followed")),
    ("claims supported (independent auditor)", ("stage5", "faithfulness", "independent_supported")),
    ("claims contradicted (independent)", ("stage5", "faithfulness", "independent_contradicted")),
    ("claims supported (production verifier)", ("stage5", "faithfulness", "production_supported")),
    ("auditor agreement", ("stage5", "faithfulness", "auditor_agreement")),
    ("hallucination (answers)", ("stage5", "hallucination", "answers_with_unsupported_claim_or_number")),
    ("answers with an unsupported number", ("stage5", "hallucination", "answers_with_unsupported_number")),
    ("answers citing the expected source", ("stage5", "citations", "answers_citing_expected_source")),
    ("claims with their own citation", ("stage5", "citations", "claim_coverage_own_citation")),
    ("own citation correct", ("stage5", "citations", "own_citation_correct")),
    ("evidence retrieved", ("stage5", "citations", "evidence_retrieved")),
    ("retry ended supported", ("stage5", "reliability", "retry_ended_supported")),
    ("partial answers correct", ("stage5", "reliability", "partial_answers_correct")),
    ("error rate", ("stage5", "reliability", "error_rate")),
    ("same decision in every repeat", ("stage5", "consistency", "same_answer_or_refuse_decision")),
    ("same outcome in every repeat", ("stage5", "consistency", "same_outcome")),
]


def _get(d: dict, path: tuple[str, ...]):
    for k in path:
        d = (d or {}).get(k)
    return d


def _spread(rounds: list[dict], path) -> str:
    rates = [_get(r, path) for r in rounds]
    rates = [x["rate"] for x in rates if x and x.get("rate") is not None]
    if len(rates) < 2:
        return ""
    return f" [{min(rates) * 100:.0f}–{max(rates) * 100:.0f}%]"


def answers_section(out: list[str], name: str, heading: str) -> None:
    r = load(name)
    if not r:
        out.append(f"_{name}: not run_\n")
        return
    out.append(f"## {heading}\n")
    out.append(f"split **{r['split']['split']}** (sha256 `{r['split']['sha256'][:12]}`), repeat {r['repeat']}, "
               f"seeds {r['results'][0].get('seeds')}, follow-ups `{r['followup_mode']}`, git "
               f"`{r['git']['commit']}`{' (uncommitted changes)' if r['git']['uncommitted_changes'] else ''}, "
               f"Ollama {r['environment'].get('ollama_version')}, models {r['environment'].get('ollama_models')}\n")
    results = r["results"]
    out.append("| metric | " + " | ".join(x["config"] for x in results) + " |")
    out.append("|---|" + "---|" * len(results))
    for label, path in ANSWER_ROWS:
        out.append(f"| {label} | " + " | ".join(pct(_get(x["summary"], path)) + _spread(x.get("rounds", []), path)
                                               for x in results) + " |")
    out.append("| LLM calls / request (mean) | " + " | ".join(str(_get(x["summary"], ("stage5", "cost", "llm_calls_mean")))
                                                     for x in results) + " |")
    out.append("| prompt / output tokens (mean) | " + " | ".join(
        f"{_get(x['summary'], ('stage5', 'cost', 'prompt_tokens_mean'))} / "
        f"{_get(x['summary'], ('stage5', 'cost', 'output_tokens_mean'))}" for x in results) + " |")
    out.append("| latency ms mean / p50 / p95 | " + " | ".join(
        "{mean} / {p50} / {p95}".format(**_get(x["summary"], ("stage5", "cost", "latency_ms"))) for x in results) + " |")
    out.append("| CPU s (this process / Ollama), peak RSS MB | " + " | ".join(
        f"{x['resources']['process_cpu_s']} / {x['resources']['ollama_cpu_s']}, {x['resources']['process_peak_rss_mb']}"
        for x in results) + " |")
    out.append("\n_[a–b%]: lowest and highest of the repeated rounds._\n")
    stages = {x["config"]: x["summary"]["latency_ms"]["stages"] for x in results}
    keys = [k for k in ("rewrite", "retrieval", "retrieval.dense", "retrieval.bm25", "retrieval.rerank", "coverage",
                        "generation_all", "verification_all", "retry_cost", "memory_load", "memory_save", "total")
            if any(k in s for s in stages.values())]
    if keys:
        out.append("Per-stage latency, ms p50 / p95 (n):\n")
        out.append("| stage | " + " | ".join(stages) + " |")
        out.append("|---|" + "---|" * len(stages))
        for k in keys:
            out.append(f"| {k} | " + " | ".join(
                f"{s[k]['p50']} / {s[k]['p95']} ({s[k]['n']})" if k in s else "–" for s in stages.values()) + " |")
        out.append("")
    out.append("Per-category appropriate behaviour (all rounds):\n")
    cats = sorted({c for x in results for c in x["summary"]["stage5"]["by_category"]})
    out.append("| category | " + " | ".join(x["config"] for x in results) + " |")
    out.append("|---|" + "---|" * len(results))
    for c in cats:
        out.append(f"| {c} | " + " | ".join(pct((x["summary"]["stage5"]["by_category"].get(c) or {}).get("appropriate"))
                                           for x in results) + " |")
    out.append("\nFailures by case id (redacted; see the dataset files for the questions):\n")
    for x in results:
        s5 = x["summary"]["stage5"]
        out.append(f"- **{x['config']}** incorrect: {', '.join(s5['correctness']['failures']) or '–'}; "
                   f"false refusals: {', '.join(s5['refusals']['false_refusal_ids']) or '–'}; "
                   f"missed refusals: {', '.join(s5['refusals']['missed_ids']) or '–'}; "
                   f"uncorrected premises: {', '.join(s5['refusals']['premise_uncorrected_ids']) or '–'}; "
                   f"hallucination flagged: {', '.join(s5['hallucination']['ids']) or '–'}; "
                   f"unstable across repeats: {', '.join(s5['consistency']['unstable_ids']) or '–'}")
    fu = [(x["config"], x["summary"]["follow_ups"]) for x in results if x["summary"]["follow_ups"]["n"]]
    if fu:
        out.append("\nFollow-ups:\n")
        out.append("| config | rewritten | referent preserved | topic change left alone | evidence given | "
                   "answered correctly |")
        out.append("|---|---|---|---|---|---|")
        for cfg, f in fu:
            out.append(f"| {cfg} | {pct(f['rewritten'])} | {pct(f['referent_preserved'])} | "
                       f"{pct(f['topic_change_left_alone'])} | {pct(f['evidence_given'])} | {pct(f['answered_correctly'])} |")
    out.append("")


def parity_section(out: list[str]) -> None:
    """LangGraph vs sequential on the same cases with the same seed: are the responses the same?"""
    graph, seq = load("answers-test"), load("orchestrators-test")
    if not graph or not seq:
        return
    g = next((r for r in graph["results"] if r["config"] == "phase5"), None)
    q = next((r for r in seq["results"] if r["config"] == "phase5_sequential"), None)
    if not g or not q or (g.get("seeds") or [None])[0] != (q.get("seeds") or [None])[0]:
        out.append("_orchestrator parity: runs missing or seeds differ_\n")
        return
    first = {(r.get("case_id"), r["group"]): r for r in g["rows"] if r["run"] == 0}
    pairs = [(first[(r.get("case_id"), r["group"])], r) for r in q["rows"] if r["run"] == 0
             and (r.get("case_id"), r["group"]) in first]
    same_text = sum(a["response"].get("answer") == b["response"].get("answer") for a, b in pairs)
    same_decision = sum(a["supported"] == b["supported"] and a["status"] == b["status"] for a, b in pairs)
    differ = sorted(a.get("case_id") for a, b in pairs if a["response"].get("answer") != b["response"].get("answer"))
    out.append(f"**Parity at seed {g['seeds'][0]}** ({len(pairs)} paired requests): identical answer text "
               f"{same_text}/{len(pairs)}, same supported + verification status {same_decision}/{len(pairs)}; "
               f"answers that differ: {', '.join(differ) or 'none'}\n")


def memory_section(out: list[str]) -> None:
    out.append("## Memory\n")
    card = load("memory-scorecard")
    if card:
        out.append(f"Deterministic scorecard ({card['tests_run']} tests run; missing {card['missing_tests'] or 'none'}):\n")
        out.append("| dimension | passed |")
        out.append("|---|---|")
        for dim, d in card["dimensions"].items():
            out.append(f"| {dim} | {d['passed']}/{d['tests']} |")
        out.append("")
    live = load("memory-live")
    if live:
        s = live["summary"]
        out.append(f"Live (llama3.1, seeds {live['seeds']}, data sha256 `{live['data_sha256'][:12]}`): reference "
                   f"resolved {pct(s['reference_resolved'])}, topic change isolated {pct(s['topic_change_isolated'])}, "
                   f"preference uptake {pct(s['preference_uptake'])} vs control base rate {pct(s['control_base_rate'])}, "
                   f"marked personalised {pct(s['marked_personalised'])}, errors {s['errors']}; unresolved: "
                   f"{', '.join(s['unresolved_ids']) or '–'}\n")
    for mode in ("none", "conversation"):
        r = load(f"followups-memory-{mode}")
        if r:
            f = r["results"][0]["summary"]["follow_ups"]
            out.append(f"- follow-ups with memory `{mode}`: rewritten {pct(f['rewritten'])}, referent preserved "
                       f"{pct(f['referent_preserved'])}, evidence given {pct(f['evidence_given'])}, answered correctly "
                       f"{pct(f['answered_correctly'])}, topic change left alone {pct(f['topic_change_left_alone'])}")
    out.append("")


def verifier_section(out: list[str]) -> None:
    out.append("## Verifier and auditor against human labels\n")
    sel = load("auditor-selection")
    if sel:
        out.append(f"Auditor premise window chosen on DEV claims: {sel['chosen_window']} "
                   f"(dev binary accuracy by window: " + ", ".join(
                       f"{w}: {d['binary_accuracy']}" for w, d in sel["dev"].items()) + "); on the calibration claims "
                   f"accuracy {sel['chosen_on_calibration_claims']['binary_accuracy']}\n")
    out.append("| split | claims | verifier precision | verifier recall | contradictions caught | "
               "auditor accuracy | auditor precision | auditor recall |")
    out.append("|---|---|---|---|---|---|---|---|")
    for split in ("dev", "test"):
        v = load(f"verifier-{split}")
        if not v:
            continue
        p, a = v["production"], v["independent_auditor"]
        out.append(f"| {split} | {p['n']} | {p['precision_supported']} | {p['recall_supported']} | "
                   f"{p['contradictions_labelled_contradicted']}/{p['contradictions']} | {a['binary_accuracy']} | "
                   f"{a['precision_supported']} | {a['recall_supported']} |")
    out.append("")


def diagnostic_section(out: list[str]) -> None:
    """Why the NLI-based metrics disagree with the deterministic ones (evaluation.claim_form_diagnostic)."""
    r = load("claim-form-diagnostic")
    out.append("## Claim-form diagnostic (why NLI and key facts disagree)\n")
    if not r:
        out.append("_not run_\n")
        return
    out.append("Claims by form (currency = writes £ where the documents say 'pounds'; fragment = four words "
               "or fewer), and how many the independent auditor rejected:\n")
    out.append("| config | form | claims | auditor rejected | of which in a correct answer |")
    out.append("|---|---|---|---|---|")
    for cfg, c in r["configs"].items():
        for form, n in sorted(c["claims_by_form"].items()):
            out.append(f"| {cfg} | {form} | {n} | {c['auditor_rejected_by_form'].get(form, 0)} | "
                       f"{c['auditor_rejected_in_correct_answers_by_form'].get(form, 0)} |")
        if c.get("currency_rejections_supported_once_written_out") is not None:
            out.append(f"| {cfg} | currency, re-judged with the amount written out | | "
                       f"{c['currency_rejections_supported_once_written_out']} now supported | |")
    fr = r.get("phase5_false_refusals")
    if fr:
        out.append(f"\nPhase 5 false refusals: {fr['n']}. Phase 4's answer to the same case and run was correct in "
                   f"{fr['phase4_answer_correct']}, and the production verifier rejected "
                   f"{fr['phase4_correct_answer_rejected_by_production_verifier']} of those correct answers "
                   f"(claim forms in them: {fr['forms_of_those_rejected_answers']}).\n")


def ragas_section(out: list[str]) -> None:
    r = load("ragas-pilot")
    out.append("## RAGAS pilot\n")
    if not r:
        out.append("_not run_\n")
        return
    out.append("```\n" + json.dumps(r["summary"], indent=1) + "\n```\n")
    correct = [x for x in r.get("rows", []) if x.get("deterministic_correct")]
    if correct:
        below = [x["case_id"] for x in correct if (x.get("ragas_faithfulness") or 0) < 1]
        out.append(f"RAGAS faithfulness below 1.0 on {len(below)}/{len(correct)} answers the key-fact check "
                   f"scores correct: {', '.join(below) or '–'}\n")


def write_csv() -> int:
    rows = []
    for name in ("answers-test", "answers-validation", "orchestrators-test", "followups-memory-none",
                 "followups-memory-conversation"):
        r = load(name)
        if not r:
            continue
        for result in r["results"]:
            for row in result["rows"]:
                s = row.get("score") or {}
                trace = row["response"].get("trace") or {}
                llm = trace.get("llm") or {}
                rows.append({
                    "file": name, "split": r["split"]["split"], "config": result["config"], "run": row["run"],
                    "case_id": row.get("case_id"), "group": row["group"], "category": row["kind"],
                    "expect": row.get("expect"), "supported": row["supported"], "status": row["status"],
                    "reason": row["reason"], "retries": row["retries"], "error": row["error"],
                    "correct": s.get("correct"), "appropriate": s.get("appropriate"), "partial": s.get("partial"),
                    "false_refusal": s.get("false_refusal"), "missed_refusal": s.get("missed_refusal"),
                    "unsupported_numbers": len(s.get("unsupported_numbers") or []),
                    "cited_expected": s.get("cited_expected"),
                    "independent_status": (row.get("independent") or {}).get("status"),
                    "rewrite": row.get("rewrite"), "referent_preserved": row.get("referent_preserved"),
                    "facts_correct": row.get("facts_correct"),
                    "llm_calls": llm.get("calls"), "prompt_tokens": llm.get("promptTokens"),
                    "output_tokens": llm.get("outputTokens"), "ms": row["ms"], "request_id": trace.get("requestId"),
                })
    if rows:
        with (RESULTS / f"{P}cases.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def main() -> None:
    out = ["# Phase 5 Stage 5: evaluation report (generated)\n",
           "Generated by `python -m evaluation.stage5_report` from the JSON files in evaluation/results. "
           "Every number below was measured by a run recorded in those files; none is estimated or adjusted. "
           "Interpretation and limitations: docs/phase5-stage5-evaluation-observability.md.\n"]
    retrieval_section(out)
    answers_section(out, "answers-test", "Answers: locked test set, Phase 4 vs Phase 5")
    answers_section(out, "orchestrators-test", "Orchestrators: LangGraph vs sequential (same seed)")
    parity_section(out)
    answers_section(out, "answers-validation", "Answers: validation (harness check)")
    verifier_section(out)
    diagnostic_section(out)
    memory_section(out)
    ragas_section(out)
    out.append("## Metric definitions\n")
    out.append("| metric | kind | definition |")
    out.append("|---|---|---|")
    out += [f"| {m} | {k} | {d} |" for m, k, d in METRICS]
    (RESULTS / f"{P}report.md").write_text("\n".join(out) + "\n")
    n = write_csv()
    print(f"Wrote {RESULTS / (P + 'report.md')} and {n} CSV rows")


if __name__ == "__main__":
    main()
