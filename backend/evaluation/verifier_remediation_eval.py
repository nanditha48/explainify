"""
Verifier remediation experiments (after Stage 5). Development and validation data only: this
script refuses the locked test split.

Two measurements, both deterministic (the NLI model is the only model; no LLM call):

  challenge   the DEV challenge set (verifier_challenge_set.py), per category: short answers,
              currency, units, ranges, codes, paraphrases, contradictions. Precision and recall of
              "supported", false-refusal rate (positives not accepted) and contradictions caught, for
              each verifier variant. Plus the 119 dev calibration claims as a regression check
              (variants must not lose precision there).

  reverify    re-verifies the DRAFTS a saved answer run produced (every attempt is in its trace,
              with the passages it was given), under each variant, holding generation fixed. A paired
              comparison: same drafts, same passages, only the verifier differs. The outcome of a
              request is simulated: the first accepted attempt is the answer; if a variant rejects an
              attempt the original run accepted, there is no recorded retry, so the request is counted
              as "needs a retry" (unknown), not as answered.

    python -m evaluation.verifier_remediation_eval challenge --json PATH
    python -m evaluation.verifier_remediation_eval reverify --answers RUN.json [--json PATH]

Variants change only the two new verifier options (normalise, expand_fragments) and the fragment
template; the entailment and contradiction thresholds stay at the calibrated 0.88 / 0.97.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from app.core.config import get_settings
from app.services.answering.verifier import AnswerStatus, AnswerVerifier, NliModel
from evaluation import splits
from evaluation import verifier_challenge_set as challenge
from evaluation.cases import facts_found
from evaluation.verification_set import CLAIMS as CALIBRATION_CLAIMS
from evaluation.verification_set import ENTAILMENT
from evaluation.verifier_calibration import documents as calibration_documents
from evaluation.verifier_calibration import pr_at, score_all

T_QUESTION = "{question} {fragment}"
T_ANSWER_IS = 'The answer to "{question}" is: {fragment}'

VARIANTS: dict[str, dict] = {
    "baseline": {},
    "normalise": {"normalise": True},
    "expand_q4": {"expand_fragments": True, "fragment_template": T_QUESTION, "fragment_max_words": 4},
    "expand_q6": {"expand_fragments": True, "fragment_template": T_QUESTION, "fragment_max_words": 6},
    "expand_answer_is4": {"expand_fragments": True, "fragment_template": T_ANSWER_IS, "fragment_max_words": 4},
    "normalise+expand_q4": {"normalise": True, "expand_fragments": True, "fragment_template": T_QUESTION,
                            "fragment_max_words": 4},
    # Not in the approved remediation: measured because the validation drafts showed it is the
    # main cause there. Reported separately; off unless approved.
    "normalise+expand_q4+multi_window": {"normalise": True, "expand_fragments": True,
                                         "fragment_template": T_QUESTION, "fragment_max_words": 4,
                                         "multi_window": True},
    "multi_window": {"multi_window": True},
    "normalise+expand_q6": {"normalise": True, "expand_fragments": True, "fragment_template": T_QUESTION,
                            "fragment_max_words": 6},
}
ACCEPTED = (AnswerStatus.SUPPORTED, AnswerStatus.UNVERIFIED)


def build(nli: NliModel, **options) -> AnswerVerifier:
    s = get_settings()
    return AnswerVerifier(nli, entailment_threshold=s.verify_entailment_threshold,
                          contradiction_threshold=s.verify_contradiction_threshold,
                          premise_window=s.verifier_premise_window, title_prefix=s.verifier_title_prefix, **options)


def _rate(n: int, d: int) -> dict:
    return {"count": n, "of": d, "rate": round(n / d, 3) if d else None}


def _metrics(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["label"] == ENTAILMENT]
    accepted = [r for r in rows if r["verdict"] == "supported"]
    contra = [r for r in rows if r["label"] == "contradiction"]
    return {
        "n": len(rows),
        "precision": _rate(sum(r["label"] == ENTAILMENT for r in accepted), len(accepted)),
        "recall": _rate(sum(r["verdict"] == "supported" for r in pos), len(pos)),
        "false_refusal": _rate(sum(r["verdict"] != "supported" for r in pos), len(pos)),
        "contradictions_caught": _rate(sum(r["verdict"] == "contradicted" for r in contra), len(contra)),
        "false_accepts": [r["id"] for r in accepted if r["label"] != ENTAILMENT],
        "missed": [r["id"] for r in pos if r["verdict"] != "supported"],
    }


def run_challenge(verifier: AnswerVerifier) -> dict:
    rows = []
    for c in challenge.CLAIMS:
        title, passage = challenge.PASSAGES[c.passage]
        result = verifier.verify(c.claim + " [1]", [passage], document_title=title, question=c.question)
        checks = [k for k in result.checks if k.verdict != "skipped"]
        rows.append({"id": c.id, "category": c.category, "label": c.label, "status": str(result.status),
                     "verdict": "supported" if result.status in ACCEPTED else
                     ("contradicted" if result.status == AnswerStatus.CONTRADICTED else "unsupported"),
                     "entailment": [k.entailment for k in checks], "fabricated": [k.fabricated for k in checks]})
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    return {"overall": _metrics(rows), "by_category": {k: _metrics(by_cat[k]) for k in challenge.CATEGORIES},
            "rows": rows}


def run_calibration(verifier: AnswerVerifier, docs) -> dict:
    dev = [c for c in CALIBRATION_CLAIMS if c.split == "dev"]
    scored = score_all(verifier, CALIBRATION_CLAIMS, docs)
    out = {}
    for name, items in (("all_119", scored), ("dev_half", [s for s in scored if s.item in dev])):
        p, r, accepted = pr_at(items, verifier.entailment_threshold)
        out[name] = {"n": len(items), "precision": round(p, 3), "recall": round(r, 3), "accepted": accepted}
    return out


def challenge_main(args) -> None:
    s = get_settings()
    nli = NliModel(s.verifier_model, batch_size=s.verifier_batch_size, device=s.verifier_device)
    nli.load()
    docs = calibration_documents(s)
    report = {"challenge_set_sha256": challenge.content_sha256(), "verifier_model": s.verifier_model,
              "thresholds": [s.verify_entailment_threshold, s.verify_contradiction_threshold],
              "premise_window": s.verifier_premise_window, "variants": {}}
    for name, options in VARIANTS.items():
        v = build(nli, **options)
        report["variants"][name] = {"options": options, "challenge": run_challenge(v),
                                    "calibration_claims": run_calibration(v, docs)}
        o = report["variants"][name]["challenge"]["overall"]
        cal = report["variants"][name]["calibration_claims"]["all_119"]
        print(f"{name:22} challenge P {o['precision']['rate']} R {o['recall']['rate']} "
              f"contra {o['contradictions_caught']['count']}/{o['contradictions_caught']['of']} "
              f"FA {o['false_accepts']} | calibration P {cal['precision']} R {cal['recall']}")
        for cat, m in report["variants"][name]["challenge"]["by_category"].items():
            print(f"    {cat:14} P {m['precision']['rate']} R {m['recall']['rate']} "
                  f"FR {m['false_refusal']['count']}/{m['false_refusal']['of']} FA {m['false_accepts']}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        print(f"Wrote {args.json}")


# --- Re-verifying saved drafts ------------------------------------------------------------------


def _simulate(row: dict, verifier: AnswerVerifier, titles: dict[str, str]) -> dict:
    """The request's outcome if this verifier had judged its recorded drafts. Partial answers are
    counted as refusals (conservative: the partial rule needs a verdict per claim)."""
    body = row["response"]
    trace = body.get("trace") or {}
    attempts = trace.get("attempts") or []
    sources = [s["excerpt"] for s in sorted(body.get("sources", []), key=lambda s: s["sourceNumber"])]
    question = (trace.get("retrieval") or {}).get("query") or row["question"]
    if not attempts:  # abstained before generation (coverage, no relevant passages): unchanged
        return {"outcome": "refused_before_generation", "answer": None}
    for i, a in enumerate(attempts):
        if a.get("modelSupported") is False:
            return {"outcome": "model_abstained", "answer": None}
        result = verifier.verify(a["answer"], sources, document_title=titles.get(row["document"], ""),
                                 listed_sources=a.get("citedSources") or [], question=question)
        if result.status in ACCEPTED:
            return {"outcome": "answered", "answer": a["answer"], "attempt": i + 1}
        if i == len(attempts) - 1:
            # The original run stopped here because it accepted this attempt: a retry it never made
            # would be needed now.
            if a.get("status") in ("supported", "unverified") and i + 1 < 2:
                return {"outcome": "needs_retry", "answer": None}
            return {"outcome": "refused", "answer": None}
    return {"outcome": "refused", "answer": None}


def reverify_main(args) -> None:
    saved = json.loads(args.answers.read_text())
    split_name = saved["split"]["split"]
    if split_name == "test":
        raise SystemExit("verifier remediation uses dev and validation data only, not the locked test set")
    split = splits.get(split_name)
    cases = {c.id: c for c in split.cases}
    titles = {d.key: d.title for d in split.documents}
    s = get_settings()
    nli = NliModel(s.verifier_model, batch_size=s.verifier_batch_size, device=s.verifier_device)
    nli.load()
    report = {"answers": str(args.answers), "split": saved["split"], "seed": saved.get("seed"),
              "repeat": saved.get("repeat"), "variants": {}}
    for result in saved["results"]:
        rows = [r for r in result["rows"] if r.get("case_id") in cases and r["group"] != "follow_up"]
        for name, options in VARIANTS.items():
            v = build(nli, **options)
            outcomes = Counter()
            per_case = []
            for row in rows:
                case = cases[row["case_id"]]
                sim = _simulate(row, v, titles)
                correct = None
                if sim["answer"] is not None and case.facts:
                    correct = sum(facts_found(sim["answer"], case.facts)) >= case.required_facts
                kind = "answerable" if case.expect == "answer" else case.expect
                outcomes[(kind, sim["outcome"], correct)] += 1
                per_case.append({"case_id": case.id, "run": row["run"], "expect": case.expect,
                                 "outcome": sim["outcome"], "correct": correct,
                                 "originally_answered": bool((row.get("score") or {}).get("answered"))})
            answerable = [p for p in per_case if p["expect"] == "answer"]
            refuse = [p for p in per_case if p["expect"] == "refuse"]
            summary = {
                "answerable": len(answerable),
                "answered_correct": _rate(sum(p["outcome"] == "answered" and p["correct"] for p in answerable),
                                          len(answerable)),
                "answered_incorrect": _rate(sum(p["outcome"] == "answered" and p["correct"] is False
                                                for p in answerable), len(answerable)),
                "false_refusal": _rate(sum(p["outcome"] in ("refused", "model_abstained",
                                                            "refused_before_generation") for p in answerable),
                                       len(answerable)),
                "needs_retry": _rate(sum(p["outcome"] == "needs_retry" for p in per_case), len(per_case)),
                "unanswerable_answered": _rate(sum(p["outcome"] == "answered" for p in refuse), len(refuse)),
                # Sanity check of the simulation: for "baseline" this should be (close to) 1.0.
                "agrees_with_recorded_outcome": _rate(sum((p["outcome"] == "answered") == p["originally_answered"]
                                                          for p in per_case), len(per_case)),
                "incorrect_answered_ids": sorted({p["case_id"] for p in answerable
                                                  if p["outcome"] == "answered" and p["correct"] is False}),
            }
            report["variants"].setdefault(result["config"], {})[name] = {"summary": summary, "cases": per_case}
            print(f"{result['config']:10} {name:22} correct {summary['answered_correct']['count']}/"
                  f"{summary['answerable']} incorrect-accepted {summary['answered_incorrect']['count']} "
                  f"false-refusal {summary['false_refusal']['count']} needs-retry {summary['needs_retry']['count']} "
                  f"unanswerable-answered {summary['unanswerable_answered']['count']}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        print(f"Wrote {args.json}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("challenge")
    c.add_argument("--json", type=Path)
    r = sub.add_parser("reverify")
    r.add_argument("--answers", type=Path, required=True)
    r.add_argument("--json", type=Path)
    args = parser.parse_args()
    challenge_main(args) if args.command == "challenge" else reverify_main(args)


if __name__ == "__main__":
    main()
