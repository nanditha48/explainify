"""
Deterministic audit of the whole quiz dataset (Phase 5, Stage 6 dataset audit). Read-only: it reads
datasets/raw/quiz-*.jsonl and writes experiments/audit/quiz-audit.json. Nothing is changed or dropped.

Every check here is recomputed from the text alone, so the numbers can be reproduced exactly. They are
heuristics about FORM and can flag a question for review; they cannot prove that a key is right or
that only one option is correct. That needs a person (see the review sample in the audit report).
The one model-judged number, rationale_support (the production NLI verifier's share of rationales it
supported, recorded when the quiz was generated), is reported separately and never mixed in.

    PYTHONPATH=. .venv/bin/python -m training.evaluation.quiz_audit
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from training.validators import check_quiz, jaccard, parse_json, words

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
OUT = ROOT / "experiments" / "audit" / "quiz-audit.json"

STOP = set(
    "a an the of to in on at for and or but is are was were be been being it its this that these those "
    "with by from as into than then so such what which who whom why how when where do does did can could "
    "will would should may might has have had not no yes they them their there here you your we our us i "
    "he she his her if about also more most very just only".split()
)


def content(text: str) -> set[str]:
    return {w.lower() for w in words(text) if w.lower() not in STOP and len(w) > 2}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_question(q: dict, source: str) -> list[str]:
    """Flags for one question. A flag means 'look at this', not 'this is wrong'."""
    flags = []
    opts, key = q["options"], q["correct_index"]
    n_opts = [norm(o) for o in opts]
    if len(set(n_opts)) < len(n_opts):
        flags.append("identical_options")
    elif any(jaccard(a, b) >= 0.8 for i, a in enumerate(opts) for b in opts[i + 1:]):
        flags.append("near_identical_options")
    if n_opts[key] and n_opts[key] in norm(q["question"]):
        flags.append("answer_in_question")
    # Rationale vs options: which option does the rationale's wording point at?
    rat = content(q["rationale"])
    overlap = [len(content(o) & rat) for o in opts]
    best = max(overlap)
    if best > 0 and overlap[key] < best:
        flags.append("rationale_points_to_other_option")
    elif best > 0 and overlap.count(best) > 1:
        flags.append("rationale_matches_several_options")
    if best == 0:
        flags.append("rationale_shares_no_words_with_any_option")
    # Grounding in the explanation the quiz was written from.
    src_norm, src_words = norm(source), content(source)
    verbatim = [i for i, o in enumerate(n_opts) if len(o.split()) >= 3 and o in src_norm]
    if len(verbatim) > 1:
        flags.append("several_options_verbatim_in_source")
    if verbatim and key not in verbatim:
        flags.append("distractor_verbatim_in_source_but_key_not")
    key_words = content(opts[key])
    if key_words and not key_words & src_words:
        flags.append("key_not_grounded_in_source")
    return flags


def main() -> None:
    report: dict = {"files": {}, "splits": {}}
    all_questions: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(RAW.glob("quiz-*.jsonl")):
        if "sources" in path.name:
            continue
        split = path.stem.split("-", 1)[1]
        recs = [json.loads(line) for line in path.open()]
        report["files"][str(path.relative_to(ROOT))] = {"records": len(recs), "sha256": sha256(path)}
        kept = [r for r in recs if r["target"]]
        s: dict = {
            "records": len(recs),
            "kept": len(kept),
            "dropped": len(recs) - len(kept),
            "first_attempt_kept": sum(1 for r in kept if r["teacher"]["attempts"] == 1),
            "rejection_reasons": Counter(),
            "dropped_ids": [r["id"] for r in recs if not r["target"]],
            "requested_count": Counter(),
            "requested_difficulty": Counter(),
            "source_style": Counter(),
        }
        for r in recs:
            for rej in r["teacher"].get("rejections", []):
                s["rejection_reasons"].update(rej["reasons"])
            s["requested_count"][str(r["spec"].get("question_count"))] += 1
            s["requested_difficulty"][str(r["spec"].get("difficulty"))] += 1
            s["source_style"][str(r["spec"].get("style"))] += 1

        recheck_fail, questions, positions = [], 0, Counter()
        flags, flagged = Counter(), []
        same_key_quizzes, rationale_support = [], []
        for r in kept:
            res = check_quiz(r["target"], r["spec"].get("question_count"))
            if res.failures:
                recheck_fail.append({"id": r["id"], "failures": res.failures})
            qs = parse_json(r["target"])["questions"]
            keys = [q["correct_index"] for q in qs]
            positions.update(keys)
            questions += len(qs)
            if len(set(keys)) == 1:
                same_key_quizzes.append(r["id"])
            if "rationale_support" in r["measures"]:
                rationale_support.append(r["measures"]["rationale_support"])
            for n, q in enumerate(qs):
                all_questions.setdefault(split, []).append((f"{r['id']}#q{n}", q["question"]))
                f = audit_question(q, r["spec"]["explanation"])
                flags.update(f)
                if f:
                    flagged.append({"id": f"{r['id']}#q{n}", "flags": f, "question": q["question"],
                                    "options": q["options"], "correct_index": q["correct_index"],
                                    "rationale": q["rationale"]})
        s.update({
            "kept_targets_failing_recheck": recheck_fail,
            "questions": questions,
            "answer_position_distribution": dict(sorted(positions.items())),
            "quizzes_with_one_key_position_for_every_question": same_key_quizzes,
            "question_flags": dict(flags.most_common()),
            "questions_with_any_flag": len(flagged),
            "flagged_questions": flagged,
            "model_judged": {
                "rationale_support_mean": round(sum(rationale_support) / len(rationale_support), 3)
                if rationale_support else None,
                "note": "Production NLI verifier's share of rationales supported by the source explanation, "
                        "recorded at generation; quizzes below 0.5 were rejected. Model-judged, not deterministic.",
            },
        })
        for k in ("rejection_reasons", "requested_count", "requested_difficulty", "source_style"):
            s[k] = dict(s[k].most_common())
        report["splits"][split] = s

    # Duplicate questions within and across splits (normalised exact, then Jaccard >= 0.8).
    dupes = []
    flat = [(sp, i, q) for sp, items in all_questions.items() for i, q in items]
    for a in range(len(flat)):
        for b in range(a + 1, len(flat)):
            (sa, ia, qa), (sb, ib, qb) = flat[a], flat[b]
            if ia.split("#")[0] == ib.split("#")[0]:
                continue  # within one quiz: already covered by check_quiz duplicate_questions
            j = 1.0 if norm(qa) == norm(qb) else jaccard(qa, qb)
            if j >= 0.8:
                dupes.append({"a": ia, "b": ib, "splits": [sa, sb], "jaccard": round(j, 3), "a_text": qa, "b_text": qb})
    report["cross_quiz_duplicate_questions"] = dupes
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    for sp, s in report["splits"].items():
        print(f"{sp}: records {s['records']} kept {s['kept']} questions {s['questions']} "
              f"positions {s['answer_position_distribution']} flagged {s['questions_with_any_flag']} "
              f"recheck_fail {len(s['kept_targets_failing_recheck'])} flags {s['question_flags']}")
    print("cross-quiz duplicate questions:", len(dupes))
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
