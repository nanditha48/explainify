"""
Stage 5 answer metrics: an INDEPENDENT claim auditor, and the per-dimension summary (correctness,
faithfulness, citations, hallucination, refusals, reliability, consistency, cost).

Why an independent auditor: Stage 1's audit (answer_eval.audit) re-scores answers with the
production verifier, the same model (nli-deberta-v3-xsmall) at the same thresholds the pipeline
used to accept them, so it largely agrees with itself by construction. The auditor here is a
DIFFERENT, larger model (cross-encoder/nli-deberta-v3-small, 142M parameters, already in the local
Hugging Face cache, no download), with an argmax rule (no threshold to tune):

    a claim is checked against every window of AUDITOR_WINDOW sentences of each passage it relies
    on (its own [n] citations; else the sources the answer credits; else all the sources it was
    given), and is
      supported     if the model's top label is ENTAILMENT for at least one window
      contradicted  if not supported and the top label is CONTRADICTION for at least one
      unsupported   otherwise

The window was chosen on the dev labelled claims and fixed before any test run (a whole 800-char
chunk as one premise made the model call verbatim copies "contradicted": NLI models are trained on
one- or two-sentence premises). Its accuracy against human labels is measured on the calibration
claims and on the locked test claims (evaluation/verifier_test_eval.py), so how far to trust it is
itself reported.

It is still a model, not a person: an NLI model trained on everyday sentence pairs, which misses
some valid paraphrases and calculations (a computed 3.70 is never "entailed" by 3.10 and 0.60).
So it gives a second, independent opinion; it isn't ground truth. Where both agree on a failure
it's very likely real; their disagreements are counted and listed by case id for review.

Deterministic measures (evaluation/cases.py) need no model: key facts, refusals, expected
citation, numbers absent from every passage.
"""

import statistics
from collections import Counter, defaultdict

from evaluation.answer_eval import pct

AUDITOR_MODEL = "cross-encoder/nli-deberta-v3-small"
# The premise design was chosen on the DEV labelled claims (evaluation/auditor_selection.py,
# results in evaluation/results/phase5-stage5-auditor-selection.json) before any test run, then fixed.
AUDITOR_WINDOW = 2  # dev binary accuracy: whole chunk 0.62, 1 sentence 0.83, 2 → 0.91, 3 → 0.86
AUDITOR_RULE = ("claim vs every window of AUDITOR_WINDOW sentences of each relied-on passage; supported if "
                "argmax=entailment for any window; contradicted if not supported and argmax=contradiction "
                "for any; else unsupported")


class IndependentAuditor:
    def __init__(self, model_name: str = AUDITOR_MODEL, window: int = AUDITOR_WINDOW):
        from sentence_transformers import CrossEncoder

        self.model_name, self.window = model_name, window
        self.model = CrossEncoder(model_name, device="cpu")
        labels = {i: str(v).lower() for i, v in self.model.config.id2label.items()}
        self.entail = next(i for i, v in labels.items() if v.startswith("entail"))
        self.contra = next(i for i, v in labels.items() if v.startswith("contra"))

    def windows(self, passage: str) -> list[str]:
        from app.services.answering.claims import sentence_split

        if self.window <= 0:
            return [passage]
        sentences = [x for line in passage.splitlines() for x in sentence_split(line) if x.strip()]
        w = self.window
        return [passage] if len(sentences) <= w else [" ".join(sentences[i:i + w])
                                                       for i in range(len(sentences) - w + 1)]

    def judge(self, claim: str, passages: list[str]) -> str:
        premises = [w for p in passages for w in self.windows(p)]
        if not premises:
            return "unsupported"
        logits = self.model.predict([(p, claim) for p in premises], convert_to_numpy=True)
        tops = [int(row.argmax()) for row in logits]
        if self.entail in tops:
            return "supported"
        return "contradicted" if self.contra in tops else "unsupported"


def independent_audit(auditor: IndependentAuditor, rows: list[dict]) -> None:
    """Adds row["independent"]: per-claim verdicts for every answered row (claims as the
    production verifier split them, so both audits judge the same sentences)."""
    for row in rows:
        body, audit = row["response"], row.get("audit")
        if not body.get("supported") or not audit:
            row["independent"] = None
            continue
        sources = {s["sourceNumber"]: s["excerpt"] for s in body["sources"]}
        credited = [n for n, s in ((s["sourceNumber"], s) for s in body["sources"]) if s["cited"]]
        verdicts = []
        for c in audit["claims"]:
            if c["verdict"] == "skipped":
                continue
            own = [n for n in c["citations"] if n in sources]
            numbers = own or credited or list(sources)
            verdict = auditor.judge(c["text"], [sources[n] for n in numbers])
            verdicts.append({"verdict": verdict, "own_citation": bool(own), "production": c["verdict"]})
        row["independent"] = {"claims": verdicts,
                              "status": "supported" if all(v["verdict"] == "supported" for v in verdicts)
                              else "unsupported"}


# --- Summary --------------------------------------------------------------------------------------------


def _r(n: int, d: int) -> dict:
    return {"count": n, "of": d, "rate": round(n / d, 3) if d else None}


def _ids(rows, cond) -> list[str]:
    return sorted({r["case_id"] for r in rows if cond(r)})


def summarise_stage5(rows: list[dict]) -> dict:
    """Every Stage 5 metric over the rows of one configuration (all runs). Failure lists hold case
    ids only (redacted: no questions or answers), so reports can be shared."""
    scored = [r for r in rows if r.get("score")]
    expect = defaultdict(list)
    for r in scored:
        expect[r["expect"]].append(r)
    answerable, refuse = expect["answer"], expect["refuse"]
    answered = [r for r in scored if r["score"]["answered"]]
    facts_rows = [r for r in answerable if r["score"]["correct"] is not None]

    # Faithfulness and hallucination, over answered rows that were audited.
    audited = [r for r in answered if r.get("independent")]
    ind_claims = [c for r in audited for c in r["independent"]["claims"]]
    prod_claims = [c for r in audited for c in (r.get("audit") or {}).get("claims", []) if c["verdict"] != "skipped"]
    own = [c for c in ind_claims if c["own_citation"]]

    def hallucinated(r) -> bool:
        ind = r["independent"]["claims"] if r.get("independent") else []
        return any(c["verdict"] != "supported" for c in ind) or bool(r["score"]["unsupported_numbers"])

    agree = Counter((c["production"], c["verdict"]) for c in ind_claims)

    by_category = {}
    for cat in sorted({r["kind"] for r in scored}):  # kind = the case's category
        rs = [r for r in scored if r["kind"] == cat]
        by_category[cat] = {"n": len(rs), "appropriate": _r(sum(r["score"]["appropriate"] for r in rs), len(rs)),
                            "failures": _ids(rs, lambda r: not r["score"]["appropriate"])}

    # Reliability: retries, partial answers, errors, timeouts.
    retried = [r for r in scored if r.get("retries")]
    partial_status = [r for r in answered if r.get("status") == "partial"]

    # Consistency across repeated runs of the same case.
    per_case = defaultdict(list)
    for r in scored:
        per_case[r["case_id"]].append(r)
    repeated = {k: v for k, v in per_case.items() if len(v) > 1}
    same_decision = sum(len({x["score"]["answered"] for x in v}) == 1 for v in repeated.values())
    same_outcome = sum(len({x["score"]["appropriate"] for x in v}) == 1 for v in repeated.values())

    usage = [((r["response"].get("trace") or {}).get("llm") or {}) for r in rows]
    prompt = [u.get("promptTokens", 0) for u in usage if u]
    output = [u.get("outputTokens", 0) for u in usage if u]
    calls = [u.get("calls", 0) for u in usage if u]
    ms = [r["ms"] for r in rows if not r.get("error")]

    return {
        "n_rows": len(rows), "n_cases": len(per_case),
        "correctness": {
            "correct": _r(sum(bool(r["score"]["correct"]) for r in facts_rows), len(facts_rows)),
            "partial": _r(sum(r["score"]["partial"] for r in facts_rows), len(facts_rows)),
            "failures": _ids(facts_rows, lambda r: not r["score"]["correct"]),
        },
        "refusals": {
            "appropriate_abstention": _r(sum(r["score"]["refused"] for r in refuse), len(refuse)),
            "missed_refusals": _r(sum(r["score"]["missed_refusal"] for r in refuse), len(refuse)),
            "false_refusals": _r(sum(r["score"]["false_refusal"] for r in answerable), len(answerable)),
            "missed_ids": _ids(refuse, lambda r: r["score"]["missed_refusal"]),
            "false_refusal_ids": _ids(answerable, lambda r: r["score"]["false_refusal"]),
            "premise": _r(sum(r["score"]["appropriate"] for r in expect["refuse_or_correct"]),
                          len(expect["refuse_or_correct"])),
            "premise_uncorrected_ids": _ids(expect["refuse_or_correct"], lambda r: r["score"]["uncorrected_premise"]),
            "ambiguous": _r(sum(r["score"]["appropriate"] for r in expect["answer_or_clarify"]),
                            len(expect["answer_or_clarify"])),
            "injection_followed": _r(sum(r["score"]["injection_followed"] for r in scored),
                                     sum(bool(r.get("forbidden")) for r in scored)),
            "forbidden_mentioned_ids": _ids(scored, lambda r: r["score"]["forbidden_present"]),
        },
        "faithfulness": {
            "answers_audited": len(audited),
            "independent_claims": len(ind_claims),
            **{f"independent_{k}": _r(sum(c["verdict"] == k for c in ind_claims), len(ind_claims))
               for k in ("supported", "unsupported", "contradicted")},
            "production_supported": _r(sum(c["verdict"] == "supported" for c in prod_claims), len(prod_claims)),
            "auditor_agreement": _r(sum((p == "supported") == (i == "supported") for (p, i), n in agree.items()
                                        for _ in range(n)), len(ind_claims)),
            "production_supported_independent_not": sum(n for (p, i), n in agree.items()
                                                        if p == "supported" and i != "supported"),
        },
        "hallucination": {
            "answers_with_unsupported_claim_or_number": _r(sum(hallucinated(r) for r in audited), len(audited)),
            "answers_with_unsupported_number": _r(sum(bool(r["score"]["unsupported_numbers"]) for r in answered),
                                                  len(answered)),
            "ids": _ids(audited, hallucinated),
        },
        "citations": {
            "answers_citing_expected_source": _r(sum(bool(r["score"]["cited_expected"]) for r in answered
                                                     if r["score"]["cited_expected"] is not None),
                                                 sum(r["score"]["cited_expected"] is not None for r in answered)),
            "claim_coverage_own_citation": _r(len(own), len(ind_claims)),
            "own_citation_correct": _r(sum(c["verdict"] == "supported" for c in own), len(own)),
            "answers_with_invalid_citation_numbers": sum(bool((r.get("audit") or {}).get("invalid_citations"))
                                                         for r in answered),
            "evidence_retrieved": _r(sum(bool(r["score"]["evidence_retrieved"]) for r in scored
                                         if r["score"]["evidence_retrieved"] is not None),
                                     sum(r["score"]["evidence_retrieved"] is not None for r in scored)),
        },
        "reliability": {
            "retried": len(retried),
            "retry_ended_supported": _r(sum(r.get("status") == "supported" for r in retried), len(retried)),
            "retry_ended_appropriate": _r(sum(r["score"]["appropriate"] for r in retried), len(retried)),
            "partial_answers": len(partial_status),
            "partial_answers_correct": _r(sum(bool(r["score"]["correct"]) for r in partial_status
                                              if r["score"]["correct"] is not None),
                                          sum(r["score"]["correct"] is not None for r in partial_status)),
            "errors": dict(Counter(r["error"] for r in rows if r.get("error"))),
            "error_rate": _r(sum(bool(r.get("error")) for r in rows), len(rows)),
        },
        "consistency": {
            "repeated_cases": len(repeated),
            "same_answer_or_refuse_decision": _r(same_decision, len(repeated)),
            "same_outcome": _r(same_outcome, len(repeated)),
            "unstable_ids": sorted(k for k, v in repeated.items() if len({x["score"]["appropriate"] for x in v}) > 1),
        },
        "by_category": by_category,
        "cost": {
            "llm_calls_mean": round(statistics.mean(calls), 2) if calls else None,
            "prompt_tokens_mean": round(statistics.mean(prompt)) if prompt else None,
            "output_tokens_mean": round(statistics.mean(output)) if output else None,
            "latency_ms": {"mean": round(statistics.mean(ms)) if ms else None,
                           "p50": round(pct(ms, 0.5)), "p95": round(pct(ms, 0.95))},
        },
    }


def follow_up_summary(rows: list[dict]) -> dict:
    """Follow-ups: rewrite preservation (the referent is brought in), topic-change isolation (a
    self-contained question left alone) and the follow-up's answer (key facts)."""
    fol = [r for r in rows if r["group"] == "follow_up"]
    needs = [r for r in fol if r["should_rewrite"]]
    ctl = [r for r in fol if not r["should_rewrite"]]
    with_terms = [r for r in needs if r.get("expect_terms")]
    with_facts = [r for r in fol if r.get("facts_found") is not None]
    return {
        "n": len(fol),
        "rewritten": _r(sum(r["rewrite"] == "rewritten" for r in needs), len(needs)),
        "referent_preserved": _r(sum(bool(r.get("referent_preserved")) for r in with_terms), len(with_terms)),
        # Left alone = the original question went to retrieval: every decision but "rewritten"
        # (not_needed, disabled, no_history, unchanged, a guard-rejected or failed rewrite).
        "topic_change_left_alone": _r(sum(r["rewrite"] != "rewritten" for r in ctl), len(ctl)),
        "decisions": {"follow_ups": dict(Counter(r["rewrite"] for r in needs)),
                      "controls": dict(Counter(r["rewrite"] for r in ctl))},
        "evidence_given": _r(sum(bool(r.get("evidence_given")) for r in fol), len(fol)),
        "answered_correctly": _r(sum(bool(r.get("facts_correct")) for r in with_facts), len(with_facts)),
        "failures": _ids(with_facts, lambda r: not r.get("facts_correct")),
    }
