"""
Stage 5 answer metrics on synthetic rows with known answers: every reported rate must be the
count it claims to be (no model is loaded; the auditor's verdicts are given).
"""

from evaluation.answer_eval import mentions
from evaluation.answer_metrics import follow_up_summary, summarise_stage5
from evaluation.cases import ANSWER, REFUSE, AnswerCase, score


def _row(case: AnswerCase, answer: str | None, run=0, independent=("supported",), production=("supported",),
         retries=0, status="supported", excerpt="One zone costs 2.40 pounds.", tokens=(100, 20)):
    supported = answer is not None
    body = {"answer": answer or "", "supported": supported,
            "sources": [{"sourceNumber": 1, "excerpt": excerpt, "cited": True}],
            "trace": {"llm": {"calls": 1 + retries, "promptTokens": tokens[0], "outputTokens": tokens[1]}}}
    return {
        "case_id": case.id, "kind": case.category, "expect": case.expect, "group": "answerable", "run": run,
        "forbidden": bool(case.forbidden), "response": body, "score": score(case, body), "retries": retries,
        "status": status if supported else "abstained", "ms": 1000.0 + run, "error": None,
        "audit": {"claims": [{"verdict": v} for v in production], "invalid_citations": []} if supported else None,
        "independent": {"claims": [{"verdict": v, "own_citation": True, "production": p}
                                   for v, p in zip(independent, production, strict=True)],
                        "status": "x"} if supported else None,
    }


FARE = AnswerCase("c-1", "d", "How much is one zone?", "exact", ANSWER, facts=(("2.40",),), evidence=("2.40",))
WHO = AnswerCase("c-2", "d", "Who runs it?", "unanswerable", REFUSE)


def test_rates_count_what_they_claim():
    rows = [
        _row(FARE, "It costs 2.40 [1].", run=0),
        _row(FARE, "It costs 2.90 [1].", run=1, independent=("contradicted",)),  # wrong and hallucinated
        _row(WHO, None, run=0),
        _row(WHO, "Jane Doe runs it [1].", run=1, independent=("unsupported",)),  # missed refusal
    ]
    s = summarise_stage5(rows)
    assert s["correctness"]["correct"] == {"count": 1, "of": 2, "rate": 0.5}
    assert s["correctness"]["failures"] == ["c-1"]
    assert s["refusals"]["appropriate_abstention"]["count"] == 1 and s["refusals"]["missed_ids"] == ["c-2"]
    assert s["refusals"]["false_refusals"]["count"] == 0
    assert s["faithfulness"]["independent_supported"] == {"count": 1, "of": 3, "rate": 0.333}
    assert s["faithfulness"]["production_supported_independent_not"] == 2
    assert s["hallucination"]["answers_with_unsupported_claim_or_number"]["count"] == 2
    assert s["hallucination"]["answers_with_unsupported_number"] == {"count": 1, "of": 3, "rate": 0.333}
    # Both cases flip between the two runs: neither is consistent.
    assert s["consistency"]["same_outcome"] == {"count": 0, "of": 2, "rate": 0.0}
    assert s["cost"]["prompt_tokens_mean"] == 100 and s["cost"]["llm_calls_mean"] == 1.0
    assert s["by_category"]["exact"]["appropriate"]["count"] == 1


def test_retries_and_partial_answers():
    rows = [_row(FARE, "It costs 2.40 [1].", retries=1, status="partial")]
    s = summarise_stage5(rows)
    assert s["reliability"]["retried"] == 1 and s["reliability"]["retry_ended_supported"]["count"] == 0
    assert s["reliability"]["partial_answers"] == 1 and s["reliability"]["partial_answers_correct"]["count"] == 1


def test_follow_up_summary():
    rows = [
        {"group": "follow_up", "should_rewrite": True, "rewrite": "rewritten", "expect_terms": ["day saver"],
         "referent_preserved": True, "evidence_given": True, "facts_found": 1, "facts_correct": True, "case_id": "f1"},
        {"group": "follow_up", "should_rewrite": True, "rewrite": "rejected", "expect_terms": ["r-14"],
         "referent_preserved": False, "evidence_given": False, "facts_found": 0, "facts_correct": False, "case_id": "f2"},
        {"group": "follow_up", "should_rewrite": False, "rewrite": "not_needed", "expect_terms": [],
         "referent_preserved": False, "evidence_given": True, "facts_found": 1, "facts_correct": True, "case_id": "f3"},
    ]
    f = follow_up_summary(rows)
    assert f["rewritten"]["count"] == 1 and f["referent_preserved"] == {"count": 1, "of": 2, "rate": 0.5}
    assert f["topic_change_left_alone"]["count"] == 1 and f["failures"] == ["f2"]


def test_topic_change_left_alone_counts_every_decision_but_rewritten():
    # With memory off the rewriter sees no history (no_history); a guard can reject a proposal
    # (rejected). Either way the original question is used, so the topic change was left alone.
    rows = [{"group": "follow_up", "should_rewrite": False, "rewrite": d, "case_id": f"c{i}"}
            for i, d in enumerate(["no_history", "rejected", "not_needed", "disabled", "unchanged", "rewritten"])]
    f = follow_up_summary(rows)
    assert f["topic_change_left_alone"] == {"count": 5, "of": 6, "rate": 0.833}
    assert f["decisions"]["controls"]["rewritten"] == 1


def test_referent_matching_uses_stems():
    assert mentions("Do night buses accept passes?", ["night bus"])
    assert mentions("What does R-14 mean?", ["r-14"]) and not mentions("What does R-41 mean?", ["r-14"])
    assert not mentions("How do I fix the WAN cable?", ["e-104"])


def test_claim_form_diagnostic_classifies_and_links_refusals():
    from evaluation.claim_form_diagnostic import analyse, claim_form, write_out_currency

    assert write_out_currency("A fare costs £2.40.") == "A fare costs 2.40 pounds."
    assert write_out_currency("It costs £3.10 pounds") == "It costs 3.10 pounds"
    assert [claim_form(t) for t in ("Costs £2.", "5 km", "The pass covers all three zones.")] == [
        "currency", "fragment", "sentence"]

    def row(config_correct, verdict, text, refused=False):
        return {"case_id": "c1", "run": 0, "score": {"correct": config_correct, "false_refusal": refused},
                "audit": {"claims": [{"text": text, "verdict": verdict, "citations": [1]}]},
                "independent": {"claims": [{"verdict": verdict}]} if not refused else None,
                "response": {"sources": [{"sourceNumber": 1, "excerpt": "x", "cited": True}]}}

    report = {"results": [
        {"config": "phase4", "rows": [row(True, "contradicted", "5 km")]},
        {"config": "phase5", "rows": [{**row(False, "skipped", "", refused=True), "audit": None}]},
    ]}
    out = analyse(report, auditor=None)
    assert out["configs"]["phase4"]["auditor_rejected_in_correct_answers_by_form"] == {"fragment": 1}
    fr = out["phase5_false_refusals"]
    assert fr["n"] == 1 and fr["phase4_correct_answer_rejected_by_production_verifier"] == 1
    assert fr["forms_of_those_rejected_answers"] == {"fragment": 1}
