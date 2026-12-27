"""
End-to-end answer evaluation: the same questions through the real /ask endpoint (real retrieval,
real Ollama, real NLI model), under two configurations:

    phase4   Phase 4 behaviour: no verification, no coverage check, no follow-up rewriting
    phase5   the current defaults: coverage check + verification with one bounded retry + rewriting
             (since the verifier remediation: prompt v2 and verifier normalisation; see CONFIGS for
             phase5_stage5, the Stage 5 behaviour, and phase5_remediated, the run measured live)
    phase5_sequential   phase5 on the Stage 1 straight-line orchestrator (Stage 2 comparison;
             phase4 and phase5 run on the LangGraph orchestrator, the default since Stage 2)

Every response is kept WHOLE (answer, sources with excerpts, verification, and the diagnostics
trace: rewrite decision, retrieval stages, context decisions, every attempt's claims with NLI
scores, per-stage timings), so any metric can be recomputed later without re-running.

After each configuration's questions, a separate pass (outside the timed loop) scores every
returned answer with the PRODUCTION verifier against the passages that answer was given. That
puts Phase 4 answers (never verified at the time) and Phase 5 answers on the same claim-level
footing. The audit uses the same NLI model the pipeline uses, so it measures what the verifier
would say, not ground truth; the per-question `grounded` check (an evidence phrase in a cited
source) is the model-independent measure.

Questions come from a split (evaluation/splits.py): dev (default; the Stage 1–4 development set),
validation, or the LOCKED test set (refused if its content no longer matches its lock).

    python -m evaluation.answer_eval [--split dev|validation|test] [--configs phase4 phase5]
                                     [--repeat 3] [--followups history|none|conversation]
                                     [--seed 1000] [--no-independent] [--json PATH]

Stage 5 additions, all recorded in the JSON:
  * every case is scored deterministically (evaluation/cases.py: key facts, refusals, expected
    citation, numbers in no passage) and, for answered ones, by an INDEPENDENT auditor
    (evaluation/answer_metrics.py: a different NLI model, fixed rule)
  * round n runs with Ollama seed SEED + n (--seed; recorded), so a run can be repeated exactly on
    the same machine and model, while repeats still differ from each other
  * follow-ups are asked with the earlier turn sent by the client (history, Stage 1), with no
    earlier turn (none: memory off), or inside a server-side conversation (conversation, Stage 4:
    the earlier question is asked live in the conversation first, then the follow-up)
  * token counts per request (trace.llm), and CPU time and peak RSS of this process (which runs
    the app in-process: retrieval, reranker, verifier) and of the Ollama processes

`--repeat N` runs N identical rounds (LLM output varies between runs). The JSON holds every row,
a summary per round and a summary over all rounds. Uses the TEST database
(EXPLAINIFY_EVAL_DATABASE_URL) and deletes its documents afterwards.
"""

import argparse
import datetime
import json
import os
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from evaluation import splits
from evaluation.cases import has
from evaluation.cases import score as score_case
from evaluation.corpus import build_pdf
from evaluation.dataset import normalise
from evaluation.retrieval_eval import DEFAULT_DB

_PHASE5 = {"EXPLAINIFY_VERIFICATION_ENABLED": "true", "EXPLAINIFY_COVERAGE_CHECK_ENABLED": "true",
           "EXPLAINIFY_REWRITE_ENABLED": "true"}
CONFIGS = {
    "phase4": {"EXPLAINIFY_VERIFICATION_ENABLED": "false", "EXPLAINIFY_COVERAGE_CHECK_ENABLED": "false",
               "EXPLAINIFY_REWRITE_ENABLED": "false", "EXPLAINIFY_ANSWER_ORCHESTRATOR": "graph",
               "EXPLAINIFY_ANSWER_PROMPT_VERSION": "v1"},  # Phase 4 behaviour: the original prompt
    "phase5": {**_PHASE5, "EXPLAINIFY_ANSWER_ORCHESTRATOR": "graph"},
    # Stage 2 comparison: identical settings, the Stage 1 straight-line orchestrator.
    "phase5_sequential": {**_PHASE5, "EXPLAINIFY_ANSWER_ORCHESTRATOR": "sequential"},
    # Stage 5 verifier and prompt (the 93cadeb defaults), for before/after comparisons. The
    # rewriter's stricter triggers are a code fix and apply here too.
    "phase5_stage5": {**_PHASE5, "EXPLAINIFY_ANSWER_ORCHESTRATOR": "graph", "EXPLAINIFY_ANSWER_PROMPT_VERSION": "v1",
                      "EXPLAINIFY_VERIFIER_NORMALISE": "false", "EXPLAINIFY_VERIFIER_EXPAND_FRAGMENTS": "false"},
    # Verifier remediation (docs/phase5-verifier-remediation.md): prompt v2 (complete sentences in
    # the sources' words), surface normalisation and fragment expansion in the verifier. The
    # thresholds are unchanged. The rewriter's stricter triggers are a code fix, active in every
    # config from that commit on.
    "phase5_remediated": {**_PHASE5, "EXPLAINIFY_ANSWER_ORCHESTRATOR": "graph",
                          "EXPLAINIFY_ANSWER_PROMPT_VERSION": "v2", "EXPLAINIFY_VERIFIER_NORMALISE": "true",
                          "EXPLAINIFY_VERIFIER_EXPAND_FRAGMENTS": "true"},
    # Stage 6 (fine-tuning): the production pipeline with ONLY the answer verifier off, so a model's own
    # answers are scored without the verifier's gate (relevance gate, rewriter and prompt v2 unchanged).
    "phase5_no_verifier": {**_PHASE5, "EXPLAINIFY_ANSWER_ORCHESTRATOR": "graph",
                           "EXPLAINIFY_VERIFICATION_ENABLED": "false"},
}
DEFAULT_CONFIGS = ["phase4", "phase5"]
ANSWERED_GROUPS = ("answerable", "follow_up")
SETTINGS_RECORDED = (
    "model", "embedding_model", "reranker_model", "retrieval_mode", "top_k", "verification_enabled", "verifier_model",
    "verify_entailment_threshold", "verify_contradiction_threshold", "verifier_premise_window",
    "verifier_title_prefix", "verifier_normalise", "verifier_expand_fragments", "verifier_multi_window", "answer_prompt_version",
    "verify_max_retries", "verify_partial_min_fraction", "coverage_check_enabled",
    "rewrite_enabled", "rewrite_history_turns", "answer_orchestrator", "chunk_size", "chunk_overlap",
    "llm_num_ctx", "llm_max_tokens", "memory_enabled",
)
GROUP = {"answer": "answerable", "refuse": "unanswerable", "answer_or_clarify": "ambiguous",
         "refuse_or_correct": "premise"}
FOLLOWUP_MODES = ("history", "none", "conversation")


# --- Per-question checks ------------------------------------------------------------------------


def grounded(body: dict, evidence: tuple[str, ...]) -> bool:
    """Answered AND a cited source contains one of the question's evidence phrases."""
    phrases = [normalise(e) for e in evidence]
    return bool(body.get("supported")) and any(
        s["cited"] and any(p in normalise(s["excerpt"]) for p in phrases) for s in body.get("sources", [])
    )


def evidence_given(body: dict, evidence: tuple[str, ...]) -> bool:
    """Was the evidence among the passages handed to the LLM (whether or not it answered)?"""
    phrases = [normalise(e) for e in evidence]
    return any(any(p in normalise(s["excerpt"]) for p in phrases) for s in body.get("sources", []))


def mentions(text: str, terms) -> bool:
    """Does the text name one of the terms? Compared as stems, by prefix, so "night buses" names
    "night bus" and "R-14" names "r-14" (BM25's tokenizer: lowercase, Snowball stems, codes split)."""
    from app.services.retrieval.tokenizer import tokenize

    words = tokenize(text)
    return any(all(any(w.startswith(t) for w in words) for t in tokenize(term)) for term in terms)


def llm_calls(body: dict) -> int:
    trace = body.get("trace") or {}
    rewrite = trace.get("rewrite") or {}
    return len(trace.get("attempts") or []) + (1 if rewrite.get("decision") in
                                                 ("rewritten", "rejected", "unchanged", "failed") else 0)


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


# --- Running a configuration --------------------------------------------------------------------


class Resources:
    """CPU seconds and peak RSS of this process and of Ollama's processes, sampled per request."""

    def __init__(self):
        import psutil
        self.psutil = psutil
        self.me = psutil.Process()
        self.peak_rss = 0
        self.cpu0, self.ollama0 = self._cpu(self.me), self._ollama_cpu()

    def _cpu(self, p) -> float:
        t = p.cpu_times()
        return t.user + t.system

    def _ollama(self):
        for p in self.psutil.process_iter(["name"]):
            name = (p.info["name"] or "").lower()
            if "ollama" in name or "llama-server" in name:  # the server and its model runner
                yield p

    def _ollama_cpu(self) -> float:
        total = 0.0
        for p in self._ollama():
            try:
                total += self._cpu(p)
            except self.psutil.Error:
                pass
        return total

    def sample(self) -> None:
        self.peak_rss = max(self.peak_rss, self.me.memory_info().rss)

    def result(self) -> dict:
        ollama_rss = 0
        for p in self._ollama():
            try:
                ollama_rss += p.memory_info().rss
            except self.psutil.Error:
                pass
        return {"process_cpu_s": round(self._cpu(self.me) - self.cpu0, 1),
                "ollama_cpu_s": round(self._ollama_cpu() - self.ollama0, 1),
                "process_peak_rss_mb": round(self.peak_rss / 2**20), "ollama_rss_mb_end": round(ollama_rss / 2**20)}


def run_config(name: str, repeat: int, split_name: str = "dev", followups: str = "history",
               seed: int | None = None, independent: bool = True, limit: int | None = None,
               only_followups: bool = False) -> dict:
    split = splits.get(split_name)
    cases, follow_ups = split.cases[:limit], split.follow_ups[:limit]  # limit: smoke runs only
    if only_followups:
        cases = []
    for key, value in CONFIGS[name].items():
        os.environ[key] = value
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    get_settings.cache_clear()
    from app.main import create_app

    settings = get_settings()
    rows: list[dict] = []
    resources = Resources()
    with TestClient(create_app()) as client:
        docs = {}
        for d in split.documents:
            pdf = build_pdf(Path(tempfile.mkdtemp()) / d.filename, d.pages, d.title)
            r = client.post("/api/documents/upload", files={"file": (d.filename, pdf.read_bytes(), "application/pdf")})
            docs[d.key] = r.json()["id"]
            assert client.get(f"/api/documents/{docs[d.key]}").json()["status"] == "ready"
        titles = {d.key: d.title for d in split.documents}

        def ask(document: str, question: str, history=(), conversation: str | None = None) -> tuple[dict, float]:
            start = time.perf_counter()
            body = {"question": question, "history": list(history), "diagnostics": True}
            if conversation:
                body = {"question": question, "conversationId": conversation, "diagnostics": True}
            r = client.post(f"/api/documents/{docs[document]}/ask", json=body)
            elapsed = (time.perf_counter() - start) * 1000
            resources.sample()
            if r.status_code != 200:
                return {"error": r.json(), "supported": None, "sources": []}, elapsed
            return r.json(), elapsed

        try:
            for run in range(repeat):
                if seed is not None:  # the cached Settings object every request's LLM client reads
                    settings.llm_seed = seed + run
                for c in cases:
                    body, ms = ask(c.document, c.question)
                    rows.append(_row(GROUP[c.expect], c.question, c.category, c.document, body, ms, run,
                                     case_id=c.id, expect=c.expect, forbidden=bool(c.forbidden),
                                     answered=body.get("supported") is True, abstained=body.get("supported") is False,
                                     grounded=grounded(body, c.evidence) if c.evidence else None,
                                     score=score_case(c, body)))
                for c in follow_ups:
                    history, earlier = [], None
                    if followups == "history":
                        history = [{"question": c.question, "answer": c.answer}]
                    conversation = None
                    if followups == "conversation":
                        conversation = client.post("/api/conversations", json={
                            "kind": "document", "documentId": docs[c.document]}).json()["id"]
                        earlier, _ = ask(c.document, c.question, conversation=conversation)
                    body, ms = ask(c.document, c.follow_up, history, conversation=conversation)
                    rewrite = (body.get("trace") or {}).get("rewrite") or {}
                    answer = (body.get("answer") or "") if body.get("supported") else ""
                    found = [has(answer, f) for f in c.facts] if c.facts else None
                    rows.append(_row("follow_up", c.follow_up, "follow_up" if c.should_rewrite else "control",
                                     c.document, body, ms, run, case_id=c.id, answered=body.get("supported") is True,
                                     evidence_given=evidence_given(body, c.evidence),
                                     grounded=grounded(body, c.evidence), rewrite=rewrite.get("decision"),
                                     rejected_for=rewrite.get("rejectedFor"),
                                     rewritten=body.get("rewrittenQuestion"), should_rewrite=c.should_rewrite,
                                     history=history, followup_mode=followups, expect_terms=list(c.expect_terms),
                                     referent_preserved=(rewrite.get("decision") == "rewritten" and bool(c.expect_terms)
                                                         and mentions(body.get("rewrittenQuestion") or "",
                                                                      c.expect_terms)),
                                     facts_found=sum(found) if found is not None else None,
                                     facts_correct=all(found) if found else None,
                                     earlier_supported=(earlier or {}).get("supported")))
                    if conversation:
                        client.delete(f"/api/conversations/{conversation}")
                print(f"  {name}: round {run + 1}/{repeat} done", flush=True)
        finally:
            for doc_id in docs.values():
                client.delete(f"/api/documents/{doc_id}")

        used = resources.result()  # before the audits: the cost of answering only
        print(f"  {name}: auditing claims with the production verifier …", flush=True)
        audit(client.app.state.nli, settings, rows, titles)
    from evaluation.answer_metrics import AUDITOR_MODEL, AUDITOR_RULE, IndependentAuditor, independent_audit
    if independent:
        print(f"  {name}: auditing claims with the independent auditor ({AUDITOR_MODEL}) …", flush=True)
        independent_audit(IndependentAuditor(), rows)

    return {"config": name, "settings": {k: getattr(settings, k) for k in SETTINGS_RECORDED},
            "seeds": [seed + n for n in range(repeat)] if seed is not None else None,
            "followup_mode": followups, "resources": used, "repeat": repeat,
            "independent_auditor": {"model": AUDITOR_MODEL, "rule": AUDITOR_RULE} if independent else None,
            "rows": rows}


def add_summaries(result: dict) -> dict:
    """Metrics are pure functions of the saved rows, so they can be (re)computed from a saved
    run (--resummarise) without asking the model again."""
    from evaluation.answer_metrics import follow_up_summary, summarise_stage5

    def full(rs):
        return {**summarise(rs), "stage5": summarise_stage5(rs), "follow_ups": follow_up_summary(rs)}

    rows = result["rows"]
    result["rounds"] = [full([r for r in rows if r["run"] == n]) for n in sorted({r["run"] for r in rows})]
    result["summary"] = full(rows)
    return result


def _row(group, question, kind, document, body, ms, run, **fields) -> dict:
    v = body.get("verification") or {}
    return {"group": group, "question": question, "kind": kind, "document": document, "run": run,
            "ms": round(ms, 1), "supported": body.get("supported"), "status": v.get("status"),
            "reason": v.get("reason"), "retries": v.get("retries", 0), "missing_terms": v.get("missingTerms"),
            "llm_calls": llm_calls(body), "error": (body.get("error") or {}).get("error", {}).get("code"),
            **fields, "response": body}


def audit(nli, settings, rows: list[dict], titles: dict[str, str]) -> None:
    """Score each returned answer's claims against the passages it was given (production verifier)."""
    from app.services.answering.verifier import AnswerVerifier

    verifier = AnswerVerifier(
        nli, entailment_threshold=settings.verify_entailment_threshold,
        contradiction_threshold=settings.verify_contradiction_threshold,
        premise_window=settings.verifier_premise_window, title_prefix=settings.verifier_title_prefix,
    )
    for row in rows:
        body = row["response"]
        if not body.get("supported"):
            row["audit"] = None
            continue
        passages = [s["excerpt"] for s in sorted(body["sources"], key=lambda s: s["sourceNumber"])]
        # The same evidence the pipeline uses: sources the answer credits (inline [n] or listed).
        listed = [s["sourceNumber"] for s in body["sources"] if s["cited"]]
        v = verifier.verify(body["answer"], passages, document_title=titles[row["document"]], listed_sources=listed)
        row["audit"] = {
            "status": str(v.status), "model_error": v.model_error,
            "claims": [{"text": c.claim.text, "citations": c.claim.citations, "evidence": c.evidence,
                        "evidence_from": c.evidence_from, "verdict": str(c.verdict),
                        "entailment": c.entailment, "contradiction": c.contradiction,
                        "fabricated": c.fabricated, "skip_reason": c.claim.skip_reason}
                       for c in v.checks],
            "invalid_citations": sorted({n for c in v.checks for n in c.claim.citations
                                         if not 1 <= n <= len(passages)}),
        }


# --- Summaries ----------------------------------------------------------------------------------


def _ratio(n: int, d: int) -> dict:
    return {"count": n, "of": d, "rate": round(n / d, 3) if d else None}


def _share(items, key) -> dict:
    return _ratio(sum(bool(r[key]) for r in items), len(items))


def _stage_timings(rows: list[dict]) -> dict:
    stage_ms: dict[str, list[float]] = {}
    for r in rows:
        trace = r["response"].get("trace") or {}
        t = trace.get("timingsMs") or {}
        for k, v in t.items():
            stage_ms.setdefault(k, []).append(v)
        for k, v in ((trace.get("retrieval") or {}).get("timingsMs") or {}).items():
            stage_ms.setdefault(f"retrieval.{k}", []).append(v)
        # Sums per request, so a retry shows up as cost.
        gen = [v for k, v in t.items() if k.startswith("generation_")]
        ver = [v for k, v in t.items() if k.startswith("verification_")]
        if gen:
            stage_ms.setdefault("generation_all", []).append(sum(gen))
        if ver:
            stage_ms.setdefault("verification_all", []).append(sum(ver))
        if "generation_2" in t:
            stage_ms.setdefault("retry_cost", []).append(t["generation_2"] + t.get("verification_2", 0.0))
    return {k: {"n": len(v), "p50": round(pct(v, 0.5), 1), "p95": round(pct(v, 0.95), 1)}
            for k, v in sorted(stage_ms.items())}


def summarise(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["group"] == "answerable"]
    una = [r for r in rows if r["group"] == "unanswerable"]
    fol = [r for r in rows if r["group"] == "follow_up" and r["should_rewrite"]]
    ctl = [r for r in rows if r["group"] == "follow_up" and not r["should_rewrite"]]

    # Abstention over answerable + unanswerable: a refusal is correct only on an unanswerable question.
    refused = [r for r in ans + una if r["supported"] is False]
    correct_refusals = sum(r["group"] == "unanswerable" for r in refused)

    audited = [r for r in rows if r["group"] in ANSWERED_GROUPS and r.get("audit")]
    claims = [c for r in audited for c in r["audit"]["claims"] if c["verdict"] != "skipped"]
    attributed = [c for c in claims if c["evidence_from"] != "all_sources"]  # tied to a credited source
    verdicts = Counter(c["verdict"] for c in claims)

    # First drafts as the pipeline verified them (Phase 5 only: Phase 4 never verified drafts).
    first_drafts = [a[0] for r in rows if r["group"] in ANSWERED_GROUPS
                    for a in [(r["response"].get("trace") or {}).get("attempts") or []]
                    if a and a[0].get("claims")]
    draft_claims = [c for a in first_drafts for c in (a.get("claims") or []) if c["verdict"] != "skipped"]

    retried = [r for r in ans + fol + ctl if r["retries"]]
    all_ms = [r["ms"] for r in rows if not r["error"]]

    def latency(items):
        ms = [r["ms"] for r in items if not r["error"]]
        return {"p50": round(pct(ms, 0.5)), "p95": round(pct(ms, 0.95)), "max": round(max(ms)) if ms else 0}

    return {
        "answerable": {
            "n": len(ans), "answered": _share(ans, "answered"), "grounded": _share(ans, "grounded"),
            "statuses": dict(Counter(f"{r['status']}/{r['reason']}" for r in ans)),
            "false_refusals": sorted(r["question"] for r in ans if r["supported"] is False),
        },
        "unanswerable": {
            "n": len(una), "abstained": _share(una, "abstained"),
            "by_reason": dict(Counter(str(r["reason"]) for r in una)),
            "false_acceptances": sorted(r["question"] for r in una if r["supported"] is not False),
        },
        "abstention": {"precision": _ratio(correct_refusals, len(refused)),
                       "recall": _ratio(correct_refusals, len(una))},
        "claims_final_answers": {
            "answers_audited": len(audited), "claims": len(claims),
            **{k: _ratio(verdicts.get(k, 0), len(claims)) for k in ("supported", "unsupported", "contradicted")},
            "answer_status": dict(Counter(r["audit"]["status"] for r in audited)),
            # coverage: claims tied to a source the answer credits; inline: with their own [n]
            "citation_coverage": _ratio(len(attributed), len(claims)),
            "inline_citations": _ratio(sum(c["evidence_from"] == "cited" for c in claims), len(claims)),
            # correctness: of the attributed claims, those the credited source(s) entail
            "citation_correctness": _ratio(sum(c["verdict"] == "supported" for c in attributed), len(attributed)),
            "evidence_from": dict(Counter(c["evidence_from"] for c in claims)),
            "answers_with_invalid_citations": sum(bool(r["audit"]["invalid_citations"]) for r in audited),
        },
        "claims_first_drafts": {
            "drafts": len(first_drafts), "claims": len(draft_claims),
            **{k: _ratio(sum(c["verdict"] == k for c in draft_claims), len(draft_claims))
               for k in ("supported", "unsupported", "contradicted")},
        },
        "retries": {
            "retried": len(retried),
            "outcomes": dict(Counter(f"{r['status']}/{r['reason']}" for r in retried)),
            "success": _ratio(sum(r["status"] == "supported" for r in retried), len(retried)),
        },
        "follow_up": {
            "n": len(fol), "evidence_given": _share(fol, "evidence_given"), "grounded": _share(fol, "grounded"),
            "decisions": dict(Counter(str(r["rewrite"]) for r in fol)),
            "rejected_for": dict(Counter(str(r["rejected_for"]) for r in fol if r["rewrite"] == "rejected")),
        },
        "controls": {"n": len(ctl), "left_alone": sum(r["rewrite"] in ("not_needed", "disabled") for r in ctl),
                     "grounded": _share(ctl, "grounded")},
        "errors": sum(bool(r["error"]) for r in rows),
        "llm_calls_mean": round(statistics.mean(r["llm_calls"] for r in rows), 2) if rows else 0,
        "latency_ms": {"all": {"p50": round(pct(all_ms, 0.5)), "p95": round(pct(all_ms, 0.95)),
                               "mean": round(statistics.mean(all_ms)) if all_ms else 0},
                       "answerable": latency(ans), "unanswerable": latency(una), "follow_up": latency(fol),
                       "stages": _stage_timings(rows)},
    }


def _git() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    return {"commit": run("git", "rev-parse", "--short", "HEAD"),
            "uncommitted_changes": bool(run("git", "status", "--porcelain"))}


def _environment() -> dict:
    import platform

    import httpx
    import psutil
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30)}
    try:
        info["ollama_version"] = httpx.get("http://localhost:11434/api/version", timeout=5).json().get("version")
        tags = httpx.get("http://localhost:11434/api/tags", timeout=5).json()["models"]
        info["ollama_models"] = {m["name"]: m.get("digest", "")[:12] for m in tags}
    except Exception:  # recorded as missing, never fatal: the run itself reports Ollama errors
        info["ollama_version"] = None
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=list(CONFIGS))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--split", choices=splits.SPLITS, default="dev")
    parser.add_argument("--followups", choices=FOLLOWUP_MODES, default="history")
    parser.add_argument("--seed", type=int, default=None, help="Ollama seed of round 1 (round n: seed + n - 1)")
    parser.add_argument("--no-independent", action="store_true", help="skip the independent auditor")
    parser.add_argument("--limit", type=int, help="first N cases and follow-ups only (a smoke run, not a result)")
    parser.add_argument("--only-followups", action="store_true", help="ask the follow-ups only (memory comparison)")
    parser.add_argument("--resummarise", type=Path, metavar="JSON",
                        help="recompute every metric from a saved run's rows (no model calls), in place")
    args = parser.parse_args()
    if args.resummarise:
        saved = json.loads(args.resummarise.read_text())
        for result in saved["results"]:
            add_summaries(result)
        saved["resummarised"] = datetime.datetime.now().isoformat(timespec="seconds")
        args.resummarise.write_text(json.dumps(saved, indent=1, default=str))
        print(f"Recomputed the summaries in {args.resummarise}")
        return
    split = splits.get(args.split)
    lock = splits.require_lock(split.name)
    os.environ["EXPLAINIFY_DATABASE_URL"] = os.environ.get("EXPLAINIFY_EVAL_DATABASE_URL", DEFAULT_DB)
    os.environ["EXPLAINIFY_UPLOAD_DIR"] = tempfile.mkdtemp()

    started = time.perf_counter()
    report = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "repeat": args.repeat,
              "data": split.purpose, "split": split.describe(), "test_lock": lock, "git": _git(),
              "followup_mode": args.followups, "seed": args.seed, "limit": args.limit,
              "only_followups": args.only_followups, "environment": _environment(), "results": []}
    for name in args.configs:
        print(f"Running {name} …", flush=True)
        result = run_config(name, args.repeat, args.split, args.followups, args.seed, not args.no_independent,
                            args.limit, args.only_followups)
        report["results"].append(result)
        if args.json:  # raw rows first, so neither a later failure nor a metric bug loses the run
            args.json.write_text(json.dumps(report, indent=1, default=str))
        add_summaries(result)
        if args.json:
            args.json.write_text(json.dumps(report, indent=1, default=str))
    report["wall_clock_min"] = round((time.perf_counter() - started) / 60, 1)
    print(f"\nWall clock: {report['wall_clock_min']} min, repeat={args.repeat}\n")
    for res in report["results"]:
        print(f"== {res['config']}")
        print(json.dumps(res["summary"], indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1, default=str))
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
