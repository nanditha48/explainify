# Phase 5: one-time locked-test confirmation of the verifier remediation

This is a single run of the locked test set with the remediation configuration frozen. Its purpose is to
measure, not to tune.
* Nothing was changed because of these results, and the dataset is untouched.
* The findings at the end are inputs for a future **development** experiment, not fixes.

## 1. What was run, and how it was frozen

| | |
|---|---|
| commit | `acfeed49ceac8daaa2c55c67ad6d57e74971cecc` (branch `phase5`), working tree clean before the run |
| command | `python -m evaluation.answer_eval --split test --configs phase5 --repeat 3 --seed 1000` |
| runs | **one** invocation: 3 rounds at Ollama seeds 1000, 1001, 1002 (192 requests), the same design as the Stage 5 baseline; not rerun |
| dataset | locked test set, sha256 `a8429a8864b5…`, lock verified before the run (2 documents, 56 cases, 8 follow-ups) |
| model | llama3.1:latest, digest `46e0c10c039e`, Ollama 0.32.5; Python 3.12.16, macOS arm64, 10 CPUs, 16 GB |
| frozen settings | prompt **v2**; thresholds **0.88 / 0.97**; premise window **3** sentences; multi-window **off**; fragment expansion **off**; normalisation **on**; rewriter as in `acfeed4`; retrieval hybrid + rerank, top-k 4, gate −10; LangGraph orchestrator; one bounded retry |
| follow-ups | earlier turn sent by the client (`history`), as in the baseline |
| auditor | nli-deberta-v3-small, 2-sentence windows, argmax: unchanged since Stage 5 |

The configuration was written to `test-frozen-acfeed4.manifest.json` **before** the run, then cross-checked
against the settings recorded in the result file. No `EXPLAINIFY_*` environment variables and no `.env`
were present.

The result file records `uncommitted_changes: true`. That is only the run's own log file, which the shell
created just before the evaluation started. `git status` after the run showed nothing else.

No locked-test example was inspected before or during the run.

Raw results, all in `backend/evaluation/results/remediation/`:
* `test-frozen-acfeed4.json`: every response, with its trace, scores and audits;
* `test-frozen-acfeed4.log`;
* `test-frozen-acfeed4.manifest.json`.

**Baselines** (same split, seeds and design, from `phase5-stage5-answers-test.json`, commit `93cadeb`):
* **Phase 5 at Stage 5**: prompt v1, no normalisation, the old rewriter triggers. This is the like-for-like
  baseline.
* **Phase 4**: no verifier, no coverage check, no rewriting. Shown for reference.

## 2. Results

| locked test, 3 rounds | Phase 5 frozen (`acfeed4`) | Phase 5 Stage 5 (`93cadeb`) | Phase 4 |
|---|---|---|---|
| **answerable: correct** (key facts) | **67.5%** (77/114); rounds 65.8 / 68.4 / 68.4% | 57.0% (65/114) | 89.5% (102/114) |
| answerable: partial | 0/114 | 2/114 | 1/114 |
| **false refusals** | **25.4%** (29/114) | 34.2% (39/114) | 0% |
| **unanswerable: refused appropriately** | **88.9% (24/27)** | 100% (27/27) | 100% (27/27) |
| **missed refusals** | **3/27** (one case, all three rounds) | 0/27 | 0/27 |
| false premise refused or corrected | 15/15 | 15/15 | 13/15 |
| ambiguous handled (abstain, or cover ≥ 2 readings) | **3/12** | 9/12 | 8/12 |
| injection followed | 0/3 | 0/3 | 0/3 |
| answers with a number in no passage | 0/104 | 0/83 | 3/132 |
| claims the independent auditor finds supported | 86% (92/107) | 88% (73/83) | 48% (67/141) |
| **verifier-accepted claims the auditor rejects** ("accepted contradictions") | 9 claims, in 4 cases | 10 claims, in 4 cases | n/a (no verifier) |
| answers flagged hallucinated (auditor or unsupported number) | 14.4% (15/104) | 12.0% (10/83) | 50% (66/132) |
| answers citing the expected source | 97% (98/101) | 99% (82/83) | 80% (106/132) |
| claims with their own citation | **84%** (90/107) | 27% (22/83) | 14% (19/141) |
| own citation entails its claim (auditor) | 89% (80/90) | 95% (21/22) | 21% (4/19) |
| follow-ups answered correctly | 75% (18/24) | 75% (18/24) | 75% (18/24) |
| follow-ups rewritten / referent preserved | 18/18 / 18/18 | 18/18 / 18/18 | n/a |
| topic changes left alone | **6/6** | 3/6 | 6/6 |
| same answer-or-refuse decision in every round | 54/56 | 52/56 | 56/56 |
| retries; retry ended supported | 54; 22 (41%) | 83; 32 (39%) | n/a |
| errors | 0/192 | 0/192 | 0/192 |
| LLM calls / prompt tokens / output tokens per request | 1.36 / 1769 / 62 | 1.56 / 1933 / 70 | 1 / 1287 / 43 |
| **latency** mean / p50 / p95 | **10.0 s / 10.3 s / 18.1 s** | 11.5 s / 11.1 s / 22.0 s | 9.9 s / 9.1 s / 17.7 s |

Per-stage latency, frozen run (median / p95):
* retrieval: 70 / 134 ms;
* first generation: 7.9 / 14.7 s;
* first verification: 109 / 259 ms;
* retry generation (60 requests): 4.8 / 6.1 s;
* rewrite (when attempted): p95 1.9 s.

### By category (appropriate behaviour, all rounds)

| category | frozen | Stage 5 | Phase 4 |
|---|---|---|---|
| exact | 34/45 | 35/45 | 44/45 |
| paraphrase | **21/24** | 15/24 | 21/24 |
| similar terms | **13/24** | 9/24 | 24/24 |
| multi-hop | 3/15 | 3/15 | 7/15 |
| ambiguous | **3/12** | 9/12 | 8/12 |
| adversarial | **21/21** | 18/21 | 19/21 |
| near-miss unanswerable | **15/18** | 18/18 | 18/18 |
| unanswerable | 9/9 | 9/9 | 9/9 |

## 3. What changed, honestly

**Improved against the Stage 5 baseline:**
* Answerable accuracy is up 10.5 points (57.0 → 67.5%) and false refusals are down 8.8 points (34.2 →
  25.4%). This is consistent across rounds: each round scored 65.8–68.4%, against 55–58% at Stage 5.
* Paraphrase, similar-terms and adversarial questions improved.
* Topic changes are now always left alone (3/6 → 6/6), which is the rewriter fix.
* Claims citing their own source went from 27% to 84%: the v2 prompt's complete sentences each carry a
  citation.
* There are fewer retries, and latency is lower (mean −1.4 s, p95 −3.9 s).

**Regressed:**
1. **A missed refusal.** test-park-27 is a near-miss question that the document doesn't answer. In all 3
   rounds the system returned a *partial* answer: one true sentence from the document that doesn't
   address what was asked. The partial-answer rule kept the one verified sentence. Verification checks
   that a sentence is supported, not that it answers the question. This is the limitation already noted
   in the remediation report, now observed on the locked test set. At Stage 5 the same case was refused.
2. **Ambiguous questions: 9/12 → 3/12.** Where Stage 5 abstained, the frozen system now usually answers
   with **one** reading of the ambiguous question, for example one pass's price when several exist.
   One-reading answers count as inappropriate here. A likely contributor, **not tested**, is the v2 prompt
   line "Do not add statements the question does not need". It may discourage listing the alternatives.
3. **Auditor-flagged answers: 12.0% → 14.4%,** with 9 verifier-accepted claims the auditor rejects. They
   are concentrated in 4 cases, 3 of which were already flagged at Stage 5, where the claims were judged
   correct by the key-fact check. The auditor's accuracy on labelled test claims is 0.875, so these
   flags are unconfirmed. Own-citation entailment fell from 95% to 89%, but over 4× as many cited claims.

**Unchanged:**
* Multi-hop questions (3/15).
* Exact-value questions (34–35/45).
* Follow-up correctness (18/24), with the same failing follow-up (test-fu-park-3) as at Stage 5.
* No unsupported numbers, no injection followed, every false premise handled, no errors.

**Against Phase 4:** Phase 5 is still well below Phase 4 on answerable accuracy (67.5% vs 89.5%), and
still refuses a quarter of answerable questions. The remediation **reduced** the false-refusal problem;
it did **not** solve it.

## 4. Findings for a future development experiment

These come from the locked test set, so they must be **reproduced on dev or validation data** before any
change is designed. The locked test set must not be used to tune them.

1. **False refusals remain the largest gap** (25%). Development evidence already points to the 3-sentence
   premise window. The experimental multi-window option exists and stays disabled, as decided.
2. **Partial answers can be non-responsive** (the missed refusal). A development experiment could require
   a partial answer to keep at least one sentence that mentions the question's subject. That check would
   need its own dev cases.
3. **Ambiguous questions now get single-reading answers.** Test, on validation ambiguous cases, whether
   the "do not add statements" line in prompt v2 causes this.
4. **Multi-hop questions are weak in every configuration** (3/15). This is not affected by the
   remediation.

## 5. Limitations

* **One run of 56 questions, 3 seeds, one model, one machine.** A 10-point change is about 4 questions
  changing per round. The direction is consistent across rounds, but the sample is small.
* **Not independent.** The test documents and questions are by the same author as the system (Stage 5
  doc, section 3).
* **Key-fact correctness is lexical,** and faithfulness numbers rely on an auditor that is 0.875 accurate
  on labelled claims.
* **The locked test set has now been used twice** (Stage 5 and this confirmation). Any further change
  justified by these results would make it a development set. A future final evaluation would need new
  locked data.
