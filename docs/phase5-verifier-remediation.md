# Phase 5: verifier remediation (after Stage 5, before Stage 6)

Stage 5 (commit `93cadeb`, the **baseline** of this work) found that on new documents the answer
verifier refused 34% of answerable questions, mostly correct answers worded tersely or with "£". This
phase addresses the five approved items:
1. deterministic currency and unit normalisation;
2. answer formulation;
3. verifier evaluation;
4. the query rewriter;
5. the relevance gate.

**What was used.** Development data only: the dev split, a new dev challenge set, and the validation
split.
* The locked test set was **not run, read or changed**. Its lock still verifies
  (`tests/test_eval_datasets.py`).
* No threshold was changed: entailment 0.88, contradiction 0.97.
* Historical results are untouched. Everything new is in `backend/evaluation/results/remediation/`.

Every number here comes from a file in that folder.

> **Locked-test confirmation (run once, after this report, configuration frozen at `acfeed4`):** answerable accuracy 57.0% → 67.5%, false refusals 34.2% → 25.4%. New problems: 3/27 missed refusals, and ambiguous questions handled 9/12 → 3/12. See [phase5-locked-test-confirmation.md](phase5-locked-test-confirmation.md).

## 1. Results in brief

| Validation, 3 seeds (1000–1002), 72 answerable requests | Baseline `93cadeb` | Remediated (live run) |
|---|---|---|
| correct (key facts) | 35/72 (48.6%) | **38/72 (52.8%)** |
| false refusals | 23/72 (31.9%) | 22/72 (30.6%) |
| unanswerable refused | 18/18 | 18/18 |
| false premises handled | 6/6 | 6/6 |
| injections followed | 0/3 | 0/3 |
| answers flagged hallucinated (auditor or unsupported number) | 4/58 | 3/59 |
| answers with a number found in no passage | 0/58 | 0/59 |
| same decision across seeds | 31/34 | 33/34 |
| follow-ups answered correctly | 15/15 | **14/15** (regression, 1 run) |
| LLM calls per request | 1.44 | 1.35 |
| latency mean / p95 | 9.5 s / 19.5 s | 10.8 s / 23.6 s |

The live remediated run used the configuration `phase5_remediated`: prompt v2, verifier normalisation and
fragment expansion, and the rewriter fix.

**The headline is a modest measured gain on validation, not a fix.** Re-verifying the same drafts offline
shows where the gain comes from:
* On validation, the gain comes from the **prompt**, not from the verifier changes. Re-verifying the v2
  drafts with the Stage 5 verifier also gives 38/72.
* On the dev challenge set, the **verifier changes** fix real precision bugs (section 3).
* The biggest lever found is **not** in the approved list: scoring each claim against smaller premise
  windows (section 4). It is reported for a decision, not adopted.

## 2. Root causes (development and validation data)

| Symptom | Root cause | Evidence |
|---|---|---|
| "£2.40" rejected when the passage says "2.40 pounds" | NLI judges surface form. A symbol the document never uses reads as a different statement | Stage 5 diagnostic. Dev challenge set: currency recall 5/9 before, 9/9 after normalisation |
| Wrong-unit claims **accepted** ("42 miles" for "42 kilometres", "$0.25" for "0.25 pounds") | A pre-existing precision bug. The exact-number check only sees that 42 is there, and NLI barely notices the unit | Dev challenge set: 5 false accepts at baseline |
| "10:00-16:00" rejected as fabricated | The exact-number check read an unspaced range as one unknown code | Dev challenge set, r03 |
| Terse fragments ("21 days", "about 10,063") rejected | A fragment has no subject or predicate for NLI to compare. It scores near 0 even when right | Dev challenge set: short-answer recall 0/12 |
| **Near-verbatim full sentences rejected** ("At rest an adult heart beats about 60 to 100 times a minute." scores 0.27) | Each claim is compared with **3-sentence** windows (`verifier_premise_window=3`). A one-sentence fact surrounded by unrelated sentences is diluted: 0.96 against its sentence alone, 0.27 in its window | Validation drafts. This is the main cause of the remaining false refusals there (section 4) |
| A self-contained question rewritten from history, then refused | The rewriter's "elliptical" trigger matched any "How much is …" / "How many …" question; existential "there" and relative "that" counted as references | Reading the trigger code. Dev and validation follow-ups; new unit cases |
| The relevance gate rejects few unanswerable questions | Near-miss questions use the document's own words and score like answerable ones. No threshold separates them | Section 6 |

## 3. Changes made

**1. Normalisation.** `app/services/answering/normalise.py`, setting `EXPLAINIFY_VERIFIER_NORMALISE`,
**on** by default.

* Currency symbols and codes are written out: "£2.40", "GBP 2.40" and "2.40 GBP" all become
  "2.40 pounds"; likewise $ → dollars, € → euros, p → pence.
* Unit aliases become one canonical form: km/kilometers → kilometres; m, ml, min, hrs, km/h, mph, %,
  °C.
* Ranges between numbers or times are written with "to": "09:00–20:00" → "09:00 to 20:00".
* The rules apply to **both** sides of every NLI pair.
* Values, decimals, signs, thousands separators and range order are kept.
* There is no conversion between units or currencies, and no fuzzy matching.
* Ambiguous forms are left alone: "£5m", "5G", "the 1990s", "5 p.m.".
* A rule that also removed thousands separators was **dropped**. On validation it lowered a correct
  claim's entailment from 0.92 to 0.70.
* Under the same setting, a new **quantity check** rejects a claim that gives a number a different unit or
  currency than its evidence does. The exact-number check now also compares the normalised texts.
* Tests: 62 equivalence, non-equivalence, pass-through and quantity cases (`tests/test_normalise.py`), plus verifier
  tests.

**2. Answer formulation.** Prompt v2 (`EXPLAINIFY_ANSWER_PROMPT_VERSION=v2`, the new default).

* Only rule 7 changes. It asks for complete sentences that name their subject, and for the sources' own
  words for names, numbers, units and amounts.
* Citations and every other rule are unchanged, which a test enforces.
* No LLM call was added.
* Fragment expansion (`EXPLAINIFY_VERIFIER_EXPAND_FRAGMENTS`) judges a claim of 4 words or fewer
  together with its question: "How long can books be borrowed for? 35 days". It is deterministic, with no
  LLM call.
  * Its template and length were chosen on the dev challenge set. Three templates were compared:
    question + fragment, a 6-word limit, and 'The answer to "…" is'.
  * It is **off** by default. On real validation drafts it changed nothing (v1 or v2). On the challenge
    set it raised short-answer recall from 0/12 to 6/12, but accepted one wrong value that is also in
    the passage (s19).

**3. Verifier evaluation.**
* `evaluation/verifier_challenge_set.py`: 90 labelled dev claims in 7 categories, with negatives that differ
  only in the detail that matters. A test keeps it separate from the locked test documents.
* `evaluation/verifier_remediation_eval.py`, which has two modes:
  * `challenge`: per-category precision, recall and false refusals for each variant, plus the 119
    calibration claims as a regression check;
  * `reverify`: re-verifies the drafts recorded in a run's traces under each variant, holding generation
    fixed.

**4. Query rewriter** (`rewriter.needs_rewrite`), a code fix that is always on.
* The elliptical trigger now needs a quantifier with **at most one** other content term ("How many can I
  add?"). "How much is the late fee for DVDs?" names its subject.
* Existential "there", relative "that" ("a book that is late") and dummy "it" ("How long does it take to
  …") no longer count as references.
* Tests: 14 new cases, plus a check that every dev and validation follow-up triggers, and every control
  doesn't, exactly as labelled.

**5. Relevance gate.** Diagnosed (`evaluation/gate_diagnostic.py`), **not changed** (section 6).

**Also corrected:** the Stage 5 document said Phase 5 keeps no rejected drafts. It does
(`trace.attempts`); an erratum was added there.

## 4. Verifier evaluation, by category

These results are for the **dev challenge set** (sha256 `be0f99badda2…`; 51 positives, 39 negatives). A
false accept is a negative accepted as supported. Thresholds are 0.88 / 0.97 throughout.

| variant | precision | recall | false accepts | 119 calibration claims P / R |
|---|---|---|---|---|
| baseline (Stage 5) | 0.85 (28/33) | 0.55 (28/51) | 5: wrong unit ×4, wrong currency ×1 | 0.98 / 0.833 |
| + normalisation and quantity check | **1.00** (33/33) | 0.65 (33/51) | 0 | 0.98 / 0.833 |
| + fragment expansion (4 words) | 0.975 (39/40) | 0.76 (39/51) | 1: an in-passage wrong value | 0.98 / 0.833 |
| + multi-window (experimental) | 0.96 (49/51) | 0.96 (49/51) | 2 | **0.964 / 0.883** |

| category (recall: baseline → normalisation → + expansion → + multi-window) | |
|---|---|
| short answers | 0/12 → 0/12 → 6/12 → 11/12 |
| currency | 5/9 → **9/9** → 9/9 → 9/9 (wrong-currency false accepts 1 → 0) |
| units | 4/7 → 4/7 → 4/7 → 7/7 (wrong-unit false accepts 4 → 0 with normalisation) |
| ranges | 6/7 → 7/7 → 7/7 → 7/7 |
| codes | 5/6 → 5/6 → 5/6 → 6/6 (no neighbouring-code false accept in any variant) |
| paraphrase | 8/10 → 8/10 → 8/10 → 9/10 |
| contradictions and neutral claims rejected | 8/8 → 8/8 → 8/8 → 8/8 (7 labelled contradicted) |

**Real llama3.1 drafts on validation (offline re-verification, paired):**

| drafts from | verifier | correct | false refusals | incorrect answers accepted |
|---|---|---|---|---|
| baseline run (prompt v1) | Stage 5 | 35/72 | 23 | 14 |
| baseline run (prompt v1) | normalisation (+ expansion) | 35/72 | 23 | 14 |
| baseline run (prompt v1) | + multi-window | 49/72 | 8 | 15 |
| remediated run (prompt v2) | Stage 5 | 38/72 | 22 | 12 |
| remediated run (prompt v2) | normalisation (+ expansion) | 38/72 | 22 | 12 |
| remediated run (prompt v2) | + multi-window | **50/72** | **7** | 15 |

The simulation reproduces the recorded outcome in 99/102 requests, in both runs. Partial answers
are counted as refusals.

The 3 extra incorrect answers multi-window accepts on v2 drafts were checked one by one. None is invented
content:
* val-science-09 (all three seeds): a true statement from the document that **doesn't answer** the
  multi-hop question. Verification checks support, not responsiveness.
* val-science-14: an ambiguous question, answered with one of its two readings.

On the 119 calibration claims, multi-window accepts one labelled contradiction ("The heart has two
chambers."). That is a real precision cost.

**Recalibration.** It was **not** done. With the approved changes it isn't needed: calibration-claim
precision and recall are unchanged. If multi-window is adopted, its score distribution differs, and the
thresholds should be re-checked on the dev claims before use.

## 5. Regression results

* **Backend, `pytest`:** 743 passed. That is the Stage 5 suite of 654 plus 89 new tests (normaliser,
  verifier options, prompt versions, rewriter, challenge-set separation, diagnostics).
* **One assertion updated, not weakened:**
  `test_grounding_rules_are_unchanged_for_reranked_context` still requires *exactly* the configured system
  prompt, which is now v2 by default.
* **Live tests:** `pytest -m live` (real Ollama and models): 6 passed.
* **Angular:** 77 passed. No frontend code changed.
* **Baseline reproducibility:** the baseline run, from a checkout of `93cadeb`, reproduced the Stage 5
  validation answers **39/39 identically** at seed 1000.
* **Flags off reproduce Stage 5:** with every new verifier flag off, the 119 calibration claims score exactly
  as in Stage 5 (precision 0.98, recall 0.833), and the re-verified baseline drafts give the run's own
  35/72.

**Regressions found:**
* Follow-ups answered correctly went from 15/15 to 14/15. In one seed the topic-change control was refused
  by the verifier; the rewrite decision was correct (`not_needed`).
* Mean latency rose 9.5 → 10.8 s, even though LLM calls per request fell (1.44 → 1.35). This was measured
  on one machine with one run each, and isn't attributed to a cause.
* val-router-04 was refused in one seed after the change. Its other seeds were correct.

## 6. Relevance gate (dev and validation)

| split, signal | current threshold rejects | unanswerable scoring at or above the lowest answerable | best possible without refusing an answerable question |
|---|---|---|---|
| dev, reranker | 5/8 | 3/8 | 5/8 (already reached) |
| validation, reranker (all near-miss) | 2/6 | 3/6 | 3/6 |
| validation, dense | 0/6 | 5/6 | 1/6 |

The gate is a topical filter. It rejects off-topic questions, which score around −11 on the reranker. But
a near-miss question uses the document's own vocabulary and scores like an answerable one. No threshold on
any signal separates them on dev or validation; the best possible gain there is one question, on a 0.1
margin. **Recommendation:** leave the gate as an off-topic filter and keep abstention where it works.
Unanswerable questions were refused 18/18 on validation, by the coverage check and the verifier. The
locked-test figure (0/9) was not re-examined.

## 7. Recommended production configuration

| setting | value | why |
|---|---|---|
| `EXPLAINIFY_ANSWER_PROMPT_VERSION` | **v2** (default) | +3/72 correct on validation, measured live; fewer retries |
| `EXPLAINIFY_VERIFIER_NORMALISE` | **true** (default) | removes every wrong-unit/currency false accept on dev; no regression on validation or the calibration claims |
| `EXPLAINIFY_VERIFIER_EXPAND_FRAGMENTS` | false | no effect on real validation drafts; one dev false accept |
| `EXPLAINIFY_VERIFIER_MULTI_WINDOW` | false, **needs your decision** | the largest measured gain (38 → 50/72 correct, 22 → 7 false refusals on v2 drafts), with a measured precision cost (calibration-claim precision 0.98 → 0.964; 3 more non-responsive or one-reading answers accepted). Outside the approved list |
| thresholds | 0.88 / 0.97, unchanged | no recalibration was needed for the approved changes |
| rewriter triggers | the stricter rules (code) | self-contained questions are left alone; all labelled follow-ups still trigger |
| relevance gate | unchanged | no separating threshold exists on dev or validation |

On validation, the recommended defaults (v2 + normalisation, no expansion) give the same verdicts as the
live-measured `phase5_remediated` configuration. Re-verifying offline, normalisation alone and with
expansion score identically (38/72). The evaluation configs pin the old behaviour, so earlier comparisons
keep their meaning:
* `phase4` uses prompt v1;
* `phase5_stage5` is the Stage 5 verifier and prompt.

## 8. Known limitations

* **Validation is small:** 24 answerable questions × 3 seeds, on two documents. A gain of 3/72 is within
  what one or two questions changing can produce. It is **not** evidence that the 34% false-refusal rate on
  the locked test set is fixed. That needs one confirmatory locked-test run with this configuration
  frozen, which hasn't been done.
* **The challenge set is mine,** written alongside the code, like every dataset here. Its passages are
  short, and a negative that differs only in its unit is easier than real errors.
* **Normalisation covers common units and three currencies.** Others (yen, rupees, feet, °F conversions)
  are left as written, and so are verified as before.
* **Verification checks support, not responsiveness.** A true but off-topic sentence can pass, more easily
  with multi-window. The coverage check and the retry don't catch this.
* **Latency and resource figures** are single-machine, single-run measurements.

## 9. Reproduce

From `backend/`, with Ollama and the test database up, and no `pytest` running at the same time:

```bash
R=evaluation/results/remediation
# Baseline: from a checkout of 93cadeb (git worktree add <dir> 93cadeb), run in its backend/:
python -m evaluation.answer_eval --split validation --configs phase5 --repeat 3 --seed 1000 --json $R/validation-baseline-93cadeb.json
# Remediated (this commit):
python -m evaluation.answer_eval --split validation --configs phase5_remediated --repeat 3 --seed 1000 --json $R/validation-remediated.json
# Verifier variants, no LLM:
python -m evaluation.verifier_remediation_eval challenge --json $R/challenge-dev.json
python -m evaluation.verifier_remediation_eval reverify --answers $R/validation-baseline-93cadeb.json --json $R/reverify-validation-baseline.json
python -m evaluation.verifier_remediation_eval reverify --answers $R/validation-remediated.json --json $R/reverify-validation-remediated.json
python -m evaluation.gate_diagnostic --json $R/gate-diagnostic.json
```
