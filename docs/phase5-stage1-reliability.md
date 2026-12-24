# Phase 5 · Stage 1: Reliable answers

*Answer verification, abstention, follow-up rewriting and tracing. Every number here was measured
with a command listed in section 9. All data used so far is **development and validation** data.
The independent test set is built from your PDFs and locked before any tuning; it hasn't been
used yet.*

## 1. The problem

Phase 4 made retrieval good: hybrid + reranking puts the right passage first for 93% of questions.
But retrieval answers *"which passages are about this question?"*, and that is not the same as
*"does the document answer it?"*. For a near miss ("How do I reset my **iPhone**?" asked of a router
manual) the router's reset steps really are the most relevant passage. They pass every relevance
threshold, and llama3.1 then wrote the router's steps as the answer in **6 of 6 runs**. Prompt
changes moved the overall near-miss score only from 30 to 33 of 42 correct (Phase 4, section 9).

So Stage 1 adds checks **after retrieval that are not the LLM**, each with its own job:

```
question ─► rewrite if it's a follow-up      (LLM proposes, code guard decides)
         ─► hybrid retrieval + reranking      (Phase 4, unchanged)
         ─► context selection                 (Phase 4, unchanged)
         ─► coverage check                    (code: does the document mention what it names?)
         ─► generate                          (llama3.1, as before)
         ─► verify each sentence              (local NLI model + exact number/code check)
              supported            → answer
              otherwise            → ONE retry naming the failed sentences
              still failing        → keep the verified sentences if at least half survive
                                     (partial), otherwise "not enough information"
```

## 2. Answer verification

### Why an NLI model, and not the reranker or the LLM itself

| Judge | Question it was trained to answer | Problem as a verifier |
|---|---|---|
| Reranker (ms-marco cross-encoder) | Is passage P **relevant** to query Q? | The router-reset passage *is* relevant to the iPhone question |
| The same LLM, asked to grade itself | (whatever we prompt) | Its errors are correlated with the answer it just wrote; 5–10 s more |
| **NLI cross-encoder** (`nli-deberta-v3-xsmall`, 283 MB) | Does premise P **entail**, **contradict**, or neither (**neutral**) hypothesis H? | Trained for exactly this; small; ~50 ms per sentence on CPU |

The three NLI labels map directly onto the verdicts:

| NLI label | Verdict | Example (premise: the router's reset paragraph) | Measured |
|---|---|---|---|
| entailment | **supported** | "Error E-271 means the upstream DNS server did not answer in time." | entail 0.99 |
| contradiction | **contradicted** | "Hold the RESET button for five seconds." | contra 0.99 |
| contradiction | **contradicted** | "Error E-217 means the upstream DNS server…" (code swapped) | contra 0.98 |
| neutral | **unsupported** | "The FR-200 does not support Wi-Fi 7." (absence ≠ evidence) | neutral 0.92 |

Answer-level status: all sentences supported → **supported**; some → **partial**; none →
**unsupported**, or **contradicted** if any sentence is contradicted.

### Sentence by sentence (`answering/claims.py`)

An answer is split into sentences (claims), each with its citations. A whole paragraph can be
"mostly right" with one invented sentence, and checking sentences separately is what lets the
pipeline name that sentence in the retry, or drop it.

- Lead-ins ("According to the document, …") are stripped.
- Introductions ("Here are the steps:") are skipped.
- A citation stranded after the full stop is reattached to its sentence.
- A sentence without its own citation is checked against, in order:
  1. everything else the answer cites inline;
  2. if the answer has no inline `[n]` at all, the sources the model **listed** in `cited_sources`;
  3. only if the answer credits no source at all, every retrieved passage.

  Step 2 was added in the improvement pass (section 7). llama3.1 usually fills `cited_sources`
  without writing `[n]`, and before the fix those answers were checked against *every* passage,
  so a sentence crediting the wrong source could pass.

### Exact checks on numbers and codes

The NLI model can be lenient about small strings, so there is also a deterministic rule. A claim
containing a number or code that its evidence doesn't contain is **unsupported**, whatever the model
says. Examples: E-271, 4.2.1, 192.168.50.1, `lan.dhcp.pool_end`, and the 7 in "Wi-Fi 7".

- **Tolerated:** "12" matches "twelve", "5GHz" matches "5 GHz", and "E271" matches "E-271".
- **Ignored:** page and source references.
- **Also counts as evidence:** the document title, so "FR-200" isn't flagged when a chunk only says
  "the router".

### Long passages dilute entailment, so premises are windows

NLI models are trained on one- or two-sentence premises. A retrieved chunk holds 3–4 separate facts.

| Premise for "Error E-271 means the upstream DNS server did not answer in time." | Entailment |
|---|---|
| Its own paragraph | 0.99 |
| The whole 4-error chunk | 0.22 |

So each cited passage is cut into sliding windows of N sentences, and the best window counts. This
is the zero-shot approach from SummaC. The design was chosen on the **dev** split:

| Premise (dev split, 58 claims) | AUC | Recall at ≥95% precision |
|---|---|---|
| Whole chunk | 0.899 | 0.31 |
| Whole chunk + title | 0.916 | 0.38 |
| 1-sentence windows | 0.831 | 0.62 |
| 2-sentence windows | 0.925 | 0.81 |
| 2-sentence windows + title | 0.945 | 0.85 |
| 3-sentence windows | 0.939 | 0.81 |
| **3-sentence windows + title** (chosen) | **0.965** | **0.85** |

### Calibration (`python -m evaluation.verifier_calibration`)

**The labelled set** is `evaluation/verification_set.py`: 119 claims over the two Phase 4 documents.
- Each claim is labelled by hand as entailment, neutral or contradiction.
- Each is paired with the **real chunk** produced by the production PDF → extract → chunk path.
- Splits come from a hash of the claim text, not by hand: **dev** 58 claims for design decisions,
  **validation** 61 claims for thresholds only.

**Objective.** Accepting a false sentence is worse than rejecting a true one. So the entailment
threshold is the one with the highest recall while ≥95% of accepted sentences are true.

**Validation results:**

| | Value |
|---|---|
| Entailment threshold | **0.88** |
| Precision | 0.966 |
| Recall | 0.824 |
| AUC | 0.972 |
| False accepts | 1 ("The guest network has its own 5 GHz-only band", entailment 0.94) |
| False rejects | 6 of 34 true claims |
| Contradiction threshold | **0.97** (separates contradicted from unsupported in 92% of rejected false claims) |

These validation numbers are optimistic, because the thresholds were tuned on this same split. The
locked test set will measure them without that bias.

**Corrections made during calibration, disclosed:**
- Three claims were paired with the chunk *before* their evidence (the fact sat in the 120-character
  overlap).
- The script now picks, among chunks containing the anchor, the one sharing most terms with the
  claim (what retrieval would pick). The three anchors now point at the evidence phrase.
- That fixed data errors only. No label or threshold was changed to improve a number.

**The model's blind spots, measured.**
- Some plain restatements score near zero.
- "Divide 72 by the rate to find how many years it takes for money to double", against a window
  containing that exact sentence, scored entailment 0.01 and neutral 0.98.
- 18% of true validation claims are rejected, so verification will sometimes turn a correct answer
  into a retry or an abstention. The end-to-end cost is in section 6.
- A larger NLI model (`nli-deberta-v3-small`) was compared on validation data in the improvement
  pass: section 7.3. Production still uses `xsmall`.

## 3. Abstention: the coverage check (`answering/coverage.py`)

Verification checks that the answer matches its passages. It can't notice that the passages are
about a *different thing* than the question. "Hold the RESET button for twelve seconds [1]" is
entailed by the router passage, and is exactly the wrong answer to the iPhone question.

The coverage check runs **before** generation. It takes the question's *specific* terms and looks
for them in the **whole document**, not only the retrieved passages, because a term elsewhere in
the document is a retrieval problem, not a reason to refuse. The specific terms are:
- codes and identifiers (E-999, FR-200, WPA3, `lan.dhcp.pool_end`);
- name + number pairs (Wi-Fi 7, Windows 11);
- proper nouns and acronyms (iPhone, Einstein).

If any is missing, the answer is "not enough information" with `missingTerms`, and no LLM call is
made.

It deliberately does **not** check plain numbers, ordinary words, or document-structure words:

| Not checked | Why |
|---|---|
| Plain numbers | "at least 8 characters?" is answerable when the document says twelve |
| Ordinary words | Synonyms: "phone" vs "handset" |
| Structure words | "chapter 3", "Section 2" |

Measured on the Phase 4 questions, which are development data:

| | Result |
|---|---|
| Answerable questions wrongly refused | **0 of 43** |
| Unanswerable questions refused | **5 of 8**: E-999, iPhone, Wi-Fi 7, World Cup, Australia |
| Not caught | "monthly price", "sourdough bread", "heart transplant cost": no specific term, so they rely on retrieval thresholds and the LLM |

Known false refusal: a question using an acronym the document only spells out (or the reverse).
The answer names the missing term so the learner can rephrase. Its real false-refusal rate needs the
independent test set.

## 4. Bounded retry

- `EXPLAINIFY_VERIFY_MAX_RETRIES` is 0 or 1. Settings rejects 2 or more.
- The retry prompt lists the sentences that failed and asks for complete, cited sentences only, or
  `supported: false`.

| Situation | What happens |
|---|---|
| After the retry, any draft is supported | That draft is returned |
| The best draft is partial, and the partial rule allows it | It's returned with the failed sentences **removed**, and `status: partial` |
| The best draft is partial, and the partial rule refuses it | Standard abstention, `reason: failed_verification`; `trace.partialRejected` says why |
| Nothing verified | Standard abstention, `reason: failed_verification` |
| The model itself says the sources don't answer | No retry; a retry wouldn't make the sources answer it |
| The NLI model can't load | The answer is returned as **unverified**; the exact number/code checks still run |

**The partial rule** (improvement pass). A trimmed answer is returned only when what is left is
both grounded and useful:

- **Grounded:** each kept sentence was entailed by a source the answer itself credits (its own
  `[n]`, the answer's other `[n]`, or the listed `cited_sources`). A sentence that passed only
  against "every passage" has nothing tying it to the source it would be shown with
  (`partialRejected: no_cited_support`).
- **Useful:** at least half of the checked sentences survive (`EXPLAINIFY_VERIFY_PARTIAL_MIN_FRACTION`,
  default 0.5). One step of five is a fragment, not an answer (`partialRejected: too_little_left`).
- The kept sentences are shown with the sources they were verified against, and nothing else.

"Useful" is a proxy: the code does not check that the kept sentences answer the question, only
that most of the drafted answer survived. The 0.5 default is a policy choice, not a tuned value.

The worst case is 2 generations + 2 verifications (+1 rewrite call). Tests assert a third generation
is never requested.

## 5. Follow-up rewriting (`answering/rewriter.py`)

"What about the turnover requirement?" retrieves badly on its own. Three steps, cheapest first:

1. **Gate (code).** Rewrite only with history AND a sign of dependence:
   - a pronoun ("How do I fix **it**?");
   - a follow-up opener ("What about…", "And…");
   - a quantifier with no noun after it ("How many can I add?", "Which one is faster?"), added in
     the improvement pass;
   - fewer than 2 content terms ("Why?").

   Self-contained questions never cost an LLM call.
2. **LLM rewrite** at temperature 0. It is told to only resolve references, using conversation
   words. History answers are **datamarked** like sources, because they quote document text.
3. **Guard (code).** The rewrite is **rejected**, and the question as asked is used, if any of
   these hold (`trace.rewrite.rejectedFor`):

   | Check | Rejects | Example |
   |---|---|---|
   | `new_terms` | a word whose stem appears in neither the follow-up nor the conversation | "…for **Acme Ltd**", "**2 million**", "for **small businesses**" |
   | `dropped_terms` | a code, number or name of the follow-up that isn't in the rewrite verbatim (case, hyphens and spacing ignored) | "What about **E-521**?" → "What about error **E-512**?" |
   | `too_long` | more than 8 added words (`MAX_ADDED_WORDS`) | "it" replaced by a whole sentence of the previous answer |

   The first check alone can't catch the E-521 case: E-512 was in the conversation, so every word
   of the bad rewrite was "known". An injected instruction in an earlier answer can at most
   rearrange words the conversation already contains, and can't remove a term the learner typed.

The guard, not the prompt, is the safety mechanism. `question` in the response is always what the
learner typed. `rewrittenQuestion` and `trace.rewrite` show what was used and why.

## 6. Results

**Data.** Development data only: the 43 answerable and 8 unanswerable Phase 4 questions, plus 10
follow-ups and 2 standalone controls. Each was run **3 rounds** under both configurations, through
the real `/ask` endpoint with real llama3.1, retrieval and NLI models (189 requests per
configuration). The locked independent test set doesn't exist yet: it will be written from your
PDFs before any further tuning.

**Raw outputs** in `backend/evaluation/results/`:
- `phase5-stage1-answers-3rounds.json`: every response with its full trace;
- `-report.txt` and `-examples.txt`: produced by `python -m evaluation.answer_report`;
- `.log`: the run log.

The single-round run from before the improvement pass is kept unchanged as
`phase5-stage1-answers.json`.

**How "claims" are counted.** After each configuration, every returned answer was scored by the
production verifier against the sources it credits. This puts Phase 4's answers, which were never
verified, on the same footing as Phase 5's. Those rates are **the verifier's opinion**, with its
measured blind spots (section 2). "Grounded" is the model-independent check: the answer cites a
passage containing the question's evidence phrase.

### 6.1 Phase 4 vs Phase 5 (3 rounds, counts summed)

| | Phase 4 | Phase 5 |
|---|---|---|
| Answerable answered | 129/129 (100%) | 112/129 (86.8%): 106 supported, 6 partial |
| Answerable grounded | 110/129 (85.3%) | 103/129 (79.8%) |
| Unanswerable refused | 20/24 (83.3%) | **24/24 (100%)**: 15 no relevant passages, 9 not in document |
| Abstention precision (refusals that were right) | 20/20 (100%) | 24/41 (58.5%) |
| Abstention recall (unanswerable refused) | 20/24 (83.3%) | **24/24 (100%)** |
| Follow-ups: evidence given to the LLM | 27/30 | **30/30** |
| Follow-ups: grounded | 18/30 | **21/30** |
| Controls left unchanged | 6/6 | 6/6 |
| LLM calls per question | 0.92 | 1.32 |
| Errors | 0 | 0 |

Per-round ranges are in `-report.txt`. Answerable answered was 43 in every Phase 4 round and
36–38 in Phase 5.

### 6.2 Claims and citations (audit of the answers actually returned)

| | Phase 4 | Phase 5 |
|---|---|---|
| Answers audited | 165 | 142 |
| Claims supported | 123/182 (67.6%) | 164/164 (100%)* |
| Claims unsupported | 52/182 (28.6%) | 0 |
| Claims contradicted | 7/182 (3.8%) | 0 |
| Answers: supported / partial / unsupported / contradicted | 109 / 4 / 45 / 7 | 142 / 0 / 0 / 0 |
| Citation coverage (claim tied to a source the answer credits) | 165/182 (90.7%) | 152/164 (92.7%) |
| Inline `[n]` citations | 16/182 (8.8%) | 33/164 (20.1%) |
| Citation correctness (credited source entails the claim) | 114/165 (69.1%) | 152/152 (100%)* |

\* Circular by construction: Phase 5 only returns what this same verifier accepted. The informative
Phase 5 numbers are its **first drafts**, as the pipeline verified them: 119/174 claims supported
(68.4%), 47 unsupported (27.0%), 8 contradicted (4.6%). That is the same distribution as Phase 4's
returned answers, which is expected: same LLM, same prompts.

### 6.3 Retries and rewriting

- **Retries:** 54 of 165 answerable, follow-up and control requests were retried. After the retry:

  | Outcome | Count |
  |---|---|
  | Supported | 25 (46.3%) |
  | Partial | 6 |
  | Failed verification | 17 |
  | Model refused | 6 |

  No request generated more than twice.
- **Rewriting:** 30 follow-up requests.

  | Decision | Count | Detail |
  |---|---|---|
  | Rewritten | 24 | |
  | Rejected, dropped terms | 3 | "What about E-521?" → "…E-512?" every round. The original was used, and the answer was grounded 3/3 |
  | Rejected, too long | 3 | The pasted-in "doubles my money" rewrite every round |

  "How many can I add?" is now rewritten ("How many mesh satellites can I add?"), but its answers
  still didn't cite the evidence passage (0/3 grounded).

  | Follow-up | Phase 4 grounded | Phase 5 grounded | Why |
  |---|---|---|---|
  | "How do I fix it?" | 0/3 | **3/3** | Rewrite |
  | "How do I turn it on?" | 0/3 | **3/3** | Rewrite |
  | "Can those devices see my printer?" | 0/3 (answered 3/3) | 0/3 (answered 0/3) | Verifier miss |
  | "How long until it doubles my money?" | 3/3 | 0/3 | Verifier miss |

### 6.4 Latency (p50 / p95, ms)

| Stage | Phase 4 | Phase 5 |
|---|---|---|
| Retrieval total | 124 / 289 | 117 / 297 |
| ↳ embed / search / rerank | 23 / 6 / 93 | 12 / 6 / 95 |
| Coverage check | n/a | 0 / 0 (cached vocabulary) |
| Rewrite (only follow-ups call the LLM) | n/a | 0 / 3,130 |
| Generation, first draft | 9,683 / 17,998 | 8,931 / 15,944 |
| Verification, first draft | n/a | 126 / 287 |
| Retry cost (2nd generation + verification, n=54) | n/a | 8,308 / 15,740 |
| **Total, all requests** | **9,373 / 18,200** | **11,225 / 23,046** |
| Total, answerable | 9,552 / 17,803 | 11,741 / 23,907 |
| Total, unanswerable | 145 / 16,126 | 158 / 222 |

Verification itself is cheap (~0.1 s). The cost of Phase 5 is the **retries**: each one is
another LLM generation.

### 6.5 What the false refusals are (17 answerable requests refused)

Each refused answer was checked against the source it credited:

| Cause | Requests | Questions |
|---|---|---|
| **Verifier miss**: the credited source states the claim almost word for word, and the NLI model scored it low | 12 | Money doubles (rule of 72, entailment 0.02), heart valves (0.14), air from photosynthesis (0.02), router too hot (contradiction 0.99 on a verbatim sentence): 3 rounds each |
| Near-threshold miss after an invalid citation | 3 | Visitors' phones: the model credited a source number that didn't exist; the fallback to every passage scored 0.83 (threshold 0.88); on the retry the model refused |
| **Citation error correctly caught** | 2 | E-301 and E-512 (one round each): the model credited a passage that doesn't contain the code. Phase 4 answered these 3/3, but grounded 0/3 |

So 15 of the 17 false refusals come from the verifier model, not from the pipeline's logic. On
validation, the larger NLI model rejected 1 of 34 true claims, against 6 of 34 for the current one
(section 7.3). Its single miss was the rule-of-72 claim.

### 6.6 Regressions and false positives found

- **A partial answer that isn't useful.** "How do I wipe the router back to how it came from the
  shop?" (3/3 rounds) was answered only with "All Wi-Fi names, passwords and rules are erased." The
  reset step itself was a verifier miss (0.07 on a near-verbatim sentence). The side fact survived,
  and 1 of 2 statements met the "at least half" rule. The usefulness proxy doesn't check that what's
  kept answers the question; this is the false positive that shows it.
- **No false acceptances**: no unanswerable question was answered, in any round.
- Phase 4's unanswerable false acceptances (4/24: the iPhone question 3/3, Wi-Fi 7 1/3) are gone.

### 6.7 Thresholds and the test set

The verifier thresholds (0.88 / 0.97) were set on the validation split before any of these runs,
and nothing was tuned on them afterwards. Every question here is development data. No test data
exists yet, so none was used.

## 7. Improvement pass (after the first evaluation)

### 7.1 Fixes, each with a regression test

| Failure found | Fix |
|---|---|
| "What about E-521?" rewritten to "…E-512?" | Rewrite guard `dropped_terms`: every code, number and name in the follow-up must survive |
| A previous answer pasted into the rewrite | Rewrite guard `too_long`: more than 8 added words |
| "How many can I add?" not recognised as a follow-up | Gate: quantifier with no noun (`elliptical`) |
| Answers without inline `[n]` (most of them) checked against every passage | The verifier uses the model's `cited_sources` (`evidence_from: listed`) |
| Partial answers built from unattributed sentences | The partial rule: credited support only, at least half kept |

### 7.2 Evaluation instrumentation

`answer_eval.py` now keeps every full response and trace, runs N identical rounds, and audits
claims for both configurations. `answer_report.py` produces every table here from the raw file.

### 7.3 Larger NLI model, on validation data only (`python -m evaluation.nli_model_comparison`)

| | `nli-deberta-v3-xsmall` (production) | `nli-deberta-v3-small` |
|---|---|---|
| Premise design chosen on dev | 3-sentence windows + title | 2-sentence windows + title |
| Validation AUC | 0.972 | **0.991** |
| At the production threshold 0.88: precision / recall | 0.966 / 0.824 | **1.000 / 0.941** |
| Dev threshold applied to validation (out-of-sample): precision / recall | 0.962 / 0.735 | **1.000 / 0.941** |
| False accepts / false rejects (of 34 true claims) | 1 / 6 | **0 / 1** (the rule of 72) |
| Contradicted vs unsupported, labelled correctly | 92% | 85% |
| ms per claim (validation workload) | 65 | 86 |
| Peak memory over the current model | n/a | +113 MB alone, +476 MB under the calibration workload |
| Disk | 283 MB | +541 MB |

The larger model's scores fall into two clear groups: true claims ≥ 0.949 except 2, false claims ≤
0.048. Its calibrated threshold of 0.05 just squeezes in one more claim, so 0.05 should not be used.
Production still uses `xsmall`. Switching models, and re-calibrating, is a decision for you.
