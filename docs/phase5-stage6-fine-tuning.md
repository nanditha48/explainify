# Phase 5, Stage 6: Fine-tuning experiments

**Question:** can fine-tuning measurably improve Explainify compared with its existing prompting and RAG
architecture? This is an experiment, not a model replacement: the production model stays
`llama3.1` (8B, Ollama), and nothing in the app changes unless a setting selects the fine-tuned model.

**Result in brief** (measured 2026-12-27; details in §7, conclusions in §8):
- **Setup.** One LoRA run on Llama-3.2-1B-Instruct:
  - 292 examples distilled from llama3.1, covering explanations, quizzes and RAG answers
  - RAG examples weighted ×3
  - 1.57 h on a laptop, peak memory 8.2 GB
- **Explanations: better format.** Production prompt rules were met 76% of the time, against 36% for
  the base 1B (p ≈ 1e-20). The base model with the teacher's guidance in its prompt reached 39%;
  llama3.1 reached 71%. Factual accuracy was not measured.
- **Quizzes: not fixed.**
  - In a blinded sample, the answer keys were correct 12% of the time, against 13% for the base 1B
    and 90% for llama3.1. Both 1B models are unusable for quizzes.
  - An NLI score of 99% "supported" was an artefact of rationales copied from the source text.
- **RAG: drafts improved.** Without the verifier, 21% of answers had an unsupported or contradicted
  claim, against 53% for the base 1B.
- **RAG in the production pipeline:**
  - 50% correct, against 38% for the base 1B. That gain is not significant (n=32, p=0.39).
  - It is significantly worse than llama3.1's 75% (p=0.008).
  - It is about 5× faster.
- **General knowledge.** 35/40 against 34/40: no measurable forgetting.
- **Decision.** **llama3.1 stays the default; nothing in the app changed.** The fine-tuned model is
  opt-in only (`EXPLAINIFY_MODEL=explainify-ft-1b`). This is a partial negative result: fine-tuning
  taught the small model the format, not the knowledge.

---

## 1. Fine-tuning fundamentals

A pre-trained language model has learned, from a very large amount of text, to predict the next
token. An *instruction-tuned* model (Llama-3.2-1B-**Instruct**, llama3.1-**Instruct**) has had a
second training stage that teaches it to follow chat instructions. **Fine-tuning** is a third stage:
more training, on a small dataset of our own, so the model's behaviour shifts towards ours.

What fine-tuning can and cannot do:

| It can change | It cannot (or should not) do |
|---|---|
| **Behaviour and form**: always write the JSON shape, the sentence length a style needs, cite sources, refuse in the exact wording | Supply knowledge reliably: facts learned in fine-tuning are not retrievable on demand, cannot be cited and go stale |
| **Consistency**: the same request handled the same way every time | Replace retrieval: an uploaded document is not in the weights, and must not be put there (privacy, deletion, no citation) |
| **Instruction following** without long prompts (instructions can be "distilled" into the weights) | Fix what the pipeline decides afterwards (the verifier, the relevance gate) |

So in Explainify: **RAG stays responsible for document knowledge**. Fine-tuning is tested only on
*learned behaviour*: structured output, style, quiz form, grounded answering *from given
passages*, abstention, ambiguity. The training documents are fictional and exist only to teach the
form of a grounded answer; no uploaded document or personal data is used.

## 2. Why this model

| Candidate | Fits 16 GB for training? | Same chat format as production? | Servable by Explainify's Ollama client? | Verdict |
|---|---|---|---|---|
| llama3.1 8B, full fine-tuning | No: weights + gradients + Adam ≈ 8B × 14 bytes ≈ 112 GB | yes | yes | impossible |
| llama3.1 8B, QLoRA (4-bit base) | ~8–10 GB peak, but not alongside the 5 GB production model that the comparison and teacher need; measured: even a 1B run ran out of Metal memory while Ollama held the 8B model | yes | needs a 16 GB fp16 fuse and re-quantisation | rejected for this machine |
| **Llama-3.2-1B-Instruct**, LoRA (bf16 base) | yes (measured below) | **yes**: same tokenizer, special tokens and template family | **yes**: `ollama create` imports it | **chosen** |
| Qwen2.5-0.5/1.5B-Instruct | yes | no (different template) | likely, but less certain on this Ollama version | not chosen |

Llama-3.2-1B-Instruct (1.24 B parameters; 16 layers, hidden size 2048, tied embeddings) is the
smallest model of the production family. Its 2.48 GB download (`mlx-community/Llama-3.2-1B-Instruct-bf16`,
Llama 3.2 Community License, not gated) was announced with its size before it was made.

**Free software vs free compute.** Everything here is free *software* (MLX, MLX-LM, Ollama:
MIT/Apache-2.0; the model under the Llama 3.2 Community License) running on compute the user
already owns (the M4). No paid API, subscription, cloud GPU or hosted training service is used.
The earlier TenderLens adapter (PEFT LoRA r16/α32 on Qwen3.5-4B, 1 epoch, 21 steps) was trained on
a hosted service; it was inspected only for reference (hyperparameters) and none of its data,
which is Indian-tender eligibility text, is suitable for or used in Explainify.

## 3. SFT, LoRA and QLoRA

### Supervised fine-tuning (SFT)

Each training **example** is a conversation: the *input* is exactly what Explainify sends
(system prompt + user prompt), the *label* is the reply we want (a JSON object). Training shows
the model the whole conversation and asks it to predict every next token; the **loss** is the
average cross-entropy (−log probability of the correct next token), but **only on the assistant
reply** (`mask_prompt: true`). The prompt is context; we are not teaching the model to write
system prompts.

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>      ← no loss
<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>                           ← no loss
<|start_header_id|>assistant<|end_header_id|>\n\n{"title": "...", ...}<|eot_id|>      ← loss on these tokens
```

The **chat template** matters: the downloaded tokenizer's template adds "Cutting Knowledge Date …
Today Date: …" to every system message, but Ollama's llama3 template (what Explainify serves
with) does not. Training on one rendering and serving another is a silent train/serve skew, so the
training copy uses a template that renders exactly what Ollama renders (`scripts/prepare_model.py`
asserts it).

**Splits**: *train* (gradient updates), *validation* (validation loss during training and the only
choice made from data: which checkpoint to keep) and *test* (only at the end, never for any
choice). Split by topic and by document, so no test topic or document appears in training in any
form.

### LoRA (Low-Rank Adaptation)

Full fine-tuning updates every weight matrix W (d × k). LoRA freezes W and learns a low-rank
correction instead:

```
              frozen                 trainable
   y = W·x  +  (alpha / r) · B·(A·x)        A: r × k, B: d × r, r ≪ d, k
                                            B starts at 0, so training starts from the base model
```

* **rank r**: the size of the bottleneck (here 16). Higher = more capacity, more parameters.
* **alpha**: scales the update; MLX-LM's `scale` is alpha / r (here 2.0, i.e. alpha 32).
* **dropout**: applied to the LoRA input during training (here 0.05), a regulariser.
* **Where**: all seven projections of every block (q, k, v, o, gate, up, down), all 16 layers.

Trainable parameters per layer at r = 16: q 16·(2048+2048) + k 16·(2048+512) + v 16·(2048+512) +
o 16·(2048+2048) + gate/up/down 3 · 16·(2048+8192) = 704,512; × 16 layers = **11.27 M, 0.91 % of
1.24 B** (the trainer's own count is in the results).

Memory, why LoRA fits and full fine-tuning does not (1.24 B parameters):

| | Full fine-tuning (Adam) | LoRA r16 |
|---|---|---|
| frozen weights (bf16) | — | 2.47 GB |
| trainable weights | 2.47 GB | 0.02 GB |
| gradients | 2.47 GB | 0.02 GB |
| Adam moments (fp32) | 9.9 GB | 0.09 GB |
| total before activations | **≈ 14.8 GB** | **≈ 2.6 GB** |

Limitations: a low-rank update can only move the model a limited distance (fine for behaviour, not
for new knowledge); the adapter is tied to its exact base weights; and LoRA still needs the
activations of a full forward/backward pass (which dominate peak memory here).

### QLoRA

QLoRA (Dettmers et al., 2023) keeps the frozen base in **4-bit NF4** ("NormalFloat", levels placed
for normally distributed weights), **double-quantises** the quantisation constants, and trains
LoRA adapters in 16-bit on top. It cuts the frozen-weight memory by about 4x.

**On this machine:** bitsandbytes (the NF4 / double-quantisation implementation) needs CUDA and
does not run on Apple silicon. MLX offers the same *idea* with a different format: the frozen base
is quantised with MLX affine 4-bit quantisation (group size 64, one scale and bias per group; 4.5
bits per weight measured) and LoRA adapters train on top. This is called "QLoRA-style" here, never
NF4. **It was not run in this stage**: only the LoRA experiment was approved. `configs/qlora.yaml`
is kept, with the same schedule, for a later comparison; on a 1 B model it is not *needed*.

## 4. Dataset

The data audit, with every count, review and exclusion, is
[phase5-stage6-dataset-audit.md](phase5-stage6-dataset-audit.md). This section records what was
trained on.

### 4.1 Where the examples come from

**Context distillation.** Each student input is exactly the prompt Explainify sends in production.
The teacher (llama3.1 8B, the production model, digest `46e0c10c039e`) saw that prompt plus extra
guidance lines. Its replies were kept only if they passed every deterministic check, and RAG
replies also had to pass the fact, citation and verifier checks. Up to 3 seeds were tried per
example (6000–6002).

**Fictional documents** were used for RAG. No uploaded document or personal data was used.

### 4.2 Decisions approved on 2026-12-27, and how they were applied

| Decision | Applied as |
|---|---|
| Exclusions | `datasets/exclusions.json`: 95 entries, each with id, split, task, reason and basis. The raw teacher records, and every rejection reason, are unchanged in `datasets/raw/`. |
| Review the 82 Bollywood and gossip explanations | All 82 read (`experiments/audit/narrative-review.json`). **43 failed**: 28 factual errors, 13 misleading, 2 Hinglish. Bollywood failed 26 of 38; gossip failed 17 of 44. |
| `datamark_leak` only for RAG | RAG answers: any `^` is still rejected. Explanations: see the deviation note below. Regression tests cover maths notation (`c^2`, `g/cm^3`, `2^x`). The three dropped maths examples were regenerated with the same seeds into `datasets/raw/explain-train-regenerated.jsonl`. Review kept 2 and excluded `ex-train-039-bollywood`, because it invents a rivalry between Pythagoras and Euclid. |
| One model, RAG sampling weight 3, unique records | `datasets/sft/sampling.json`; `scripts/train.py` lists each RAG index 3 times in a view of the dataset. The records on disk stay unique. |
| Validation every 100 steps | `steps_per_eval: 100`, `save_every: 100` |
| Task identifiers | every SFT line is `{"id", "task", "review", "messages"}` |

**Deviations from the approved lists, all made by applying an approved criterion:**

1. **Narrower explanation check.** The `another_example` explanation prompts also contain datamarked
   text: production quotes the previous example to the model in datamarked form. The audit report
   was wrong to say explanation prompts never datamark. So explanations keep a narrow check: three
   or more tokens joined by `^`, which is what datamarked text looks like. Maths notation cannot
   match it. On the current data the outcome is the same as removing the check: none of the 10
   earlier rejections was a real leak.
2. **Three more explanations excluded:** ex-train-003-eli5, -035-technical and -cmp1-simple. The
   27-item sample had judged them misleading, and the approved review criterion excludes misleading
   items, so it was applied to every reviewed item.
3. **17 more train quizzes excluded,** because each was written from an explanation that failed
   review. This is the rule already approved for quiz-train-094: errors in a source explanation
   become answer keys.

### 4.3 Final assembled dataset

| Split | Task | Before exclusion | Excluded | Final | Review status of the final examples |
|---|---|---:|---:|---:|---|
| train | explain | 196 (193 + 3 regenerated) | 50 | **146** | 49 reviewed and kept (41 in the narrative review including the 2 regenerated, 8 from the sample); **97 unreviewed** |
| train | rag | 89 | 5 | **84** | 63 non-refusal answers, all reviewed; 21 are the fixed production refusal |
| train | quiz | 95 | 33 | **62** | 7 reviewed (sample), 2 partly reviewed; **53 unreviewed** |
| **train** | **all** | **380** | **88** | **292** | |
| validation | explain | 38 | 1 | 37 | unreviewed |
| validation | rag | 16 | 0 | 16 | all reviewed |
| validation | quiz | 17 | 6 | 11 | all reviewed |
| **validation** | **all** | **71** | **7** | **64** | |

Train explanations by style: simple 39, technical 35, ELI5 33, gossip 27, Bollywood 12. By request
kind: plain 86, another_example 20, profile 20, again 9, compare 4, simpler 4, deeper 3. Ambiguous
topics: 6.

RAG by expected behaviour: answer 46, refuse 21, answer_or_clarify 9, refuse_or_correct 8.

Quizzes by requested count: default 27, 3: 6, 4: 8, 5: 4, 6: 10, 7: 7.

**Bollywood is now under-represented** (12 of 146) because most of its examples failed review. A
fine-tuned model has fewer Bollywood examples to learn the style from than any other style.

**Tokens per weighted epoch** (Llama 3.2 tokenizer, Ollama-equivalent template):

| Task | Draws | Tokens processed | Trained (assistant) tokens | Share of trained tokens |
|---|---:|---:|---:|---:|
| explain | 146 | 116,225 | 53,903 | 59.7% |
| quiz | 62 | 55,594 | 25,870 | 28.6% |
| rag (× 3) | 252 | 293,001 | 10,572 | 11.7% |
| **all** | **460** | **464,820** | **90,345** | |

Validation: 64 examples, 57,095 tokens, 18,974 of them trained tokens. Longest example: 1,241
tokens (limit 2,048). No example was dropped for length or as a duplicate.

### 4.4 Separation

- The train and validation ids are disjoint, which the trainer asserts.
- Test inputs are the 24 test topics × 5 styles, the 24 test quiz sources and the locked
  `finetune_test` split (sha256 `be1e2da0…ade57`). None of them reaches the trainer. There is no
  `sft/test.jsonl`.
- The leakage gate passes, with 0 exact matches with any Stage 6 test data
  (`leakage-pairs.json` `693d3d3c…`).
- The retired Phase 5 locked test set is not used anywhere in Stage 6.

### 4.5 Limitations of self-reviewed teacher data

- **The reviewer is not independent.** Every review was done by the assistant, which also wrote
  the topics, documents, cases, validators and pipeline, and judged from general knowledge without
  sources. "Reviewed" here means read once by that reviewer. It does not mean verified.
- **Most targets are unreviewed.** 97 of 146 explanations and 53 of 62 quizzes were never read.
  The review rates are a guide to what they likely contain: about half of narrative-style
  explanations failed, about a quarter of the sampled others had a factual error, and about 9% of
  quiz keys were wrong. Some unreviewed targets almost certainly contain errors.
- **The filters check form and consistency, not truth.** The quiz rationale filter checks agreement
  with the source explanation, and so rewarded copied errors.
- **Selection bias.** The teacher's failures are missing from the data: hard ELI5 topics, ambiguous
  topics it could not handle, and now most Bollywood examples. The student is trained on the
  cases the teacher found easy.
- **What this means for the claims.** The data can teach the **form** of Explainify's outputs. Any
  improvement in **correctness** would need judged evaluation, and is not claimed from this data.


## 5. Training configuration (recorded before the run)

| Setting | Value |
|---|---|
| Base model | Llama-3.2-1B-Instruct, bf16, `mlx-community/Llama-3.2-1B-Instruct-bf16` (weights sha256 `f5dc593b…d6da`), with the Ollama-equivalent chat template |
| Method | LoRA, rank 16, scale 2.0 (alpha 32), dropout 0.05; q, k, v, o, gate, up and down projections in all 16 layers; **11,272,192 trainable parameters (0.912%)**, as counted by the trainer |
| Loss | cross-entropy on assistant tokens only (`mask_prompt`) |
| Batch | micro-batch 1 × gradient accumulation 8 (effective batch 8) |
| Schedule | 1,376 micro-batches = 172 optimizer steps ≈ 3 weighted epochs (3 × 460 = 1,380, rounded down to a multiple of 8); AdamW (weight decay 0); learning rate 2e-4, linear warm-up over 8 steps from 1e-6, then cosine decay to 2e-5 over 164 steps |
| Sampling | explain × 1, quiz × 1, rag × 3 (train only); validation unweighted |
| Validation | the whole validation set at micro-batch 1, every 100, and at the end; a checkpoint at each |
| Checkpoint selection | lowest validation loss, computed only on validation data. A report at micro-batch *n* describes the checkpoint saved at *n* only when no optimizer update happens at *n*. The final weights are validated separately. |
| Seed | 6 (numpy, MLX) |
| Software | MLX 0.33.0, mlx-lm 0.32.2, Python 3.12.16 (`requirements-training.txt`, isolated venv) |

**Resources.** These were measured in a 16-micro-batch plumbing run, which was then deleted (it is
not a result):

| Resource | Value |
|---|---|
| Peak memory | 7.9 GB |
| Time per micro-batch | ≈ 2.8 s |
| Time per validation pass | ≈ 60–75 s |
| Adapter checkpoint | 45 MB |

Estimated for the full run:
- About 64 min of training and about 15 validation passes (≈ 17 min); about 1.4 h in all.
- About 15 checkpoints, ≈ 0.7 GB of disk. They are git-ignored.
- Ollama must have no model loaded during training. This is checked before the run, because the
  earlier pilot ran out of memory with models loaded.

**Reproducibility manifest** (`training/datasets/manifest.json`, sha256 `c511ebc5…2da`):

| File | sha256 |
|---|---|
| `datasets/sft/train.jsonl` (292) | `9efee6d0da1d1fc889e7abcd1fdd02f1d758624f6b3113b90c6d835ebcb86cd5` |
| `datasets/sft/valid.jsonl` (64) | `817b5c979785fb13afdfa03396ce751f8855e55edbc93e08fbbcb15882ebf985` |
| `datasets/sft/sampling.json` | `5ca73d0a329808425abb894398e70e76875eb100e937f2ecf475a39036e032e0` |
| `datasets/exclusions.json` (95 entries) | `b850d4ca65df953e0d54b70d3fa28c38210e7bd173fdd333be0f8f6d360a706f` |
| `datasets/raw/explain-train-regenerated.jsonl` | `739412579b250a4696f411a4af2ea0df79f910c791fb6c7ca0843851f2baef09` |
| `configs/lora.yaml` | `df56729093441ed74c7297c6cb4dcedfd8916888622c0d520a295876f1a733ad` |
| `validators.py` | `e5bf4671464f834989ffa1899fd1ebf1d784ce17ddef7ae9dd2f78e757c43b05` |

The manifest also records the raw files, the reviews, the leakage audit, the embedding model and
threshold, and the test locks.

## 6. Training run (measured)

Run on 2026-12-27 with the configuration above. Source: `training/experiments/lora-r16-bf16/metrics.json` and `train.log`.

| Measure | Value |
|---|---|
| Wall time | 5,667 s (1.57 h); the estimate was 1.4 h. Validation passes took 58–94 s each, longer than in the plumbing run. |
| Peak memory | 8.22 GB |
| Training throughput | ≈ 54 tokens/s (MLX, M-series GPU) |
| Adapter | 45 MB per checkpoint, 14 checkpoints plus the final weights (645 MB, git-ignored) |

**Validation loss.** Mean cross-entropy per assistant token over the whole validation set, unweighted:

| Weights after micro-batch | 0 (base) | 99 | 199 | 299 | 399 | **499** | 599 | 699 | 799 | 899 | 999 | 1099 | 1199 | 1299 | 1376 (final) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Validation loss | 1.129 | 0.920 | 0.926 | 0.938 | 0.912 | **0.893** | 0.909 | 0.906 | 0.901 | 0.909 | 0.952 | 1.005 | 0.977 | 0.994 | 0.996 |

Training loss (every 20 micro-batches, noisy at batch 1) fell from 1.28 to about 0.1 by the end.
Validation loss bottomed out in the middle of the run and then rose by 0.10 while training loss kept
falling. **That is overfitting.** With 292 unique examples, the third weighted epoch only memorised.

**Selected checkpoint:** the weights after micro-batch 500 (validation loss 0.893). This is the lowest
of all the reports. Even hundreds (200, 400, …) could not be candidates: an optimizer update happens
at those micro-batches, so the saved weights are not the ones validated (§5). None of them reported
a lower loss than 499 anyway. The selection used only validation data.

**Validation loss per task**, before training and at the selected checkpoint:

| Task | Validation examples | Base | Selected | Change |
|---|---|---|---|---|
| explain | 37 | 1.254 | 1.045 | −0.21 |
| quiz | 11 | 0.656 | 0.491 | −0.16 |
| rag | 16 | 1.379 | 0.082 | −1.30 |

How to read these numbers:
- Loss measures how closely the model imitates **the teacher's** wording. It does not measure
  correctness or usefulness.
- The RAG figure is especially flattering:
  - The RAG targets are short (113–187 characters) JSON objects, mostly extracted from the context.
  - 4 of the 16 validation targets are the fixed production refusal string. The model saw that string
    63 times per epoch (21 examples × 3).
- The generation and RAG evaluations below are what decide whether anything improved.

## 7. Evaluation results (measured)

All runs took place on 2026-12-27, one at a time, with nothing else using Ollama.

**What was compared**

| | Model | Ollama id | Size on disk | Loaded (`ollama ps`) |
|---|---|---|---|---|
| A / B | `explainify-base-1b`: Llama-3.2-1B-Instruct, Q8_0, production prompts | `85716333ae5d` | 1.3 GB | 1.5 GB |
| A+ | the same model plus the teacher's guidance in the prompt (prompting only, no training) | `85716333ae5d` | | |
| C / D | `explainify-ft-1b`: the same base + the selected LoRA adapter, fused, Q8_0 | `20692513ed27` | 1.3 GB | 1.5 GB |
| REF | `llama3.1` 8B Q4_K_M, the production model and the teacher | `46e0c10c039e` | 4.9 GB | 5.0 GB |

**Test inputs**
- None of the test inputs were used in training or for checkpoint selection.
- The retired locked test set was not used.
- Generation: 120 explanation inputs (24 topics × 5 styles) and 24 quiz inputs from
  `training/datasets`, run with seeds 1000 and 1001. REF used seed 1000 only, because 8B
  generation is about 4× slower. There were also 40 general-knowledge probes.
- RAG: the locked `finetune_test` split (sha256 `be1e2da0…`): 3 new documents, 48 cases, 6
  follow-ups, seed 1000. It ran through the real production pipeline, `phase5`, with the
  calibrated verifier unchanged at 0.88/0.97, and through `phase5_no_verifier`.

**Metric kinds**
- **[D]** marks deterministic metrics: rules and parsers.
- **[M]** marks model-judged metrics: the NLI auditor.
- **[R]** marks a blinded review by the assistant that built this pipeline. It is not independent
  human review.

Raw outputs are in `training/experiments/evaluation/`:
- `generation-raw.jsonl` and `generation-summary.json`
- `rag-<model>.json`
- `key-review/`

### 7.1 Explanations: all 5 styles, 120 inputs × 2 seeds

| Metric | A base | A+ base + guidance | **C fine-tuned** | REF llama3.1 (1 seed) |
|---|---|---|---|---|
| [D] JSON schema valid, grammar-constrained | 97.9% | 99.6% | 99.6% | 100% |
| [D] **All production prompt rules met** | 35.8% (86/240) | 38.8% (93/240) | **76.2% (183/240)** | 70.8% (85/120) |
| [D] ELI5 sentence-length rule met | 10.4% | 12.5% | 56.2% | 12.5% |
| [D] Style order by reading grade (ELI5 < simple < technical) | 78.7% | 79.2% | **100%** | 100% |
| [D] FK grade: ELI5 / simple / technical | 7.6 / 11.0 / 14.4 | 8.2 / 10.3 / 13.8 | 4.5 / 9.6 / 13.9 | 5.3 / 9.9 / 15.1 |
| [D] Ambiguous topic acknowledged (60 outputs) | 10% | 20% | 8.3% | 20% |
| [D] Valid JSON **without** grammar constraint (free decoding) | 0.4% | n/a | 79.6% | n/a |
| [D] Latency, mean (p95) | 8.7 s (13.7) | 8.6 s (13.9) | 7.3 s (11.6) | 32.8 s (42.5) |

Paired over the same 240 (input, seed) pairs, C met all the rules where A did not 109 times, and the
reverse happened 12 times (exact McNemar p ≈ 1e-20). Against A+ the counts were 101 and 11
(p ≈ 2e-19).

The structural gain is real, and it is larger than what adding the teacher's guidance to the prompt
gives. The fine-tuned model came out ahead of its own teacher on rule compliance, mainly because the
training data kept only rule-passing drafts (rejection sampling).

Limits of these results:
- **Ambiguity handling did not improve**: 8.3%, against 10% for A. There were only 6 ambiguous
  training examples.
- **Factual accuracy of explanations was not measured.** These metrics check form and style only.
  The dataset audit found that teacher narratives often contain factual errors (§4.5), so a
  better-formatted explanation is not shown to be a more correct one.

### 7.2 Quizzes: 24 inputs × 2 seeds

| Metric | A | A+ | **C** | REF (1 seed) |
|---|---|---|---|---|
| [D] Schema valid, constrained | 87.5% | 62.5% | 97.9% | 100% |
| [D] All quiz rules met | 62.5% | 52.1% | 64.6% | 79.2% |
| [D] Failures | schema 6, "all/none of the above" 5, duplicates 5, count 5 | schema 18 | **question count 16**, duplicate 1 | "all/none of the above" 5 |
| [D] Correct-option position before shuffle (0/1/2/3) | 64/53/52/39 | 49/34/33/30 | 29/151/69/**0** | 14/52/48/5 |
| [M] Rationale "supported" by the explanation (NLI) | 48.6% | 65.1% | 99.2% | 77.3% |
| [R] **Answer key correct**, blinded sample (6 quizzes × 1 seed) | **4/31 (13%)** | not reviewed | **4/34 (12%)** | **28/31 (90%)** |

Do not take the 99.2% [M] score as a quality result:
- C's rationales usually copy a sentence of the explanation verbatim. In 82 of 128 questions the
  rationale's first 60 characters appear in the source, against 19 for A and 4 for REF.
- The NLI auditor rates a copied sentence as entailed, whether or not it justifies the keyed answer.
  This is a metric artefact.

The blinded key review is what settles it:
- Outputs were shuffled and coded, judged against the source text, and only then unblinded. The
  judgments were written to `key-review/judgments.json` before the key was read.
- One output (Q15, C) was not blind, because part of it had been printed earlier.
- **Both 1B models key the wrong answer most of the time**, below the 25% that random choice would
  give. For example:
  - an electric car "uses Gasoline"
  - its battery "stores Water"
  - lenses belong to "Reflectors"
- The fine-tuned model learned the teacher's position habit (training targets: 53/146/98/17 by
  position). It never put the correct answer last.
- Production shuffles the options, so learners would not see the bias. They would still see the
  wrong keys.
- A finding that predates this work: two base-model (A) outputs had every option set to `"..."`,
  and they passed the schema and the quiz validator.

**Quizzes from either 1B model are not usable. Fine-tuning made their format valid, not their answers
correct.** The sample is small (≈ 32 questions per model, one reviewer), but the gap to REF is far
beyond what sampling could explain.

### 7.3 Document Q&A (RAG), `finetune_test` split, 32 answerable and 9 unanswerable cases

| Metric | B base 1B | **D fine-tuned 1B** | REF llama3.1 |
|---|---|---|---|
| **Production pipeline (`phase5`, verifier on)** | | | |
| [D] Correct (expected facts present) | 12/32 (38%) | 16/32 (50%) | 24/32 (75%) |
| [D] False refusals of answerable questions | 14/32 | 11/32 | 6/32 |
| [D] Appropriate abstention on unanswerable | 7/9 | 8/9 | 9/9 |
| [D] False premise corrected | 2/3 | 2/3 | 3/3 |
| [M] First drafts: claims contradicted (before the verifier) | 11/41 | 3/35 | 1/35 |
| [M] Final answers: independent auditor supported | 28/30 | 28/28 | 29/31 |
| [D] Latency p50 / p95 | 2.2 s / 3.9 s | 1.4 s / 3.3 s | 7.7 s / 17.0 s |
| **Without the verifier (`phase5_no_verifier`)** | | | |
| [D] Correct | 16/32 (50%) | 23/32 (72%) | 27/32 (84%) |
| [M] Answers with an unsupported or contradicted claim | 21/40 (53%) | 8/38 (21%) | 8/34 (24%) |
| [M] Independent claims contradicted | 17/47 | 8/44 | 6/35 |

Paired exact McNemar tests on correctness, over the same 32 questions:

| Configuration | Comparison | Only the first model wrong | Only the second model wrong | p |
|---|---|---|---|---|
| `phase5` | B vs D | 8 | 4 | 0.39 |
| `phase5` | D vs REF | 8 | 0 | 0.008 |
| `phase5_no_verifier` | B vs D | 9 | 2 | 0.065 |
| `phase5_no_verifier` | D vs REF | 4 | 0 | 0.13 |

Fine-tuning made the 1B model's **raw drafts** much more faithful. Without the verifier,
unsupported or contradicted answers fell from 53% to 21%, which is roughly llama3.1's 24%. Answers
were also about 5× faster than llama3.1.

**In the production pipeline:**
- The improvement over the base 1B is not statistically significant on 32 questions.
- The fine-tuned 1B is significantly worse than llama3.1: 50% correct against 75%. It refuses 11 of
  the 32 answerable questions, mostly through `failed_verification`. When the retry was triggered,
  it never recovered: 0 of 9.

### 7.4 General knowledge (40 plain questions, catastrophic-forgetting check)

| [D] | A | C | REF |
|---|---|---|---|
| Correct | 34/40 | 35/40 | 40/40 |
| JSON in a plain answer | 0 | 0 (one answer was `30}`, a stray brace) | 0 |

There was no measurable forgetting. The two 1B models fail different questions. C's misses include
"the Sun is not a star" and "17 + 26 = 30}".

### 7.5 Training and inference cost

| | Value |
|---|---|
| Training | 1.57 h on the laptop, peak 8.2 GB, £0 |
| Fine-tuned model in Ollama | 1.3 GB on disk, 1.5 GB loaded (llama3.1: 4.9 / 5.0 GB) |
| Speed | explanations 7.3 s against llama3.1's 32.8 s; RAG p50 1.4 s against 7.7 s |

## 8. Conclusions

**Does fine-tuning measurably improve Explainify?** It does not improve on the production model. It
does improve the 1B model, but only in some respects.

1. **Format and style: a real, significant improvement.**
   - The fine-tuned 1B model follows the explanation rules 76% of the time, against 36% for the base
     model (p ≈ 1e-20).
   - Its styles separate cleanly by reading grade.
   - It produces valid JSON even without the grammar constraint.
   - Prompting alone (A+) did not achieve this.
2. **Content correctness: not improved where it matters most.**
   - Quiz answer keys stayed wrong about 88% of the time.
   - Explanation accuracy was not measured.
   - The RAG gain in the production pipeline is not significant.
   - Lower validation loss and near-perfect NLI rationale scores turned out to measure imitation and
     copying.
3. **Grounding: partly improved.** Raw drafts contradict the documents much less often (53% to 21%
   without the verifier), close to llama3.1. The verifier still rejects a third of the answerable
   questions.
4. **Against the production model, the fine-tuned 1B is worse on every correctness measure.** It is
   faster and about 3× smaller in memory.

**Decision.**
- `llama3.1` stays the default. Nothing in the app changed.
- `explainify-ft-1b` is available only by opting in with `EXPLAINIFY_MODEL=explainify-ft-1b`, and
  is **not recommended for quizzes**.
- The experiment is recorded as a partial negative result: formatting can be distilled into a small
  model, but knowledge cannot.

## 9. Limitations of this experiment

- **One run, one seed, one configuration.** There was no hyperparameter search, and QLoRA was not
  run. Run-to-run variance is unknown.
- **Small test sets.** RAG has 32 answerable questions; quiz keys have ≈ 32 reviewed questions per
  model. Only large differences are detectable.
- **The teacher is the ceiling and the source of errors.** The data is llama3.1's own output, filtered
  by rules and a self-review that was not independent (§4.5). 97 training explanations and 53
  quizzes were never reviewed.
- **The assistant that built the pipeline also did the reviews**, blinded but not independent. No
  human has checked these judgments.
- **Model-judged metrics are fragile**, as shown by the 99% rationale score from copied text.
- **Overfitting:** validation loss rose after about 1.2 epochs. The earliest checkpoint was chosen,
  but more data, not more epochs, is the likely remedy.
- **Not measured:** explanation factual accuracy, human preference, multi-turn behaviour beyond the
  6 RAG follow-ups, and other hardware.

## 10. What would be worth trying next (not done; for approval)

- Fix the two validator gaps found here:
  - options that are only placeholders (`"..."`)
  - rationales copied verbatim
- Use an answer-key check that does not depend on NLI.
- Train on quizzes only from reviewed, key-checked data, or keep quiz generation on llama3.1.
- Repeat with 2–3 seeds, to see whether the RAG difference is real.
