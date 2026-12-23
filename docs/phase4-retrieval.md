# Phase 4: Advanced retrieval — BM25, hybrid search, RRF and reranking

Phase 3 found passages with one method: dense vector search. Phase 4 adds keyword search (BM25),
combines the two (hybrid search with Reciprocal Rank Fusion), and re-orders the best candidates with
a cross-encoder. Every number in this guide was measured on this machine (Apple M4, CPU only) with
the commands shown; nothing is estimated.

```
question ─┬─► BM25 top-20 ──────┐
          │   (exact words)     ├─► RRF fusion ─► top-20 ─► cross-encoder ─► top-4 ─► context ─► LLM
          └─► dense top-20 ─────┘   (by rank)              (reads question     selection
              (meaning, pgvector)                           + passage together)
```

| Mode | What runs | When to use it |
|---|---|---|
| `dense` | embed question → pgvector cosine search (Phase 3) | paraphrased questions |
| `bm25` | tokenise → BM25 over the document's chunks | exact codes, names, numbers |
| `hybrid` | both, fused with RRF | a robust cheap default |
| `hybrid_with_reranking` | hybrid top-20 → cross-encoder → top-4 | **the default**: best measured quality |

Code: `backend/app/services/retrieval/`. Each step is its own module: `tokenizer.py`,
`bm25_retriever.py`, `dense_retriever.py`, `rrf.py`, `hybrid_retriever.py`, `reranker.py`,
`retrieval_service.py` (picks the mode, decides relevance) and `context.py` (what goes into the
prompt). The RAG service calls `RetrievalService`; the prompt and grounding rules from Phase 3 are
reused.

---

## 1. BM25: keyword search done properly

**Information retrieval** is finding the items in a collection that are relevant to a need expressed
as a query. **Lexical search** does it by matching the query's *words* against the items' words.
The simplest version, counting shared words, was the Phase 3 baseline. It has three problems that
BM25 fixes:

1. **Every word counts the same.** "error" appears in every error-code section; "271" in one. A
   match on "271" should count far more.
2. **Repetition wins without limit.** A chunk saying "router" 30 times beats one that says it twice.
3. **Long chunks win by accident.** They contain more words, so they match more.

### The formula

For a query with terms q₁…qₙ and a chunk D:

```
score(D) = Σ IDF(qᵢ) · tf(qᵢ,D) · (k1 + 1) / ( tf(qᵢ,D) + k1 · (1 − b + b · |D| / avgdl) )
```

* **TF (term frequency)**, `tf(q, D)`: how often q occurs in D.
* **IDF (inverse document frequency)**: `log(1 + (N − n + 0.5) / (n + 0.5))`, where N is the number
  of chunks and n the number containing q. It is high for rare terms and close to 0 for common ones.
* **k1 (saturation, 1.2)**: the TF part can never exceed k1 + 1, so repetition has diminishing
  returns.
* **b (length normalisation, 0.75)**: |D| / avgdl compares the chunk's length with the average. b = 0
  ignores length; b = 1 fully normalises it.

### Measured (`python -m experiments.03_bm25_basics`)

TF saturation (chunk of average length; contribution before IDF):

| k1 | tf=1 | tf=2 | tf=3 | tf=5 | tf=10 | tf=50 | ceiling |
|---|---|---|---|---|---|---|---|
| 0.5 | 1.00 | 1.20 | 1.29 | 1.36 | 1.43 | 1.49 | 1.5 |
| 1.2 | 1.00 | 1.38 | 1.57 | 1.77 | 1.96 | 2.15 | 2.2 |
| 3.0 | 1.00 | 1.60 | 2.00 | 2.50 | 3.08 | 3.77 | 4.0 |

Length normalisation (one occurrence; average chunk = 10 words):

| b | 5-word chunk | 10 words | 40 words |
|---|---|---|---|
| 0 | 1.000 | 1.000 | 1.000 |
| 0.75 | 1.257 | 1.000 | 0.449 |
| 1.0 | 1.375 | 1.000 | 0.379 |

The experiment also computes complete BM25 scores by hand and asserts they equal the library's to
1e-9. Examples on a 5-sentence corpus:

| Query | Best match | Why |
|---|---|---|
| "error E271" and "What does E-271 mean?" | the E-271 sentence (2.887), not E-217 (1.611) | "271" is in one sentence: high IDF |
| "car engine" | "The car engine … the car stopped" (2.865) | "car" twice; the automobile sentence only shares "engine" (0.806) |
| "vehicle motor problems" | **nothing: every score is 0** | no shared words; BM25 can't know vehicle ≈ car ≈ automobile |

### An IDF detail that matters for us

The classic IDF, `log((N − n + 0.5)/(n + 0.5))`, is **negative** when a term is in more than half
the chunks: with N = 5, a term in 3 chunks gets −0.336, so matching it *lowers* the score.
`rank_bm25`'s `BM25Okapi` patches negatives with an arbitrary floor. Explainify indexes one document
at a time (a dozen to a few hundred chunks), so common terms hit this often. `LuceneBM25` overrides
the IDF with Lucene/Elasticsearch's `log(1 + …)`, which is always positive (+0.539 for the same
term).

### Tokenisation: the same function for chunks and questions

`tokenizer.py`: NFKC-normalise and lowercase → split into runs of letters and runs of digits → drop
stopwords → Snowball stemming. So "E-271", "E271" and "e 271" all become `e 271`; "vaccines" and
"vaccination" both become `vaccin`; "café" stays one word. If indexing and querying tokenised
differently, nothing would match: the lexical version of "use the same embedding model for chunks
and questions".

### Where the index lives

In memory, one index per document, built on first use from the chunks already in PostgreSQL and kept
in an LRU cache (32 documents). Nothing in ingestion or the schema changed. Documents never change
after processing, so an index can't go stale; deleting a document evicts it. PostgreSQL's built-in
`ts_rank` was not used because it **isn't BM25**: it has no IDF and no saturation.

### When BM25 fails

* Paraphrase and synonyms (measured: paraphrase MRR 0.76 vs dense 0.93, below).
* Questions made of common words only ("how does it work?" → stopwords → no terms).
* Its scores aren't comparable between questions: they grow with the number of matching terms. That
  makes a fixed BM25 relevance threshold crude (section 6).

---

## 2. Dense retrieval (reused from Phase 3)

`dense_retriever.py` wraps the existing `DocumentsRepository.search`, nothing new. The question is
embedded by the same MiniLM model as the chunks (384 numbers, length 1), and pgvector orders the
document's chunks by cosine distance (`embedding <=> query`). The wrapper converts the rows into the
shared `Candidate` format so the results can be fused and compared.

"Dense" because every dimension carries a little of the meaning, unlike a "sparse" BM25 vector with
one dimension per vocabulary word, almost all zero. Dense vectors capture meaning ("collapsed star"
≈ "black hole") but blur exact strings. In the evaluation, dense ranked the wrong section first for
"What does error E-271 mean?", "How do I fix E-217?", "What is error E-140?" and "What is
system.update_window?". The error sections are written from the same template, so their vectors are
nearly identical. Exact-term MRR: dense 0.74, BM25 0.96.

---

## 3. Hybrid search and Reciprocal Rank Fusion

**Hybrid search** runs both methods and merges the results. It helps because the two fail
*differently*: what one misses, the other often finds, and passages both find are usually the best.

### Why not add the scores?

BM25 scores are unbounded (2.1, 9.8, 14.2 …); cosine similarities sit between −1 and 1. Measured in
`experiments/04_rrf_and_reranking.py`: adding raw scores gives `A 14.61, B 9.80, C 2.72, D 0.39`.
BM25's large numbers decide everything, and dense's preference for C disappears.

### RRF: fuse by rank

```
RRF(d) = Σ over lists i of  1 / (k + rankᵢ(d))        k = 60
```

Worked example. BM25 ranks [E-271, E-217, DNS fallback]; dense ranks [DNS fallback, E-271, Wi-Fi]:

| Chunk | BM25 rank | Dense rank | RRF |
|---|---|---|---|
| E-271 | 1 | 2 | 1/61 + 1/62 = **0.03252** |
| DNS fallback | 3 | 1 | 1/63 + 1/61 = 0.03227 |
| E-217 | 2 | — | 1/62 = 0.01613 |
| Wi-Fi | — | 3 | 1/63 = 0.01587 |

* **A chunk in only one list** gets that one term. It still competes, but below chunks that both
  methods found.
* **Duplicates** (a chunk in both lists) are merged into one candidate that keeps both ranks and
  scores. A chunk repeated within one list counts once, at its best rank.
* **k** controls how much the top ranks dominate. Rank 1 vs rank 10: k = 0 → 10× apart; k = 10 →
  1.8×; k = 60 → 1.1×. Large k rewards agreement between lists more than either list's exact order.
* Ties are broken deterministically (best single rank, then first appearance).

`rrf.py` also has `normalised_score_fusion` (min-max scale each list to 0..1, then add) for
comparison; set `EXPLAINIFY_FUSION=normalised` to use it.

---

## 4. Cross-encoder reranking

| | Bi-encoder (MiniLM, dense search) | Cross-encoder (ms-marco-MiniLM-L-6-v2) |
|---|---|---|
| Input | question and passage **separately** | "[CLS] question [SEP] passage [SEP]" **together** |
| Output | two vectors, compared by cosine | one relevance score |
| Precompute | passage vectors once, at upload | nothing: every pair at question time |
| Cost per question | 1 embedding (2.9 ms) + vector search | 1 transformer pass per candidate (≈3.5 ms each) |
| Good at | recall over thousands of chunks | precise ordering of a short list |

In a cross-encoder, attention connects every question word to every passage word, and the model was
trained on MS MARCO (real search queries with human relevance labels) to score exactly "does this
passage answer this query". Measured (`experiments/04_rrf_and_reranking.py`):

| "What does error E-271 mean?" | cosine | cross-encoder |
|---|---|---|
| E-271 passage (correct) | 0.628 | 9.65 |
| E-512 passage | 0.573 | 3.58 |
| E-217 passage | 0.446 | 4.72 |
| bananas | −0.064 | −11.30 |
| **margin over the best look-alike** | 0.054 (8% of the range) | 4.93 (24% of the range) |

Negation: for "Which antibiotics work against viruses?", the bi-encoder preferred "Antibiotics …
do *not* work against viruses" (0.806 vs 0.663). The cross-encoder preferred the passage that answers
it, "Antivirals such as oseltamivir work against influenza viruses" (7.85 vs 6.33).

**Why it's expensive, and why reranking comes second:**

| Candidates | 1 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| Rerank time (ms) | 6.3 | 18.7 | 33.9 | 70.5 | 179 | 370 |

Linear in the number of candidates, and nothing can be cached. Scoring every chunk of a
2,000-chunk book would take about 7 seconds per question. So cheap retrieval narrows the document to
20 candidates, and the expensive model orders only those (`EXPLAINIFY_RERANK_CANDIDATES`).

**Failures are survivable.** If the model can't load (first run offline) or inference fails,
`RetrievalService` falls back to the hybrid order, logs a warning, and returns
`retrieval.fallback` explaining why; the answer still arrives. This is tested with a failing fake
model.

---

## 5. Context selection

`context.py` decides what reaches the prompt:
1. Only passages that passed the relevance check (section 6).
2. **No near-duplicates**: two passages whose term sets overlap ≥ 80% (Jaccard) are duplicates. PDFs
   repeat headers, footers and boilerplate; the higher-ranked copy is kept.
3. **A size budget** (4,000 characters ≈ 1,000 tokens) in rank order, so prompt + answer fit
   `llm_num_ctx`. The best passage is always kept.

Passages keep their page numbers, so citations work as before. The response's `retrieval` field
reports how many passages were retrieved, judged relevant, and dropped as duplicates or for the
budget.

---

## 6. Relevance thresholds: one per signal, never mixed

Before calling the LLM, each mode asks "is anything here relevant at all?", using a score with a
stable meaning *for that mode*:

| Mode | Relevant if | Threshold |
|---|---|---|
| dense | cosine ≥ | 0.25 (Phase 3) |
| bm25 | BM25 score ≥ | 3.0 |
| hybrid | cosine ≥ 0.25 **or** BM25 ≥ 3.0 | each on its own scale |
| hybrid + rerank | cross-encoder logit ≥ | −10 |

RRF scores are deliberately **not** used as a threshold. They encode position, not relevance: the
best chunk for an unrelated question still gets rank 1.

Measured on 43 answerable and 8 unanswerable questions (the "gate" section of the evaluation; does
any of the top 4 pass?):

| Mode | Answerable passed | Unanswerable rejected |
|---|---|---|
| bm25 | 0.72 | 5/8 |
| dense | 0.93 | 4/8 |
| hybrid | **1.00** | 4/8 |
| hybrid + rerank | **1.00** | **5/8** |

What the scores showed, and how −10 was chosen:
* Off-topic questions (World Cup, Australia, sourdough, heart transplant, internet price) all
  scored −10.6 to −11.1 with the cross-encoder; its floor for "unrelated".
* Correctly retrieved answers to *casually worded* questions scored as low as −9.0 ("Why does my
  weekly shopping cost more every year?", where the inflation passage still ranked first). **The
  cross-encoder is excellent at ordering but its absolute scores are poorly calibrated** for
  conversational questions, so −4 (my first guess) rejected 19% of answerable questions.
* −10 sits between the two groups. The margin is thin and was tuned on this small set; wrongly
  refusing an answerable question costs more than one extra LLM call, so it errs low.
* Three unanswerable questions *look* relevant to every signal: "What does error E-999 mean?"
  (+4.45), "Does the FR-200 support Wi-Fi 7 on the 6 GHz band?" (+1.73), "How do I reset my
  iPhone?" (−2.85). No retrieval threshold can reject them, so they reach the LLM, and the grounding
  rules must produce "not enough information" (section 9).
* BM25 alone is a poor gate (0.72): its scores grow with the number of matched terms and aren't
  comparable between questions.

---

## 7. Evaluation

### Dataset (`backend/evaluation/dataset.py`, `router_manual.py`)

* **Two documents**: the Phase 3 science guide (12 one-topic pages) and a fictional router manual
  (6 pages, several sections per page, error-code sections written from the same template,
  configuration keys like `lan.dhcp.pool_end`, model numbers).
* **43 labelled queries**: 22 paraphrase, 15 exact-term, 3 mixed (a code plus everyday words),
  3 multi-passage. Each records its document, **evidence phrases** and the expected behaviour,
  written before running anything.
* **Relevance is per passage**: a chunk is relevant if it contains an evidence phrase. This is more
  precise than Phase 3's per-page labels and survives chunk-size changes; the harness checks that
  every phrase exists in some chunk.
* **8 unanswerable questions**, including near misses that share words with the documents.

### Metrics (`backend/evaluation/metrics.py`)

| Metric | Formula | Practical meaning |
|---|---|---|
| Precision@K | relevant results in top K / K | how much of the prompt is useful |
| Recall@K | evidence items found in top K / all evidence items | did we find what's needed? Most important for RAG |
| MRR | mean of 1 / rank of first relevant result | how high is the first good passage? (1st = 1, 2nd = 0.5) |
| nDCG@K | DCG / ideal DCG, DCG = Σ relᵢ / log₂(i+1) | ranking quality: rank 1 counts 1, rank 2 0.63, rank 3 0.5…; 1.0 = perfect order |

With one relevant chunk per question, P@3 can be at most 0.33 and P@5 at most 0.2, so compare
precision between methods, not against 1.0. Latency is the median of repeated runs per query, after
a warm-up, through the real code path (PostgreSQL + models).

### Results (`python -m evaluation.retrieval_eval`; 800/120 chunking, 23 chunks)

| Method | P@1 | R@1 | R@3 | R@5 | MRR | nDCG@5 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| keyword overlap (Phase 3 baseline) | 0.79 | 0.76 | 0.86 | 0.92 | 0.84 | 0.84 | 0.1 | 0.1 |
| BM25 | 0.79 | 0.76 | 0.92 | 1.00 | 0.86 | 0.89 | 0.1 | 0.2 |
| dense | 0.79 | 0.76 | 0.95 | 1.00 | 0.88 | 0.90 | 4.1 | 5.0 |
| hybrid (normalised scores) | 0.81 | 0.78 | 1.00 | 1.00 | 0.90 | 0.93 | 4.1 | 4.4 |
| hybrid (RRF) | 0.84 | 0.80 | **1.00** | 1.00 | 0.92 | 0.94 | 4.0 | 4.2 |
| **hybrid + rerank** | **0.93** | **0.90** | **1.00** | 1.00 | **0.96** | **0.96** | 65–80 | 69–90 |

By question type (R@3 / MRR):

| Method | exact (15) | paraphrase (22) | mixed (3) | multi (3) |
|---|---|---|---|---|
| BM25 | 1.00 / 0.96 | 0.86 / 0.76 | 1.00 / 1.00 | 0.83 / 1.00 |
| dense | 0.87 / 0.74 | 1.00 / 0.93 | 1.00 / 1.00 | 1.00 / 1.00 |
| hybrid (RRF) | 1.00 / 0.87 | 1.00 / 0.93 | 1.00 / 1.00 | 1.00 / 1.00 |
| hybrid + rerank | 1.00 / **1.00** | 1.00 / 0.93 | 1.00 / 1.00 | 1.00 / 1.00 |

What this shows:
* **The two methods are complementary, as predicted.** BM25 wins on exact terms (MRR 0.96 vs 0.74),
  dense on paraphrase (0.93 vs 0.76).
* **Hybrid gets the union**: recall@3 1.00 on every question type; neither method alone does.
* **RRF's ordering can still be pulled down.** On exact terms its MRR (0.87) is below BM25's alone
  (0.96), because dense confidently ranks the look-alike section first. Fusion finds the passage;
  it doesn't always put it first.
* **Reranking fixes the order**: P@1 0.84 → 0.93, exact-term MRR 1.00. It costs about 60–75 ms more
  per question (two full runs measured 65 and 80 ms mean; quality numbers were identical). An answer takes 6–13 s to generate, so that is under 1% of the wait.

### Sweeps

| Variation | Finding |
|---|---|
| rerank candidates 5 / 10 / 20 | Same quality (P@1 0.93); 35 / 58 / 65 ms. These documents only have 11–12 chunks, so "20" really means about 12. Large documents need the wider pool. |
| RRF k = 1 / 10 / 60 | Almost no effect here (two short lists). k = 1 nudges paraphrase MRR up (0.95) and exact-term MRR down (0.83). |
| **400-character chunks** (47 chunks) | Harder for everything: dense P@1 0.70, BM25 0.77, **normalised fusion 0.84 beat RRF 0.74**, rerank 0.91, MRR 0.93. Reranked: 54 ms (20 candidates) or 32 ms (10). |

So **RRF isn't always the better fusion**. With smaller chunks, the confident BM25 hits on exact
codes kept their lead under score fusion but were averaged down by RRF. Reranking was the best
method in every configuration tried.

### Honest limits of this evaluation

Two short documents, 43 questions written by the same person who wrote the documents, binary
relevance, one machine. The thresholds were tuned on the same questions they're reported on, which
flatters them. Treat the numbers as evidence about *differences between methods*, not as a
prediction for real textbooks. A bigger, independently written question set is the first step of
any future tuning.

---

## 8. How retrieval quality shapes the answer

The LLM can only use what retrieval hands it:
* **Missed passage (low recall)** → the model says "not enough information" although the answer
  exists, or worse, fills the gap from memory.
* **Wrong passage first (low precision@1 / MRR)** → with look-alike passages (E-217 vs E-271) the
  model may answer from the wrong one, fluently and confidently. The live test checks that the
  E-271 answer mentions DNS, not E-217.
* **Noise in the context** → more tokens, slower answers, more chances to mix passages up. Hence
  the relevance gate, de-duplication and budget.

This is why retrieval was evaluated **separately** from generation: if an answer is wrong, the
comparison panel (or `POST /api/documents/{id}/search`) shows immediately whether the right passage
was retrieved.

---

## 9. A generation finding: near-miss questions

Retrieval thresholds can't stop every unanswerable question (section 6), so some reach the LLM,
and the Phase 3 grounding rules then have to produce "not enough information". A live test exposed
a failure: for *"Does the FR-200 support Wi-Fi 7 on the 6 GHz band?"* llama3.1 answered *"The FR-200
does not support Wi-Fi 7 … because there is no mention of it in the document"* and marked it
`supported: true`. It treated **absence of evidence as evidence**. This predates Phase 4: dense
retrieval also passes this question to the LLM (cosine 0.395 > 0.25).

LLM output varies between runs, so prompt changes were compared with **6 runs per question**
(`python -m evaluation.near_miss_eval 6`, 7 questions = 42 verdicts per variant):

| Prompt | Correct | Wi-Fi 7 refused | "reset my iPhone" refused | E-999 refused | 4 answerable answered |
|---|---|---|---|---|---|
| A: Phase 3 rules | 30/42 | 0/6 | 0/6 | 6/6 | 24/24 |
| B: + "not mentioning ≠ false; supported only if a source states it" | 31/42 | 1/6 | 0/6 | 6/6 | 24/24 |
| C: B + "answer about the thing the question names, not a similar one" | **33/42** | 3/6 | 0/6 | 6/6 | 24/24 |

C is now the prompt. It helps without hurting answerable questions, but **prompting alone doesn't
solve this for an 8B model**. For "How do I reset my iPhone?" it answered with the router's reset
steps in every run (it swaps the question's subject). One single run had suggested B fixed Wi-Fi 7
completely (4/4); the 6-run comparison showed that was noise. Repeated runs matter.

One deterministic safeguard was added in code: when the model sets `supported: false`, the API
returns the standard sentence instead of the model's free text, which could still contain a guess.
A real fix belongs to generation, not retrieval: an answer-verification step (a second check that
the cited passage actually states the answer) or a larger model. That's noted for Phase 5/6.

---

## 10. Latency, accuracy and compute

| Stage | Cost per question (M4 CPU) |
|---|---|
| BM25 (in-memory index) | 0.1–0.2 ms |
| Embed question + pgvector search | ~4 ms |
| Hybrid (both + RRF + cosine lookup) | ~4 ms |
| Cross-encoder, 20 candidates (≈12 real) | 60–75 ms (≈3.5 ms per candidate) |
| LLM answer (llama3.1 8B, Ollama) | 6–13 s |

* Retrieval is roughly 1% of the total wait even with reranking. The trade-off that matters here is
  **memory and startup**: one more ~90 MB model in RAM, loaded in the background at startup.
* Reranking cost grows **linearly with candidates**, and quality gains flatten once the right
  passage is reliably inside the pool. Choose the pool size with recall@N of the first stage.
* At scale (many documents, many users) the balance shifts: reranking 20 candidates for 100
  concurrent users is 2,000 transformer passes, which is where a GPU, smaller pools or a lighter
  reranker come in.

---

## 11. How to present this in an interview

> "I extended a RAG system's retrieval from dense-only to four modes behind one service: BM25, dense,
> hybrid with Reciprocal Rank Fusion, and hybrid plus a cross-encoder reranker. BM25 uses a
> Lucene-style IDF because the classic IDF goes negative on small per-document indexes. I built a
> passage-level evaluation set with exact-term, paraphrase, mixed and multi-passage questions and
> measured P@K, R@K, MRR, nDCG and latency through the production code path. Results matched the
> theory: BM25 won exact terms (MRR 0.96 vs 0.74), dense won paraphrase (0.93 vs 0.76), hybrid got
> recall@3 of 1.0 everywhere, and reranking took P@1 from 0.84 to 0.93 for ~60 ms on CPU, under 1%
> of answer time. I kept relevance thresholds per signal, never comparing BM25, cosine and RRF
> numbers, and found that cross-encoder logits rank well but are poorly calibrated, so the threshold
> had to be tuned on data. The reranker degrades gracefully to hybrid if it fails. I also reported
> where things didn't work: RRF lost to score fusion with small chunks, and near-miss questions get
> past every retrieval threshold, so the generator has to handle them."

Likely follow-ups: *Why RRF over weighted scores?* (no calibration needed; but measured it's not
always better). *Why not rerank everything?* (linear cost table). *How would you scale BM25?* (a
persistent inverted index: a BM25 extension for PostgreSQL, or a search engine). *How do you know
it's better?* (the evaluation set, and its stated limits).
