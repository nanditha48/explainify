"""
Experiment 3: BM25 by hand, then checked against the library Explainify uses.

Run from backend/:   python -m experiments.03_bm25_basics

What it shows:
  1. Term frequency (TF) and document frequency for a tiny corpus.
  2. IDF: rare terms count more. Classic IDF goes NEGATIVE for common terms; Lucene IDF doesn't.
  3. TF saturation (k1): the 10th occurrence adds far less than the 2nd.
  4. Length normalisation (b): the same match counts more in a short chunk.
  5. A full BM25 score computed by hand equals LuceneBM25 (app/services/retrieval).
  6. Where BM25 fails: synonyms and paraphrase score 0. Where it shines: exact codes.
"""

import math
from collections import Counter

from app.services.retrieval.bm25_retriever import LuceneBM25
from app.services.retrieval.tokenizer import tokenize

K1, B = 1.2, 0.75

CORPUS = [
    "The car engine overheated, so the car stopped on the motorway.",
    "An automobile needs regular oil changes to keep its engine healthy.",
    "Error E-271 means the DNS upstream server timed out.",
    "Error E-217 means the DHCP address pool is exhausted.",
    "Bananas are rich in potassium.",
]


def classic_idf(n_docs: int, n_with_term: int) -> float:
    return math.log((n_docs - n_with_term + 0.5) / (n_with_term + 0.5))


def lucene_idf(n_docs: int, n_with_term: int) -> float:
    return math.log(1 + (n_docs - n_with_term + 0.5) / (n_with_term + 0.5))


def tf_part(tf: int, doc_len: int, avgdl: float, k1: float = K1, b: float = B) -> float:
    return tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avgdl))


def bm25_by_hand(query: str, docs: list[list[str]]) -> list[float]:
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    df = Counter(term for d in docs for term in set(d))
    scores = []
    for d in docs:
        counts = Counter(d)
        scores.append(sum(
            lucene_idf(n, df[q]) * tf_part(counts[q], len(d), avgdl) for q in tokenize(query) if counts[q]
        ))
    return scores


def main() -> None:
    docs = [tokenize(t) for t in CORPUS]
    print("1) Tokens (lowercased, split letters/digits, stopwords removed, stemmed):")
    for text, toks in zip(CORPUS, docs, strict=True):
        print(f"   {toks}\n      ← {text}")

    n = len(docs)
    df = Counter(term for d in docs for term in set(d))
    print(f"\n2) IDF with N = {n} documents (n = how many contain the term):")
    print(f"   {'term':<10} {'n':>2}  {'classic':>8}  {'lucene':>7}")
    for term in ["error", "engin", "car", "271", "banana"]:
        print(f"   {term:<10} {df[term]:>2}  {classic_idf(n, df[term]):>8.3f}  {lucene_idf(n, df[term]):>7.3f}")
    print("   A term in 3 of 5 documents gets a NEGATIVE classic IDF: matching it would LOWER the score.")
    for n_with in (3, 4, 5):
        print(f"   n={n_with}: classic {classic_idf(n, n_with):+.3f}, lucene {lucene_idf(n, n_with):+.3f}")

    print("\n3) TF saturation (doc length = average): contribution of tf occurrences, before IDF")
    for k1 in (0.5, 1.2, 3.0):
        row = "  ".join(f"tf={tf}:{tf_part(tf, 10, 10, k1=k1):.2f}" for tf in (1, 2, 3, 5, 10, 50))
        print(f"   k1={k1:<4} {row}   (ceiling = k1+1 = {k1 + 1})")
    print("   Plain keyword counting would give 1, 2, 3, 5, 10, 50: no ceiling, so repetition wins.")

    print("\n4) Length normalisation: tf=1 in a short vs a long chunk (avgdl = 10 words)")
    for b in (0.0, 0.75, 1.0):
        print(f"   b={b:<4} 5 words: {tf_part(1, 5, 10, b=b):.3f}   10 words: {tf_part(1, 10, 10, b=b):.3f}"
              f"   40 words: {tf_part(1, 40, 10, b=b):.3f}")

    print("\n5) Full scores: by hand vs LuceneBM25 (the class Explainify uses)")
    model = LuceneBM25(docs, k1=K1, b=B)
    for query in ["car engine", "error E271", "What does E-271 mean?", "vehicle motor problems"]:
        hand = bm25_by_hand(query, docs)
        lib = model.get_scores(tokenize(query))
        assert all(abs(h - x) < 1e-9 for h, x in zip(hand, lib, strict=True)), (hand, lib)
        best = max(range(n), key=lambda i: lib[i])
        print(f"   {query!r:<26} → {[round(float(x), 3) for x in lib]}   best: doc {best + 1}"
              f"{'' if lib[best] > 0 else ' (all zero: nothing matched)'}")
    print("   By-hand and library scores are identical (asserted).")

    print("\n6) What this shows:")
    print("   * 'car engine': doc 1 beats doc 2 (it says 'car' twice); doc 2 only shares 'engine'.")
    print("   * 'error E271' and 'E-271' both find doc 3, NOT doc 4 (E-217): exact codes are BM25's")
    print("     strength. '271' appears in one document, so its IDF is high.")
    print("   * 'vehicle motor problems' scores 0 everywhere: no shared words. BM25 can't know that")
    print("     vehicle ≈ car ≈ automobile. That gap is what dense embeddings fill.")


if __name__ == "__main__":
    main()
