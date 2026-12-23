"""
Experiment 4: Reciprocal Rank Fusion by hand, then bi-encoder vs cross-encoder.

Run from backend/:   python -m experiments.04_rrf_and_reranking

  1. RRF step by step on two small rankings, checked against app/services/retrieval/rrf.py.
  2. Why raw scores can't simply be added (different scales), and what min-max does.
  3. The same question/passage pairs scored by the bi-encoder (cosine of separate embeddings)
     and the cross-encoder (both texts read together).
  4. Cost: how reranking time grows with the number of candidates, vs embedding a query.
"""

import time

import numpy as np

from app.core.config import Settings
from app.services.embedding_service import EmbeddingService
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.rrf import normalised_score_fusion, reciprocal_rank_fusion

K = 60


def section_1_rrf() -> None:
    print("1) RRF by hand, k = 60.  RRF(d) = Σ 1 / (k + rank_i(d))")
    bm25 = ["E-271 section", "E-217 section", "DNS fallback section"]
    dense = ["DNS fallback section", "E-271 section", "Wi-Fi section"]
    print(f"   BM25 ranking : {bm25}\n   dense ranking: {dense}")
    by_hand = {}
    for name in dict.fromkeys(bm25 + dense):
        parts = []
        for ranking in (bm25, dense):
            if name in ranking:
                parts.append((ranking.index(name) + 1))
        score = sum(1 / (K + r) for r in parts)
        by_hand[name] = score
        terms = " + ".join(f"1/(60+{r})" for r in parts)
        print(f"   {name:<22} = {terms:<22} = {score:.5f}")
    library = reciprocal_rank_fusion({"bm25": bm25, "dense": dense}, k=K)
    assert [n for n, _ in library] == sorted(by_hand, key=lambda n: -by_hand[n])
    assert all(abs(by_hand[n] - s) < 1e-12 for n, s in library)
    print(f"   fused order  : {[n for n, _ in library]}   (matches rrf.py)")
    print("   'E-271 section' (1st + 2nd) edges out 'DNS fallback' (3rd + 1st); both beat 'E-217',\n"
          "   which is 2nd in BM25 but missing from dense. Being found by both lists is rewarded.")

    print("\n   Effect of k on the gap between rank 1 and rank 10:")
    for k in (0, 1, 10, 60, 100):
        r1, r10 = 1 / (k + 1), 1 / (k + 10)
        print(f"   k={k:<4} rank1={r1:.4f}  rank10={r10:.4f}  ratio={r1 / r10:.1f}×")
    print("   Small k: the top rank dominates. Large k: being found by several lists matters more.")


def section_2_scales() -> None:
    print("\n2) Why not just add the scores?")
    bm25 = [("A", 14.2), ("B", 9.8), ("C", 2.1)]
    dense = [("C", 0.62), ("A", 0.41), ("D", 0.39)]
    naive: dict[str, float] = {}
    for key, s in bm25 + dense:
        naive[key] = naive.get(key, 0) + s
    print(f"   BM25 {bm25}\n   cosine {dense}")
    print(f"   raw sum      : {sorted(naive.items(), key=lambda kv: -kv[1])}")
    print("   → BM25's large numbers decide everything; dense's opinion (C first) is drowned out.")
    fused = normalised_score_fusion({"bm25": bm25, "dense": dense})
    print(f"   min-max fused: {[(k, round(v, 2)) for k, v in fused]}")
    rrf = reciprocal_rank_fusion({"bm25": [k for k, _ in bm25], "dense": [k for k, _ in dense]})
    print(f"   RRF          : {[(k, round(v, 4)) for k, v in rrf]}")


def section_3_bi_vs_cross(embedder: EmbeddingService, reranker: CrossEncoderReranker) -> None:
    print("\n3) Bi-encoder (cosine of separate vectors) vs cross-encoder (reads the pair together)")
    question = "What does error E-271 mean?"
    passages = [
        "Error E-271 means the upstream DNS server did not answer in time, so websites fail to load.",
        "Error E-217 means the DHCP address pool is exhausted, so new devices cannot get an address.",
        "Error E-512 means the 5 GHz radio detected weather radar on a DFS channel.",
        "Bananas are rich in potassium.",
    ]
    q = embedder.embed_query(question)
    cos = embedder.embed_documents(passages) @ q
    ce = reranker.score(question, passages)
    print(f"   question: {question!r}")
    print(f"   {'cosine':>7} {'cross':>7}  passage")
    for c, x, p in zip(cos, ce, passages, strict=True):
        print(f"   {c:>7.3f} {x:>7.2f}  {p[:70]}")
    cos_gap = cos[0] - max(cos[1:3])
    ce_gap = ce[0] - max(ce[1:3])
    print(f"   Margin of the right passage over the best look-alike: cosine {cos_gap:.3f} "
          f"({cos_gap / (cos.max() - cos.min()):.0%} of its range), cross-encoder {ce_gap:.2f} "
          f"({ce_gap / (ce.max() - ce.min()):.0%} of its range).")

    print("\n   Negation, another case where reading both together matters:")
    question = "Which antibiotics work against viruses?"
    passages = ["Antibiotics kill bacteria but they do not work against viruses.",
                "Antivirals such as oseltamivir work against influenza viruses."]
    cos = embedder.embed_documents(passages) @ embedder.embed_query(question)
    ce = reranker.score(question, passages)
    for c, x, p in zip(cos, ce, passages, strict=True):
        print(f"   {c:>7.3f} {x:>7.2f}  {p}")
    print(f"   bi-encoder prefers: {'the negated sentence' if cos[0] > cos[1] else 'antivirals'};  "
          f"cross-encoder prefers: {'the negated sentence' if ce[0] > ce[1] else 'antivirals'}")


def section_4_cost(embedder: EmbeddingService, reranker: CrossEncoderReranker) -> None:
    print("\n4) Cost on this machine (CPU): reranking grows linearly with the number of candidates")
    passage = ("Error E-310 means thermal throttling: the internal temperature passed 85 degrees Celsius, "
               "so the router reduced its speed to protect itself. ") * 4  # ~600 characters, like a chunk
    question = "My router gets too hot and slows down, what should I do?"
    reranker.score(question, [passage])  # warm-up
    embedder.embed_query(question)
    start = time.perf_counter()
    for _ in range(10):
        embedder.embed_query(question)
    print(f"   bi-encoder: embed one question            {(time.perf_counter() - start) * 100:7.1f} ms")
    for n in (1, 5, 10, 20, 50, 100):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            reranker.score(question, [passage] * n)
            times.append((time.perf_counter() - start) * 1000)
        ms = float(np.median(times))
        print(f"   cross-encoder: {n:>3} candidates               {ms:7.1f} ms  ({ms / n:.1f} ms each)")
    print("   Chunk vectors are computed once at upload, so dense search costs one embedding per\n"
          "   question; a cross-encoder must run once per (question, passage) pair at question time.")


def main() -> None:
    section_1_rrf()
    section_2_scales()
    s = Settings()
    embedder = EmbeddingService(s.embedding_model, s.embedding_dimension)
    reranker = CrossEncoderReranker(s.reranker_model, batch_size=s.reranker_batch_size)
    section_3_bi_vs_cross(embedder, reranker)
    section_4_cost(embedder, reranker)


if __name__ == "__main__":
    main()
