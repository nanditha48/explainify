"""
Retrieval evaluation: every retrieval mode on the same labelled questions, through the PRODUCTION
code path (RetrievalService → pgvector / BM25 / RRF / cross-encoder), with real models.

Run from backend/ (needs the database: docker compose up -d):
    python -m evaluation.retrieval_eval
    python -m evaluation.retrieval_eval --rerank-candidates 5      # cheaper reranking
    python -m evaluation.retrieval_eval --chunk-size 400 --overlap 60 --verbose
    python -m evaluation.retrieval_eval --json evaluation/results/phase4.json
    python -m evaluation.retrieval_eval --split test --json …   # Stage 5: validation / locked test

It ingests the two evaluation documents (evaluation/dataset.py) into the TEST database
(EXPLAINIFY_EVAL_DATABASE_URL, default explainify_test), runs every query in every mode, scores the
rankings (evaluation/metrics.py), then deletes the documents again.

Relevance is per passage: a chunk is relevant if it contains one of the query's evidence phrases.
Latency is the median of --repeat runs per query, after a warm-up, so model loading isn't counted.
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import Settings
from app.db.database import Database
from app.db.documents_repo import ChunkRow, DocumentsRepository
from app.services.chunking import chunk_pages
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import extract_pages
from app.services.retrieval.bm25_retriever import BM25IndexCache
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.types import Method, RetrievalMode
from evaluation.corpus import build_pdf
from evaluation import splits
from evaluation.dataset import EvalQuery, normalise
from evaluation.metrics import ndcg_at_k, precision_at_k, reciprocal_rank, recall_at_k

KS = (1, 3, 5)
K_MAX = 10
DEFAULT_DB = "postgresql://explainify:explainify@localhost:5433/explainify_test"

# --- The Phase 3 baseline: count shared words (no IDF, no saturation, no length normalisation) ---

_STOP = set(
    "a an the and or but if of to in on at by for with from as is are was were be been being do does "
    "did i my me we our you your it its this that these those what which who whom how why when where "
    "there their they them can could would should will just so than too very into out up down over "
    "some any all get gets got have has had not no".split()
)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def keyword_rank(question: str, chunks: list[ChunkRow]) -> list[int]:
    q = _words(question)
    scores = {c.chunk_id: len(q & _words(c.content)) for c in chunks}
    return [cid for cid in sorted(scores, key=lambda cid: -scores[cid]) if scores[cid] > 0]


# --- Scoring ------------------------------------------------------------------------------------


@dataclass
class Run:
    """One configuration's results over all queries."""

    label: str
    per_query: list[dict] = field(default_factory=list)  # metrics + latency per query

    def mean(self, key: str, kind: str | None = None) -> float:
        rows = [r for r in self.per_query if kind is None or r["kind"] == kind]
        return statistics.fmean(r[key] for r in rows) if rows else float("nan")

    def latency(self, pct: float) -> float:
        values = sorted(r["latency_ms"] for r in self.per_query)
        return values[min(len(values) - 1, round(pct * (len(values) - 1)))]


def score_query(q: EvalQuery, ranking: list[int], evidence_by_chunk: dict[int, set[int]]) -> dict:
    found = [evidence_by_chunk.get(cid, set()) for cid in ranking]
    relevant = [bool(f) for f in found]
    n_relevant_chunks = sum(1 for e in evidence_by_chunk.values() if e)
    row = {"query": q.query, "kind": q.kind, "document": q.document, "top1_relevant": bool(relevant[:1] and relevant[0])}
    for k in KS:
        row[f"P@{k}"] = precision_at_k(relevant, k)
        row[f"R@{k}"] = recall_at_k(found, k, len(q.evidence))
    row["MRR"] = reciprocal_rank(relevant)
    row["nDCG@5"] = ndcg_at_k(relevant, 5, n_relevant_chunks)
    return row


def evidence_map(q: EvalQuery, chunks: list[ChunkRow]) -> dict[int, set[int]]:
    """chunk id → indexes of the evidence phrases it contains. Fails loudly on a bad label."""
    phrases = [normalise(p) for p in q.evidence]
    mapping = {c.chunk_id: {i for i, p in enumerate(phrases) if p in normalise(c.content)} for c in chunks}
    for i, p in enumerate(phrases):
        if not any(i in s for s in mapping.values()):
            raise SystemExit(f"Evidence phrase not found in any chunk: {p!r} (query: {q.query!r})")
    return mapping


# --- Running --------------------------------------------------------------------------------------


async def ingest(repo: DocumentsRepository, embedder: EmbeddingService, settings: Settings,
                 documents) -> dict[str, tuple[int, list[ChunkRow]]]:
    docs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for d in documents:
            pages = extract_pages(build_pdf(Path(tmp) / d.filename, d.pages, d.title))
            chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
            vectors = await asyncio.to_thread(embedder.embed_documents, [c.text for c in chunks])
            row = await repo.create(filename=d.filename, size_bytes=0, page_count=len(pages), title=d.title,
                                    embedding_model=embedder.model_name)
            await repo.save_chunks(row.id, chunks, vectors, len(pages))
            docs[d.key] = (row.id, await repo.list_chunks(row.id))
    return docs


async def timed(coro_factory, repeat: int):
    """Run repeat times; return the last result and the median wall time in ms."""
    times, result = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        result = await coro_factory()
        times.append((time.perf_counter() - start) * 1000)
    return result, statistics.median(times)


async def evaluate(args: argparse.Namespace) -> dict:
    split = splits.get(args.split)
    lock = splits.require_locked_test_set() if split.name == "test" else None
    queries, unanswerable = split.answerable, [(c.question, c.document) for c in split.unanswerable]
    settings = Settings(
        chunk_size=args.chunk_size, chunk_overlap=args.overlap, rerank_candidates=args.rerank_candidates,
        candidates_per_method=args.candidates, rrf_k=args.rrf_k,
    )
    url = os.environ.get("EXPLAINIFY_EVAL_DATABASE_URL", DEFAULT_DB)
    db = Database(url, settings.embedding_dimension)
    await db.ensure_ready()
    repo = DocumentsRepository(db)
    embedder = EmbeddingService(settings.embedding_model, settings.embedding_dimension)
    reranker = CrossEncoderReranker(settings.reranker_model, batch_size=settings.reranker_batch_size)
    embedder.load()
    reranker.load()

    docs = await ingest(repo, embedder, settings, split.documents)
    try:
        def service(**overrides) -> RetrievalService:
            return RetrievalService(repo, embedder, BM25IndexCache(), reranker, settings.model_copy(update=overrides))

        rrf, normalised = service(), service(fusion="normalised")
        configs = [
            ("keyword (Phase 3)", None, None),
            ("bm25", rrf, RetrievalMode.BM25),
            ("dense", rrf, RetrievalMode.DENSE),
            ("hybrid (normalised)", normalised, RetrievalMode.HYBRID),
            ("hybrid (RRF)", rrf, RetrievalMode.HYBRID),
            ("hybrid + rerank", rrf, RetrievalMode.HYBRID_WITH_RERANKING),
        ]

        # Warm-up: build BM25 indexes and run each model once, so timings exclude one-off costs.
        for _, svc, mode in configs[1:]:
            for doc_id, _ in docs.values():
                await svc.retrieve(doc_id, "warm up", mode, K_MAX)

        runs = []
        for label, svc, mode in configs:
            run = Run(label)
            for q in queries:
                doc_id, chunks = docs[q.document]
                if svc is None:
                    ranking, ms = await timed(lambda: _keyword(q.query, chunks), args.repeat)
                else:
                    result, ms = await timed(lambda: svc.retrieve(doc_id, q.query, mode, K_MAX), args.repeat)
                    ranking = [c.chunk_id for c in result.candidates]
                row = score_query(q, ranking, evidence_map(q, chunks))
                row["latency_ms"] = ms
                run.per_query.append(row)
            runs.append(run)

        gate = await gate_analysis(rrf, docs, settings, queries, unanswerable)
    finally:
        for doc_id, _ in docs.values():
            await repo.delete(doc_id)
        await db.close()

    report = {
        "settings": {k: getattr(settings, k) for k in (
            "chunk_size", "chunk_overlap", "candidates_per_method", "rerank_candidates", "rrf_k",
            "min_similarity", "min_bm25_score", "min_rerank_score", "embedding_model", "reranker_model")},
        "chunks": {k: len(v[1]) for k, v in docs.items()},
        "split": split.describe(), "test_lock": lock,
        "queries": len(queries), "query_ids": [getattr(q, "id", q.query) for q in queries],
        "runs": [{"label": r.label, **summary(r), "by_kind": by_kind(r), "per_query": r.per_query} for r in runs],
        "gate": gate,
    }
    print_report(report, runs, args.verbose, queries)
    return report


async def _keyword(question: str, chunks: list[ChunkRow]) -> list[int]:
    return keyword_rank(question, chunks)


def summary(run: Run) -> dict:
    keys = [f"P@{k}" for k in KS] + [f"R@{k}" for k in KS] + ["MRR", "nDCG@5"]
    out = {k: round(run.mean(k), 3) for k in keys}
    out["latency_ms_mean"] = round(run.mean("latency_ms"), 1)
    out["latency_ms_p95"] = round(run.latency(0.95), 1)
    return out


def by_kind(run: Run) -> dict:
    kinds = sorted({r["kind"] for r in run.per_query})
    return {k: {"n": sum(r["kind"] == k for r in run.per_query), "R@3": round(run.mean("R@3", k), 3),
                "MRR": round(run.mean("MRR", k), 3)} for k in kinds}


async def gate_analysis(svc: RetrievalService, docs, settings: Settings, queries, unanswerable_questions) -> dict:
    """
    Would each mode call the LLM (≥1 of the top_k chunks passes its relevance threshold)?
    Answerable questions should pass, unanswerable ones shouldn't. Also records the top score of
    each signal, to see where the thresholds should sit.
    """
    out = {}
    for mode in (RetrievalMode.BM25, RetrievalMode.DENSE, RetrievalMode.HYBRID, RetrievalMode.HYBRID_WITH_RERANKING):
        answerable, unanswerable = [], []
        for q in queries:
            doc_id, chunks = docs[q.document]
            r = await svc.retrieve(doc_id, q.query, mode, settings.top_k)
            evidence = evidence_map(q, chunks)
            answerable.append({
                "question": q.query,
                "passes": any(r.relevant),
                "relevant_passes": any(ok and evidence.get(c.chunk_id) for c, ok in zip(r.candidates, r.relevant, strict=True)),
                "top": _top(r, mode),
            })
        for question, key in unanswerable_questions:
            r = await svc.retrieve(docs[key][0], question, mode, settings.top_k)
            unanswerable.append({"question": question, "passes": any(r.relevant), "top": _top(r, mode)})
        out[mode.value] = {
            "answerable_pass_rate": round(statistics.fmean(a["passes"] for a in answerable), 3),
            "answerable_relevant_pass_rate": round(statistics.fmean(a["relevant_passes"] for a in answerable), 3),
            "unanswerable_rejected": sum(not u["passes"] for u in unanswerable),
            "unanswerable_total": len(unanswerable),
            "answerable_top_scores": sorted(a["top"] for a in answerable if a["top"] is not None),
            "answerable_by_question": {a["question"]: a["top"] for a in answerable},
            "unanswerable_top_scores": {u["question"]: u["top"] for u in unanswerable},
        }
    return out


def _top(result, mode: RetrievalMode) -> float | None:
    """The best score of the signal this mode's threshold uses."""
    key = {RetrievalMode.BM25: Method.BM25, RetrievalMode.DENSE: Method.DENSE,
           RetrievalMode.HYBRID: Method.DENSE, RetrievalMode.HYBRID_WITH_RERANKING: Method.RERANK}[mode]
    values = [c.scores[key] for c in result.candidates if key in c.scores]
    return round(max(values), 3) if values else None


def print_report(report: dict, runs: list[Run], verbose: bool, queries) -> None:
    s = report["settings"]
    print(f"\nsplit {report['split']['split']}: {report['queries']} queries over 2 documents ({report['chunks']} chunks), chunk size "
          f"{s['chunk_size']}/{s['chunk_overlap']}, candidates/method {s['candidates_per_method']}, "
          f"rerank candidates {s['rerank_candidates']}, RRF k={s['rrf_k']}\n")
    head = f"{'method':<20}" + "".join(f"{h:>7}" for h in ["P@1", "P@3", "P@5", "R@1", "R@3", "R@5", "MRR", "nDCG@5"])
    print(head + f"{'ms mean':>9}{'ms p95':>8}")
    for r in report["runs"]:
        print(f"{r['label']:<20}" + "".join(f"{r[k]:>7.2f}" for k in
              ["P@1", "P@3", "P@5", "R@1", "R@3", "R@5", "MRR", "nDCG@5"])
              + f"{r['latency_ms_mean']:>9.1f}{r['latency_ms_p95']:>8.1f}")

    kinds = list(report["runs"][0]["by_kind"])
    print("\nBy question type — R@3 / MRR (n):")
    print(f"{'method':<20}" + "".join(f"{k + ' (' + str(report['runs'][0]['by_kind'][k]['n']) + ')':>18}" for k in kinds))
    for r in report["runs"]:
        print(f"{r['label']:<20}" + "".join(f"{r['by_kind'][k]['R@3']:>10.2f} / {r['by_kind'][k]['MRR']:.2f}" for k in kinds))

    print("\nRelevance gate (top_k chunks; does anything pass the threshold?):")
    for mode, g in report["gate"].items():
        print(f"  {mode:<22} answerable passed {g['answerable_pass_rate']:.2f} "
              f"(with a truly relevant chunk {g['answerable_relevant_pass_rate']:.2f}), "
              f"unanswerable rejected {g['unanswerable_rejected']}/{g['unanswerable_total']}")
        lows = g["answerable_top_scores"][:3]
        highs = sorted((v for v in g["unanswerable_top_scores"].values() if v is not None), reverse=True)[:3]
        print(f"  {'':<22} lowest answerable top scores {lows}, highest unanswerable {highs}")

    if verbose:
        print("\nTop-1 relevant? (✓/✗) per query:")
        print(" " * 62 + "".join(f"{r.label[:9]:>10}" for r in runs))
        for i, q in enumerate(queries):
            marks = "".join(f"{'✓' if r.per_query[i]['top1_relevant'] else '✗':>10}" for r in runs)
            print(f"  [{q.kind[:5]:<5}] {q.query[:52]:<52}{marks}")


def main() -> None:
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--chunk-size", type=int, default=defaults.chunk_size)
    parser.add_argument("--overlap", type=int, default=defaults.chunk_overlap)
    parser.add_argument("--candidates", type=int, default=defaults.candidates_per_method)
    parser.add_argument("--rerank-candidates", type=int, default=defaults.rerank_candidates)
    parser.add_argument("--rrf-k", type=float, default=defaults.rrf_k)
    parser.add_argument("--repeat", type=int, default=3, help="runs per query for the latency median")
    parser.add_argument("--json", type=Path, help="also write the full report as JSON")
    parser.add_argument("--verbose", action="store_true", help="per-query top-1 table")
    parser.add_argument("--split", choices=splits.SPLITS, default="dev",
                        help="dev (default, the Phase 4 set), validation, or the locked test set")
    args = parser.parse_args()
    report = asyncio.run(evaluate(args))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
