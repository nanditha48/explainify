"""
Experiment 06: what does LangGraph orchestration cost? (Phase 5, Stage 2)

    python -m experiments.06_langgraph_overhead [--n 300]

The real /ask spends seconds in llama3.1 and tens of milliseconds in retrieval and verification.
Those are identical under both orchestrators, and their run-to-run noise (±seconds) would hide a
millisecond difference. So this runs the WHOLE pipeline code (rewrite gate, retrieval service, context
selection, coverage, the verifier, response building, tracing) with instant fakes for the database,
embedder, reranker, LLM and NLI model (the ones the test suite uses). What's left is the
orchestration itself: LangGraph's graph versus the Stage 1 straight-line function.

The end-to-end comparison with real models is `python -m evaluation.answer_eval --configs phase5
phase5_sequential` (docs/phase5-stage2-langgraph.md has both).
"""

import argparse
import asyncio
import statistics
import time

from app.core.config import Settings
from app.schemas.documents import HistoryTurn
from app.services.rag_service import answer_question
from app.services.retrieval.types import RetrievalMode
from tests.conftest import FakeOllama, chat_reply
from tests.test_answer_pipeline import BAD, GOOD, make_verifier
from tests.test_rag import CHUNKS, FakeRepo, document, retrieval_for

HISTORY = [HistoryTurn(question="What do black holes do?", answer="Black holes trap light [1].")]
SCENARIOS = {
    # name: (LLM replies, question, history)   nodes run by the graph
    "abstain: not in document": ((), "How do I reset my iPhone?", ()),  # 6
    "supported first time": ((GOOD,), "What traps light?", ()),  # 8
    "retry, then supported": ((BAD, GOOD), "What traps light?", ()),  # 10
    "follow-up + retry": (({"question": "How do black holes trap light?"}, BAD, GOOD), "How do they do it?",
                          HISTORY),  # 11 (the longest path)
}


async def one(orchestrator: str, replies, question: str, history, diagnostics: bool) -> float:
    settings = Settings(top_k=3, min_similarity=0.25, answer_orchestrator=orchestrator)
    llm = FakeOllama(*[chat_reply(r) for r in replies])
    repo = FakeRepo(document(), CHUNKS)
    retrieval = retrieval_for(repo, settings)
    verifier = make_verifier()
    started = time.perf_counter()
    await answer_question(repo=repo, retrieval=retrieval, llm=llm.client(), settings=settings, document_id=1,
                          question=question, mode=RetrievalMode.DENSE, history=history, verifier=verifier,
                          diagnostics=diagnostics)
    return (time.perf_counter() - started) * 1000


async def main(n: int) -> None:
    print(f"{n} requests per cell, after 20 warm-up requests; milliseconds per request (pure orchestration "
          "+ pipeline code, no model time)\n")
    print(f"{'scenario':28} {'diag':>5} | {'sequential p50':>14} {'p95':>6} | {'graph p50':>9} {'p95':>6} | "
          f"{'overhead p50':>12}")
    for name, (replies, question, history) in SCENARIOS.items():
        for diagnostics in (False, True):
            results = {}
            for orchestrator in ("sequential", "graph"):
                for _ in range(20):
                    await one(orchestrator, replies, question, history, diagnostics)
                times = [await one(orchestrator, replies, question, history, diagnostics) for _ in range(n)]
                times.sort()
                results[orchestrator] = (statistics.median(times), times[int(0.95 * (len(times) - 1))])
            (s50, s95), (g50, g95) = results["sequential"], results["graph"]
            print(f"{name:28} {str(diagnostics):>5} | {s50:14.2f} {s95:6.2f} | {g50:9.2f} {g95:6.2f} | "
                  f"{g50 - s50:+12.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300)
    asyncio.run(main(parser.parse_args().n))
