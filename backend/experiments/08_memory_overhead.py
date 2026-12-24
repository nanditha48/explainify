"""
Experiment 08: what does memory cost? (Phase 5, Stage 4)

    PYTHONPATH=. .venv/bin/python -m experiments.08_memory_overhead [--n 200] [--json out.json]

Part 1, the memory operations themselves, on the real PostgreSQL (the evaluation database):
each repository/service call a request makes, timed n times. The conversation used for
recent_turns and add_turn holds the maximum stored turns (memory_max_stored_turns), so every
add_turn also trims, which is the worst case.

Part 2, what a conversation adds to a document answer: the whole /ask pipeline (as in
experiment 06: instant fakes for the LLM, embedder, reranker, NLI model and document store), with
and without a conversation. The memory calls are REAL (PostgreSQL), so the difference is the
memory load + save plus, for the graph, its two extra nodes. Both orchestrators.

Real model time (seconds per answer) is unaffected by memory except through what it changes in
the prompt: the rewrite history comes from the database instead of the request, the same size.
For explanations, the learner profile adds at most ~10 short lines to the prompt.

Uses EXPLAINIFY_EVAL_DATABASE_URL (default: explainify_test on :5433), and empties the memory
tables before and after: run it when no tests or evaluations are using that database.
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import psycopg

from app.core.config import Settings
from app.db.database import Database
from app.db.memory_repo import MemoryRepository
from app.services.memory.service import MemoryService, hash_token, new_token
from app.services.rag_service import answer_question
from app.services.retrieval.types import RetrievalMode
from tests.conftest import FakeOllama, chat_reply
from tests.test_answer_pipeline import GOOD, make_verifier
from tests.test_rag import CHUNKS, FakeRepo, document, retrieval_for

DEFAULT_DB = "postgresql://explainify:explainify@localhost:5433/explainify_test"
DB_URL = os.environ.get("EXPLAINIFY_EVAL_DATABASE_URL", DEFAULT_DB)


def summary(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        "p50": round(statistics.median(ordered), 3),
        "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 3),
        "max": round(ordered[-1], 3),
    }


async def timed(call) -> float:
    started = time.perf_counter()
    await call()
    return (time.perf_counter() - started) * 1000


def empty_memory_tables() -> None:
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute("TRUNCATE conversations, learner_sessions RESTART IDENTITY CASCADE")


async def part1(memory: MemoryService, n: int) -> dict:
    settings = memory.settings
    token, session = await memory.create_session()
    await memory.set_memory_enabled(session, True)
    session = await memory.require_session(token)
    for kind, value in (("style", "eli5"), ("difficulty", "hard"), ("learning_preference", "examples from cooking"),
                        ("studying", "black holes"), ("knowledge_gap", "fractions")):
        await memory.save_preference(session, kind, value)
    conversation = await memory.start_conversation("explain", None, session)
    for i in range(settings.memory_max_stored_turns):
        await memory.save_turn(conversation, question=f"Topic {i}", resolved=None, answer="A summary sentence. " * 3)

    async def create_session():
        await memory.repo.create_session(hash_token(new_token()))

    operations = {
        "create_session (insert)": create_session,
        "require_session (touch + read)": lambda: memory.require_session(token),
        "profile (5 preferences)": lambda: memory.profile(session),
        "start_conversation (insert)": lambda: memory.repo.create_conversation("explain", None, session.token_hash),
        "open_conversation (read + checks)": lambda: memory.open_conversation(conversation.id, session, kind="explain"),
        "recent_turns (3 of 20)": lambda: memory.recent_turns(conversation),
        "save_turn (insert + trim to 20)": lambda: memory.save_turn(
            conversation, question="Make it simpler", resolved="Topic 19", answer="A summary sentence. " * 3),
    }
    results = {}
    for name, call in operations.items():
        for _ in range(5):  # warm the pool and the plans
            await call()
        results[name] = summary([await timed(call) for _ in range(n)])
    return results


async def answer_once(orchestrator: str, memory: MemoryService | None, conversation) -> tuple[float, dict]:
    llm = FakeOllama(chat_reply(GOOD))
    settings = Settings(top_k=3, min_similarity=0.25, answer_orchestrator=orchestrator)
    repo = FakeRepo(document(), CHUNKS)
    started = time.perf_counter()
    response = await answer_question(
        repo=repo, retrieval=retrieval_for(repo, settings), llm=llm.client(), settings=settings, document_id=1,
        question="What traps light?", mode=RetrievalMode.DENSE, verifier=make_verifier(), diagnostics=True,
        memory=memory, conversation=conversation)
    return (time.perf_counter() - started) * 1000, response.trace.timings_ms


async def part2(memory: MemoryService, n: int) -> dict:
    results = {}
    for orchestrator in ("graph", "sequential"):
        # The pipeline doesn't check a conversation's kind (the route does), and a document
        # conversation would need a real document row; an unowned conversation stands in.
        conversation = await memory.repo.create_conversation("explain", None, None)
        for _ in range(10):
            await answer_once(orchestrator, None, None)
            await answer_once(orchestrator, memory, conversation)
        plain, with_memory, load, save = [], [], [], []
        for _ in range(n):  # interleaved, so drift affects both equally
            total, _ = await answer_once(orchestrator, None, None)
            plain.append(total)
            total, timings = await answer_once(orchestrator, memory, conversation)
            with_memory.append(total)
            load.append(timings["memory_load"])
            save.append(timings["memory_save"])
        results[orchestrator] = {
            "without_conversation_ms": summary(plain),
            "with_conversation_ms": summary(with_memory),
            "memory_load_ms": summary(load),
            "memory_save_ms": summary(save),
            "added_p50_ms": round(statistics.median(with_memory) - statistics.median(plain), 3),
        }
    return results


async def main(n: int, out: Path | None) -> None:
    settings = Settings(database_url=DB_URL)
    db = Database(DB_URL, settings.embedding_dimension)
    await db.ensure_ready()
    memory = MemoryService(MemoryRepository(db), settings)
    empty_memory_tables()
    try:
        report = {"n": n, "database": "explainify_test (local PostgreSQL 16 + pgvector, Docker)",
                  "part1_operations_ms": await part1(memory, n),
                  "part2_answer_pipeline": await part2(memory, n)}
    finally:
        empty_memory_tables()
        await db.close()

    print(f"Part 1: memory operations on PostgreSQL, n={n} each (ms)")
    print(f"  {'operation':38} {'p50':>7} {'p95':>7} {'max':>7}")
    for name, s in report["part1_operations_ms"].items():
        print(f"  {name:38} {s['p50']:7.2f} {s['p95']:7.2f} {s['max']:7.2f}")
    print(f"\nPart 2: /ask pipeline with instant fakes, with and without a conversation, n={n} (ms)")
    for orchestrator, r in report["part2_answer_pipeline"].items():
        print(f"  {orchestrator:10} without p50 {r['without_conversation_ms']['p50']:6.2f}"
              f"  with p50 {r['with_conversation_ms']['p50']:6.2f}  added p50 {r['added_p50_ms']:5.2f}"
              f"  (load p50 {r['memory_load_ms']['p50']:.2f}, save p50 {r['memory_save_ms']['p50']:.2f};"
              f" with p95 {r['with_conversation_ms']['p95']:.2f})")
    if out:
        out.write_text(json.dumps(report, indent=2))
        print(f"\nSaved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.n, args.json))
