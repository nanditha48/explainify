"""
Stage 4: document conversations in both answer orchestrators (graph and sequential), with an
in-memory stand-in for MemoryService. The database-backed version is in test_memory_api.py.
"""

import uuid
from datetime import UTC, datetime

import pytest

from app.core.config import Settings
from app.core.errors import DatabaseUnavailableError
from app.db.memory_repo import ConversationRow, TurnRow
from app.services.rag_service import answer_question
from app.services.retrieval.types import RetrievalMode
from tests.conftest import FakeOllama, chat_reply
from tests.test_answer_pipeline import ABSTAIN, BAD, CHUNKS, GOOD, make_verifier
from tests.test_rag import FakeRepo, document, retrieval_for

pytestmark = pytest.mark.anyio


class FakeMemory:
    def __init__(self, turns=(), fail_load=False, fail_save=False, gone=False):
        self.turns = [TurnRow(id=i, question=q, resolved=None, style=None, answer=a, example=None,
                              created_at=datetime.now(UTC)) for i, (q, a) in enumerate(turns)]
        self.saved: list[dict] = []
        self.fail_load, self.fail_save, self.gone = fail_load, fail_save, gone

    async def recent_turns(self, conversation):
        if self.fail_load:
            raise DatabaseUnavailableError("down")
        return self.turns[-3:]

    async def save_turn(self, conversation, **turn):
        if self.fail_save:
            raise DatabaseUnavailableError("down")
        if self.gone:  # deleted between load and save
            return 0
        self.saved.append(turn)
        return len(self.turns) + len(self.saved)


def conversation() -> ConversationRow:
    now = datetime.now(UTC)
    return ConversationRow(id=uuid.uuid4(), kind="document", document_id=1, session=None, created_at=now,
                           last_active_at=now)


@pytest.fixture(params=["graph", "sequential"])
def orchestrator(request) -> str:
    return request.param


async def ask(orchestrator, *replies, question="What traps light?", memory=None, conv=None, history=(),
              diagnostics=True):
    llm = FakeOllama(*[chat_reply(r) for r in replies])
    settings = Settings(top_k=3, min_similarity=0.25, answer_orchestrator=orchestrator)
    repo = FakeRepo(document(), CHUNKS)
    response = await answer_question(
        repo=repo, retrieval=retrieval_for(repo, settings), llm=llm.client(), settings=settings, document_id=1,
        question=question, mode=RetrievalMode.DENSE, history=history, verifier=make_verifier(),
        diagnostics=diagnostics, memory=memory, conversation=conv)
    return response, llm


async def test_without_a_conversation_nothing_changes(orchestrator):
    r, _ = await ask(orchestrator, GOOD)
    assert r.conversation is None and r.trace.memory is None
    assert "memory_load" not in r.trace.timings_ms and "memory_save" not in r.trace.timings_ms
    if orchestrator == "graph":
        assert "load_memory" not in [s.node for s in r.trace.steps]


async def test_stored_turns_are_the_rewrite_history_and_the_turn_is_saved(orchestrator):
    memory = FakeMemory([("What do black holes do?", "Black holes trap light [1].")])
    conv = conversation()
    rewrite = {"question": "How do black holes trap light?"}
    r, llm = await ask(orchestrator, rewrite, GOOD, question="How do they do it?", memory=memory, conv=conv)
    assert r.rewritten_question == "How do black holes trap light?"
    assert "What do black holes do?" in llm.chat_requests[0]["messages"][1]["content"]  # history came from memory
    assert r.question == "How do they do it?"  # the original question is preserved
    assert memory.saved == [{"question": "How do they do it?", "resolved": "How do black holes trap light?",
                             "answer": "Black holes trap light [1]."}]
    assert (r.conversation.id, r.conversation.turns, r.conversation.saved) == (conv.id, 2, True)
    assert (r.trace.memory.turns_loaded, r.trace.memory.saved) == (1, True)
    assert {"memory_load", "memory_save"} <= set(r.trace.timings_ms)


async def test_an_abstention_is_saved_too(orchestrator):
    memory = FakeMemory()
    r, _ = await ask(orchestrator, ABSTAIN, memory=memory, conv=conversation())
    assert r.verification.status == "abstained" and r.conversation.saved and len(memory.saved) == 1


async def test_a_failed_save_still_returns_the_answer(orchestrator):
    r, _ = await ask(orchestrator, GOOD, memory=FakeMemory(fail_save=True), conv=conversation())
    assert r.supported and r.conversation.saved is False and r.conversation.turns == 0


async def test_a_conversation_deleted_mid_request_is_reported_unsaved(orchestrator):
    r, _ = await ask(orchestrator, GOOD, memory=FakeMemory(gone=True), conv=conversation())
    assert r.supported and r.conversation.saved is False


async def test_a_failed_load_is_an_error_not_a_silent_loss_of_context(orchestrator):
    with pytest.raises(DatabaseUnavailableError):
        await ask(orchestrator, GOOD, memory=FakeMemory(fail_load=True), conv=conversation())


async def test_both_orchestrators_agree_with_memory():
    results = {}
    for name in ("graph", "sequential"):
        memory = FakeMemory([("What do black holes do?", "Black holes trap light [1].")])
        r, llm = await ask(name, {"question": "How do black holes trap light?"}, BAD, GOOD,
                           question="How do they do it?", memory=memory, conv=conversation())
        results[name] = (r.answer, r.rewritten_question, r.verification.status, r.verification.retries,
                         r.conversation.turns, r.conversation.saved, memory.saved, len(llm.chat_requests))
    assert results["graph"] == results["sequential"]


async def test_graph_steps_include_the_memory_nodes():
    r, _ = await ask("graph", GOOD, memory=FakeMemory(), conv=conversation())
    names = [s.node for s in r.trace.steps]
    assert names[:2] == ["prepare", "load_memory"] and names[-1] == "save_turn"
