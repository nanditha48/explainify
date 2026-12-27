"""Execution traces (Part 2, Milestone 1), unit level: spans, sanitisation and the in-memory store.
The HTTP behaviour (explain and quiz traces, retries, leaks, session binding) is in test_trace_api.py."""

import asyncio

import pytest
from pydantic import BaseModel, ValidationError

from app.core import tracing
from app.core.errors import AppError, SessionNotFoundError
from app.services.llm_service import LLMTimeoutError


class Clock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def traced(operation: str = "explain", session_hash: str | None = None, clock=None) -> tracing.Trace:
    return tracing.Trace(operation, "req12345", session_hash, **({"clock": clock} if clock else {}))


# --- Spans --------------------------------------------------------------------------------------


def test_without_a_trace_spans_record_nothing_and_change_nothing():
    assert not tracing.active()
    with tracing.span("prompt.construction", chars=3) as s:
        s.annotate(more=1)
        s.fail("x")
        value = 42
    tracing.mark("model.selection", model="m")
    tracing.record_since_start("request.validation")
    tracing.record_error("boom")
    assert value == 42 and s is tracing.NO_SPAN


def test_spans_nest_and_record_status_timing_and_parents():
    clock = Clock()
    trace = traced(clock=clock)
    with tracing.trace_scope(trace, method="POST"):
        with tracing.span("outer", code_ref="m:f", n=1):
            clock.t += 0.010
            with tracing.span("inner"):
                clock.t += 0.005
        tracing.mark("decision", choice="a")
    trace.finish(200)
    root, outer, inner, decision = trace.spans
    assert (root.parent_id, outer.parent_id, inner.parent_id, decision.parent_id) == (None, root.id, outer.id, root.id)
    assert outer.status == inner.status == decision.status == "ok"
    public = trace.to_public()["spans"]
    assert public[1]["duration_ms"] == pytest.approx(15.0) and public[2]["duration_ms"] == pytest.approx(5.0)
    assert public[1]["start_ms"] <= public[2]["start_ms"] <= public[2]["end_ms"] <= public[1]["end_ms"]
    assert public[1]["code_ref"] == "m:f" and public[1]["meta"] == {"n": 1}


def test_a_span_that_raises_is_an_error_with_a_code_and_the_exception_still_propagates():
    trace = traced()
    with tracing.trace_scope(trace):
        with pytest.raises(LLMTimeoutError):
            with tracing.span("llm.inference"):
                raise LLMTimeoutError("The local model took longer than 120 seconds about 'my secret topic'")
    s = trace.spans[1]
    assert s.status == "error" and s.error == "llm_timeout"
    assert "secret" not in str(trace.to_public())  # the message is never recorded


@pytest.mark.parametrize("exc, code", [
    (SessionNotFoundError("x"), "session_not_found"),
    (AppError("x"), "internal_error"),
    (TimeoutError(), "timeout"),
    (RuntimeError("leaky message"), "internal_error"),
])
def test_error_codes_never_messages(exc, code):
    assert tracing.error_code(exc) == code


def test_a_pydantic_validation_error_is_invalid_output():
    class M(BaseModel):
        n: int

    with pytest.raises(ValidationError) as info:
        M.model_validate({"n": "not a number"})
    assert tracing.error_code(info.value) == "invalid_output"


def test_fail_marks_a_span_failed_without_an_exception():
    trace = traced()
    with tracing.trace_scope(trace):
        with tracing.span("llm.attempt") as s:
            s.fail("invalid_output", retried=True)
    assert trace.spans[1].status == "error" and trace.spans[1].error == "invalid_output"
    assert trace.spans[1].meta == {"retried": True}


def test_spans_still_open_when_the_request_ends_are_incomplete_not_ok():
    trace = traced()
    with tracing.trace_scope(trace):
        trace.open("llm.inference", trace.spans[0].id, None, {})  # never closed (client went away)
    trace.finish(500)
    assert trace.spans[1].status == "incomplete"


def test_concurrent_tasks_get_their_own_parents():
    """asyncio.gather copies the context: each task's spans hang under the span that started it."""
    trace = traced()

    async def branch(name):
        with tracing.span(name):
            await asyncio.sleep(0)
            with tracing.span(f"{name}.child"):
                await asyncio.sleep(0)

    async def main():
        with tracing.trace_scope(trace):
            with tracing.span("search"):
                await asyncio.gather(branch("dense"), branch("bm25"))

    asyncio.run(main())
    by_name = {s.name: s for s in trace.spans}
    assert by_name["dense"].parent_id == by_name["bm25"].parent_id == by_name["search"].id
    assert by_name["dense.child"].parent_id == by_name["dense"].id
    assert by_name["bm25.child"].parent_id == by_name["bm25"].id


def test_a_trace_cannot_grow_without_bound():
    trace = traced()
    with tracing.trace_scope(trace):
        for _ in range(tracing.MAX_SPANS + 50):
            tracing.mark("loop")
    assert len(trace.spans) == tracing.MAX_SPANS


def test_record_since_start_covers_the_time_before_our_code_ran():
    clock = Clock()
    trace = traced(clock=clock)
    with tracing.trace_scope(trace):
        clock.t += 0.004
        tracing.record_since_start("request.validation", fields_provided=["topic"])
    s = trace.to_public()["spans"][1]
    assert s["start_ms"] == 0.0 and s["duration_ms"] == pytest.approx(4.0) and s["status"] == "ok"


# --- Sanitisation -------------------------------------------------------------------------------


@pytest.mark.parametrize("meta, expected", [
    ({"prompt_tokens": 120, "output_tokens": 40, "user_chars": 854}, {"prompt_tokens": 120, "output_tokens": 40,
                                                                       "user_chars": 854}),
    ({"topic": "gravity"}, {}),                       # one word, but the key names content: dropped
    ({"session_hash": "ab" * 32}, {}),                # looks like an id, but the key names a secret
    ({"token": "a" * 43}, {}),
    ({"answer": "Plants make food."}, {}),
    ({"question_chars": 27}, {"question_chars": 27}),   # numbers about content are fine
    ({"model": "llama3.1:latest"}, {"model": "llama3.1:latest"}),
    ({"note": "two words"}, {"note": tracing.REDACTED}),
    ({"note": "x" * 65}, {"note": tracing.REDACTED}),
    ({"target": "postgresql://explainify:hunter2@localhost:5433/db"}, {"target": tracing.REDACTED}),
    ({"nested": {"a": 1}}, {"nested": tracing.REDACTED}),
    ({"error_types": ["missing", "too short"]}, {"error_types": ["missing", tracing.REDACTED]}),
    ({"ratio": float("nan")}, {"ratio": None}),
    ({"Bad-Key": 1, "has space": 2}, {}),
])
def test_clean_meta(meta, expected):
    assert tracing.clean_meta(meta) == expected


def test_annotations_are_cleaned_when_recorded_not_only_when_served():
    trace = traced()
    with tracing.trace_scope(trace):
        with tracing.span("x") as s:
            s.annotate(note="a whole sentence about a private document", count=3)
    assert trace.spans[1].meta == {"note": tracing.REDACTED, "count": 3}


# --- The store ----------------------------------------------------------------------------------


def finished(store: tracing.TraceStore, session_hash: str | None = None) -> tracing.Trace:
    trace = traced(session_hash=session_hash)
    trace.finish(200)
    store.put(trace)
    return trace


def test_store_expires_traces_after_the_ttl():
    clock = Clock(0.0)
    store = tracing.TraceStore(max_traces=10, ttl_seconds=1800, clock=clock)
    trace = finished(store)
    clock.t = 1799.0
    assert store.get(trace.trace_id, None) is trace
    clock.t = 1801.0
    assert store.get(trace.trace_id, None) is None and len(store) == 0


def test_store_keeps_at_most_max_traces_dropping_the_oldest():
    store = tracing.TraceStore(max_traces=3, ttl_seconds=1800, clock=Clock(0.0))
    traces = [finished(store) for _ in range(5)]
    assert len(store) == 3
    assert [store.get(t.trace_id, None) is not None for t in traces] == [False, False, True, True, True]


def test_a_trace_bound_to_a_session_is_only_returned_to_that_session():
    store = tracing.TraceStore()
    trace = finished(store, session_hash="a" * 64)
    assert store.get(trace.trace_id, "a" * 64) is trace
    assert store.get(trace.trace_id, None) is None
    assert store.get(trace.trace_id, "b" * 64) is None


def test_an_unbound_trace_is_returned_by_id_alone():
    store = tracing.TraceStore()
    trace = finished(store)
    assert store.get(trace.trace_id, None) is trace and store.get(trace.trace_id, "c" * 64) is trace


@pytest.mark.parametrize("trace_id", ["", "nope", "A" * 32, "0" * 31, "../../etc/passwd", "0" * 33])
def test_malformed_ids_are_simply_not_found(trace_id):
    assert tracing.TraceStore().get(trace_id, None) is None


def test_trace_ids_are_random_128_bit_hex():
    ids = {traced().trace_id for _ in range(200)}
    assert len(ids) == 200 and all(tracing.TRACE_ID_PATTERN.fullmatch(i) for i in ids)
