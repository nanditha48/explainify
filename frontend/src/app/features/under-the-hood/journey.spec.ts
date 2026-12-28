import { Trace, TraceSpan } from '../../models/trace.model';
import { journey, ran } from './journey';
import { stationLabel } from './journey-text';
import { EVEN_STEP_MS, REAL_MAX_MS, REAL_MIN_MS, replayPlan, speedLabel, stationAt, stepAt } from './replay';
import {
  ASK_ABSTAIN,
  ASK_DENSE_ONLY,
  ASK_EMBEDDING_ERROR,
  ASK_RERANK_FALLBACK,
  ASK_RETRY,
  ASK_RETRY_THEN_ABSTAIN,
  ASK_SUPPORTED,
  EXPLAIN_LLM_DOWN,
  EXPLAIN_RETRY,
  QUIZ,
  SEARCH,
} from './testing/trace-fixtures';

const names = (t: Trace) => journey(t).stations.map((s) => s.name);
const RETRIEVAL = /^retrieval/;
const RAG_ONLY = ['retrieval.embed_query', 'retrieval.dense', 'retrieval.bm25', 'retrieval.fusion', 'retrieval.rerank',
  'context.selection', 'coverage.check', 'answer.generate', 'answer.verify', 'answer.abstain', 'answer.compose'];

describe('journey: only what ran', () => {
  it('an explanation shows its own stages and nothing from document answering', () => {
    expect(names(EXPLAIN_RETRY)).toEqual([
      'request.validation', 'style.selection', 'prompt.construction', 'model.selection',
      'llm.generate_structured', 'response.assembly',
    ]);
    for (const n of RAG_ONLY) expect(ran(journey(EXPLAIN_RETRY), n)).toBe(false);
  });

  it('a quiz has no style selection but shuffles its answers', () => {
    expect(names(QUIZ)).toEqual([
      'request.validation', 'prompt.construction', 'model.selection', 'llm.generate_structured',
      'quiz.shuffle', 'response.assembly',
    ]);
  });

  it('a document answer shows the RAG pipeline that ran, in order', () => {
    expect(names(ASK_SUPPORTED)).toEqual([
      'request.validation', 'graph.prepare', 'graph.classify', 'retrieval.embed_query', 'retrieval.dense',
      'retrieval.bm25', 'retrieval.fusion', 'retrieval.rerank', 'context.selection', 'coverage.check',
      'answer.generate', 'answer.verify', 'answer.compose',
    ]);
    expect(names(ASK_SUPPORTED)).not.toContain('answer.abstain');
    expect(names(ASK_SUPPORTED).filter((n) => n === 'answer.generate')).toHaveLength(1);
  });

  it('every station is a span of the trace, and every span is a station, inside one, or a container', () => {
    for (const t of [ASK_SUPPORTED, ASK_RETRY, ASK_ABSTAIN, EXPLAIN_RETRY, QUIZ, SEARCH, ASK_EMBEDDING_ERROR]) {
      const j = journey(t);
      const ids = new Set(t.spans.map((s) => s.id));
      for (const s of j.stations) expect(ids.has(s.id)).toBe(true);
      const covered = new Set([
        ...j.stations.flatMap((s) => [s.id, ...s.inner.map((i) => i.id)]),
        ...j.containers.map((c) => c.id),
      ]);
      expect([...ids].filter((id) => !covered.has(id))).toEqual([]);
    }
  });

  it('dense and BM25 search share a step only because their recorded intervals overlap', () => {
    const j = journey(ASK_SUPPORTED);
    const dense = j.stations.find((s) => s.name === 'retrieval.dense')!;
    const bm25 = j.stations.find((s) => s.name === 'retrieval.bm25')!;
    const step = j.steps.find((st) => st.stations.includes(dense))!;
    const overlap = dense.startMs < bm25.endMs && bm25.startMs < dense.endMs;
    expect(overlap).toBe(true);
    expect(step.stations.map((s) => s.name)).toEqual(['retrieval.dense', 'retrieval.bm25']);
    // Nothing else in the journey is grouped unless it overlapped.
    for (const st of j.steps.filter((x) => x.stations.length > 1))
      for (let i = 1; i < st.stations.length; i++) {
        const a = st.stations.slice(0, i);
        expect(a.some((p) => p.startMs < st.stations[i].endMs && st.stations[i].startMs < p.endMs)).toBe(true);
      }
  });

  it('dense-only retrieval has no BM25, fusion or reranking', () => {
    const n = names(ASK_DENSE_ONLY);
    expect(n).toContain('retrieval.dense');
    for (const absent of ['retrieval.bm25', 'retrieval.fusion', 'retrieval.rerank']) expect(n).not.toContain(absent);
    expect(journey(ASK_DENSE_ONLY).steps.every((s) => s.stations.length === 1)).toBe(true);
  });

  it('a verification failure shows the retry as a second generation, labelled by the real decision', () => {
    const j = journey(ASK_RETRY);
    const gens = j.stations.filter((s) => s.name === 'answer.generate');
    expect(gens.map((g) => g.run)).toEqual([1, 2]);
    const verifies = j.stations.filter((s) => s.name === 'answer.verify');
    expect(verifies.map((v) => v.tone)).toEqual(['attention', 'ok']);
    const retryStep = j.steps.find((s) => s.stations.includes(gens[1]))!;
    expect(retryStep.decisions.map((d) => [d.from, d.to])).toContainEqual(['verify', 'generate']);
    expect(names(ASK_RETRY)).not.toContain('answer.abstain');
  });

  it('abstention appears only when the workflow declined, and generation only when it ran', () => {
    expect(names(ASK_ABSTAIN)).toContain('answer.abstain');
    expect(names(ASK_ABSTAIN)).not.toContain('answer.generate');
    expect(names(ASK_ABSTAIN)).not.toContain('answer.verify');
    const both = names(ASK_RETRY_THEN_ABSTAIN);
    expect(both.filter((n) => n === 'answer.generate')).toHaveLength(2);
    expect(both[both.length - 1]).toBe('answer.abstain');
    expect(journey(ASK_RETRY_THEN_ABSTAIN).stations.at(-1)!.tone).toBe('attention');
  });

  it('a failed reranker is shown failed, followed by the recorded fallback', () => {
    const j = journey(ASK_RERANK_FALLBACK);
    const rerank = j.stations.find((s) => s.name === 'retrieval.rerank')!;
    expect(rerank.tone).toBe('error');
    expect(j.stations.find((s) => s.name === 'retrieval.fallback')?.tone).toBe('attention');
    expect(names(ASK_SUPPORTED)).not.toContain('retrieval.fallback');
  });

  it('LLM tries inside a call are its inner steps, with the unusable reply marked', () => {
    const call = journey(EXPLAIN_RETRY).stations.find((s) => s.name === 'llm.generate_structured')!;
    expect(call.tries.map((t) => t.status)).toEqual(['error', 'ok']);
    expect(call.tone).toBe('attention');
    expect(call.inner.map((s) => s.name)).toContain('response.parsing');
    const quizCall = journey(QUIZ).stations.find((s) => s.name === 'llm.generate_structured')!;
    expect(quizCall.tries).toHaveLength(1);
    expect(quizCall.tone).toBe('ok');
  });

  it('failures stop the journey where they happened', () => {
    const down = journey(EXPLAIN_LLM_DOWN);
    expect(down.stations.at(-1)!.name).toBe('llm.generate_structured');
    expect(down.stations.at(-1)!.tone).toBe('error');
    expect(names(EXPLAIN_LLM_DOWN)).not.toContain('response.assembly');
    const emb = journey(ASK_EMBEDDING_ERROR);
    expect(emb.stations.some((s) => s.tone === 'error')).toBe(true);
    expect(names(ASK_EMBEDDING_ERROR)).not.toContain('answer.generate');
  });

  it('a retrieval comparison labels each mode’s stations with the mode that ran them', () => {
    const j = journey(SEARCH);
    const groups = new Set(j.stations.filter((s) => RETRIEVAL.test(s.name)).map((s) => s.group));
    expect(groups.size).toBeGreaterThan(1);
    expect([...groups].every((g) => typeof g === 'string')).toBe(true);
  });

  it('a stage the journey doesn’t know is still a station, under its real name', () => {
    const extra: TraceSpan = {
      ...QUIZ.spans.find((s) => s.name === 'quiz.shuffle')!,
      id: 'zzzz',
      name: 'future.stage',
      meta: {},
    };
    const j = journey({ ...QUIZ, spans: [...QUIZ.spans, extra] });
    const s = j.stations.find((x) => x.name === 'future.stage')!;
    expect(s.kind).toBe('other');
  });

  it('shows a stage it has no description for under its real name, never dropped or renamed', () => {
    // Derived from a fixture: one extra span with a name the catalogue doesn't know.
    const root = QUIZ.spans.find((s) => s.parentId === null)!;
    const last = QUIZ.spans.reduce((a, b) => (b.endMs > a.endMs ? b : a));
    const odd: TraceSpan = { ...last, id: 'odd00000', parentId: root.id, name: 'cache.lookup_v2',
      startMs: last.endMs + 0.1, endMs: last.endMs + 0.3, durationMs: 0.2, meta: {}, codeRef: null };
    const j = journey({ ...QUIZ, spans: [...QUIZ.spans, odd] });
    const station = j.stations.find((s) => s.name === 'cache.lookup_v2')!;
    expect(station).toBeDefined();
    expect(station.kind).toBe('other');
    expect(stationLabel(station, 'beginner')).toBe('cache.lookup_v2');
    expect(stationLabel(station, 'technical')).toBe('cache.lookup_v2');
    expect(j.stations).toHaveLength(journey(QUIZ).stations.length + 1);
  });
});

describe('journey: browser stations', () => {
  it('appear only when the browser measured the round trip, with the time outside the server', () => {
    expect(journey(QUIZ).stations.some((s) => s.kind === 'browser')).toBe(false);
    const j = journey(QUIZ, { totalMs: QUIZ.durationMs + 40 });
    expect(j.stations[0].name).toBe('browser.sent');
    expect(j.stations.at(-1)!.name).toBe('browser.received');
    expect(j.outsideServerMs).toBeCloseTo(40);
  });

  it('are left out when the measurement can’t be right (shorter than the server’s own time)', () => {
    const j = journey(QUIZ, { totalMs: QUIZ.durationMs - 1 });
    expect(j.stations.some((s) => s.kind === 'browser')).toBe(false);
    expect(j.outsideServerMs).toBeNull();
  });
});

describe('replay', () => {
  it('real pace: one linear clock, stations light in the order they started', () => {
    const j = journey(ASK_SUPPORTED);
    const plan = replayPlan(j, 'real');
    expect(plan.durationMs).toBeGreaterThanOrEqual(REAL_MIN_MS);
    expect(plan.durationMs).toBeLessThanOrEqual(REAL_MAX_MS);
    const starts = j.stations.map((s) => plan.at.get(s.id)!.start);
    expect([...starts].sort((a, b) => a - b)).toEqual(starts);
    // Proportions are the recorded ones.
    const a = j.stations[1];
    const w = plan.at.get(a.id)!;
    expect((w.end - w.start) / plan.durationMs).toBeCloseTo((a.endMs - a.startMs) / ASK_SUPPORTED.durationMs, 6);
  });

  it('stations that overlapped are active together; sequential ones never are', () => {
    const j = journey(ASK_SUPPORTED);
    const plan = replayPlan(j, 'real');
    const dense = j.stations.find((s) => s.name === 'retrieval.dense')!;
    const bm25 = j.stations.find((s) => s.name === 'retrieval.bm25')!;
    const t = plan.at.get(bm25.id)!.start + 0.0001;
    expect(stationAt(plan, dense, t).state).toBe('active');
    expect(stationAt(plan, bm25, t).state).toBe('active');
    const ctx = j.stations.find((s) => s.name === 'context.selection')!;
    const gen = j.stations.find((s) => s.name === 'answer.generate')!;
    for (let x = 0; x <= plan.durationMs; x += plan.durationMs / 400)
      expect(stationAt(plan, ctx, x).state === 'active' && stationAt(plan, gen, x).state === 'active').toBe(false);
  });

  it('even pace: equal time per step, parallel stations keep their relative timing', () => {
    const j = journey(ASK_SUPPORTED);
    const plan = replayPlan(j, 'even');
    expect(plan.durationMs).toBe(j.steps.length * EVEN_STEP_MS);
    plan.steps.forEach((s, i) => expect(s.start).toBe(i * EVEN_STEP_MS));
    const dense = j.stations.find((s) => s.name === 'retrieval.dense')!;
    const bm25 = j.stations.find((s) => s.name === 'retrieval.bm25')!;
    expect(plan.at.get(dense.id)!.start).toBeLessThan(plan.at.get(bm25.id)!.start);
    expect(speedLabel(plan)).toContain('Even pace');
  });

  it('says how much faster or slower than real time it is', () => {
    const fast = replayPlan(journey({ ...QUIZ, durationMs: 45_000 }), 'real');
    expect(speedLabel(fast)).toBe('5.0× faster than real time');
    const slow = replayPlan(journey(QUIZ), 'real');
    expect(speedLabel(slow)).toMatch(/slower than real time/);
  });

  it('knows which step it is in', () => {
    const plan = replayPlan(journey(QUIZ), 'even');
    expect(stepAt(plan, -1)).toBe(-1);
    expect(stepAt(plan, 0)).toBe(0);
    expect(stepAt(plan, plan.durationMs)).toBe(plan.steps.length - 1);
  });
});
