import { Trace, TraceSpan } from '../../models/trace.model';
import {
  ASK_ABSTAIN,
  ASK_DENSE_ONLY,
  ASK_EMBEDDING_ERROR,
  ASK_RERANK_FALLBACK,
  ASK_RETRY,
  ASK_RETRY_THEN_ABSTAIN,
  ASK_SUPPORTED,
  EXPLAIN_RETRY,
} from './testing/trace-fixtures';
import {
  answerAttempts,
  first,
  graphRun,
  modelCalls,
  modelUses,
  overlap,
  ranking,
  retrievalView,
  spanTree,
  summary,
} from './trace-view';

const span = (over: Partial<TraceSpan>): TraceSpan => ({
  id: 's',
  parentId: 'root',
  name: 'x',
  status: 'ok',
  startedAt: '',
  startMs: 0,
  endMs: 0,
  durationMs: 0,
  meta: {},
  error: null,
  codeRef: null,
  ...over,
});

describe('trace view (pure functions over real recorded traces)', () => {
  it('builds the stage tree with every span exactly once, children in start order', () => {
    const roots = spanTree(ASK_SUPPORTED);
    expect(roots.map((r) => r.span.name)).toEqual(['request']);
    const seen: string[] = [];
    const walk = (nodes: typeof roots) =>
      nodes.forEach((n) => {
        seen.push(n.span.id);
        for (let i = 1; i < n.children.length; i++)
          expect(n.children[i].span.startMs).toBeGreaterThanOrEqual(n.children[i - 1].span.startMs);
        walk(n.children);
      });
    walk(roots);
    expect(seen.sort()).toEqual(ASK_SUPPORTED.spans.map((s) => s.id).sort());
  });

  it('reads the graph path from the node spans that ran', () => {
    const run = graphRun(ASK_SUPPORTED)!;
    expect(run.path).toEqual(['prepare', 'classify', 'retrieve', 'select_context', 'check_coverage', 'generate', 'verify', 'respond']);
    expect(run.path).toEqual(first(ASK_SUPPORTED, 'graph.run')!.meta['path']);
    expect(run.finished).toBe(true);
    expect([...run.edges]).toContain('__start__→prepare');
    expect([...run.edges]).toContain('respond→__end__');
    expect(run.repeated.size).toBe(0);
    expect(run.edges.has('generate→abstain')).toBe(false);
  });

  it('shows the retry loop as edges taken twice and nodes run twice', () => {
    const run = graphRun(ASK_RETRY)!;
    expect(run.runs['generate']).toBe(2);
    expect(run.runs['verify']).toBe(2);
    expect(run.edges.has('verify→generate')).toBe(true);
    expect(run.repeated.has('generate→verify')).toBe(true);
  });

  it('ends an abstention at abstain, and never adds nodes that did not run', () => {
    const run = graphRun(ASK_ABSTAIN)!;
    expect(run.path.at(-1)).toBe('abstain');
    expect(run.path).not.toContain('generate');
    expect(run.path).not.toContain('verify');
  });

  it('stops a failed run at the node that failed, without reaching __end__', () => {
    const run = graphRun(ASK_EMBEDDING_ERROR)!;
    expect(run.failedAt).toBe('retrieve');
    expect(run.finished).toBe(false);
    expect(run.path).toEqual(['prepare', 'classify', 'retrieve']);
    expect([...run.edges].some((e) => e.endsWith('__end__'))).toBe(false);
  });

  it('has no graph for traces without the workflow', () => {
    expect(graphRun(EXPLAIN_RETRY)).toBeNull();
  });

  it('puts dense and BM25 on separate lanes and measures their overlap from their own timings', () => {
    const view = retrievalView(ASK_SUPPORTED, first(ASK_SUPPORTED, 'retrieval')!);
    expect(view.lanes.map((l) => l.key)).toEqual(['embed', 'dense', 'bm25', 'fusion', 'rerank']);
    const dense = view.lanes.find((l) => l.key === 'dense')!.span;
    const bm25 = view.lanes.find((l) => l.key === 'bm25')!.span;
    expect(dense.parentId).toBe(bm25.parentId);
    expect(view.overlapMs).toBeCloseTo(Math.min(dense.endMs, bm25.endMs) - Math.max(dense.startMs, bm25.startMs), 6);
    expect(view.overlapMs!).toBeGreaterThan(0);
    expect(view.fallback).toBeUndefined();
  });

  it('has no BM25 lane and no overlap when only dense retrieval ran', () => {
    const view = retrievalView(ASK_DENSE_ONLY, first(ASK_DENSE_ONLY, 'retrieval')!);
    expect(view.lanes.map((l) => l.key)).toEqual(['embed', 'dense']); // embedding ran inside the dense search here
    expect(view.overlapMs).toBeNull();
  });

  it('records the reranker fallback', () => {
    const view = retrievalView(ASK_RERANK_FALLBACK, first(ASK_RERANK_FALLBACK, 'retrieval')!);
    expect(view.lanes.find((l) => l.key === 'rerank')!.span.status).toBe('error');
    expect(view.fallback?.meta['to_mode']).toBe('hybrid');
  });

  it('reads rankings exactly as recorded', () => {
    const dense = first(ASK_SUPPORTED, 'retrieval.dense')!;
    const rows = ranking(dense, 3);
    expect(rows.map((r) => r.chunkId)).toEqual((dense.meta['chunk_ids'] as number[]).slice(0, 3));
    expect(rows.map((r) => r.score)).toEqual((dense.meta['scores'] as number[]).slice(0, 3));
  });

  it('pairs each answer attempt with its verification and the decision after it', () => {
    const attempts = answerAttempts(ASK_RETRY);
    expect(attempts.length).toBe(2);
    expect(attempts.map((a) => a.verify?.meta['status'])).toEqual(['unsupported', 'supported']);
    expect(attempts[0].next?.meta['retry']).toBe(true);
    expect(attempts[1].next?.meta['to_node']).toBe('respond');

    const failed = answerAttempts(ASK_RETRY_THEN_ABSTAIN);
    expect(failed.at(-1)!.next?.meta['to_node']).toBe('abstain');
    expect(answerAttempts(ASK_ABSTAIN)).toEqual([]);
  });

  it('lists an LLM call’s failed and successful tries', () => {
    const [call] = modelCalls(EXPLAIN_RETRY);
    expect(call.attempts.map((a) => [a.status, a.error?.code ?? null])).toEqual([
      ['error', 'invalid_output'],
      ['ok', null],
    ]);
  });

  it('separates model loading from model use, from model spans only', () => {
    const trace: Trace = {
      ...ASK_SUPPORTED,
      spans: [
        span({ id: 'l', name: 'model.load', startMs: 1, endMs: 901, durationMs: 900, meta: { model: 'm', purpose: 'reranking', loaded_here: true } }),
        span({ id: 'p', name: 'model.predict', startMs: 901, endMs: 951, durationMs: 50, meta: { model: 'm', purpose: 'reranking', model_was_loaded: false } }),
        span({ id: 'q', name: 'model.predict', startMs: 960, endMs: 980, durationMs: 20, meta: { model: 'v', purpose: 'verification', model_was_loaded: true } }),
      ],
    };
    expect(modelUses(trace)).toEqual([
      { model: 'm', purpose: 'reranking', wasLoaded: false, loadMs: 900, loadedHere: true, useMs: 50, calls: 1 },
      { model: 'v', purpose: 'verification', wasLoaded: true, loadMs: null, loadedHere: null, useMs: 20, calls: 1 },
    ]);
    // The fake models in the test suite record no model spans: nothing is invented for them.
    expect(modelUses(ASK_SUPPORTED)).toEqual([]);
  });

  it('computes overlap as zero for stages that did not overlap', () => {
    expect(overlap(span({ startMs: 0, endMs: 5 }), span({ startMs: 6, endMs: 9 }))).toBe(0);
  });

  it('summarises only measured values', () => {
    const s = summary(ASK_ABSTAIN);
    expect(s.modelCalls).toBe(0);
    expect(s.promptTokens).toBeNull(); // no model call: no token count, not zero
    expect(summary(EXPLAIN_RETRY).modelCalls).toBe(2);
  });
});
