import { MetaValue, Trace, TraceSpan } from '../../models/trace.model';

/**
 * Pure functions that read a trace for Under the Hood. Each one only REARRANGES what the trace
 * recorded: nothing is estimated, filled in or made up. When a stage did not run, it is not in
 * the trace, and nothing here adds it.
 */

export interface SpanNode {
  span: TraceSpan;
  depth: number;
  children: SpanNode[];
}

/** The stages as a tree, children in the order they started. */
export function spanTree(trace: Trace): SpanNode[] {
  const nodes = new Map<string, SpanNode>();
  for (const span of trace.spans) nodes.set(span.id, { span, depth: 0, children: [] });
  const roots: SpanNode[] = [];
  for (const span of trace.spans) {
    const node = nodes.get(span.id)!;
    const parent = span.parentId ? nodes.get(span.parentId) : undefined;
    if (parent) parent.children.push(node);
    else roots.push(node);
  }
  const setDepth = (list: SpanNode[], depth: number) => {
    list.sort((a, b) => a.span.startMs - b.span.startMs);
    for (const n of list) {
      n.depth = depth;
      setDepth(n.children, depth + 1);
    }
  };
  setDepth(roots, 0);
  return roots;
}

export function byName(trace: Trace, name: string): TraceSpan[] {
  return trace.spans.filter((s) => s.name === name);
}

export function first(trace: Trace, name: string): TraceSpan | undefined {
  return trace.spans.find((s) => s.name === name);
}

/** Every span inside `span` (any depth). */
export function descendants(trace: Trace, span: TraceSpan): TraceSpan[] {
  const inside = new Set([span.id]);
  const out: TraceSpan[] = [];
  for (const s of trace.spans) {
    if (s.parentId && inside.has(s.parentId)) {
      inside.add(s.id);
      out.push(s);
    }
  }
  return out;
}

export function num(meta: Record<string, MetaValue>, key: string): number | null {
  const v = meta[key];
  return typeof v === 'number' ? v : null;
}

export function str(meta: Record<string, MetaValue>, key: string): string | null {
  const v = meta[key];
  return typeof v === 'string' ? v : null;
}

export function list<T extends MetaValue>(meta: Record<string, MetaValue>, key: string): T[] {
  const v = meta[key];
  return Array.isArray(v) ? (v as T[]) : [];
}

// --- The LangGraph path ------------------------------------------------------------------------

const NODE_PREFIX = 'graph.';
const NOT_NODES = new Set(['graph.run', 'graph.route']);

export interface GraphRun {
  /** The nodes that ran, in order (a node that ran twice appears twice). */
  path: string[];
  /** How many times each node ran. */
  runs: Record<string, number>;
  /** Edges taken, as "source→target", from __start__ to __end__ (or to where it stopped). */
  edges: Set<string>;
  /** Edges taken more than once (the retry loop). */
  repeated: Set<string>;
  /** The node that failed, if the workflow stopped with an error. */
  failedAt: string | null;
  /** True when the run reached __end__. */
  finished: boolean;
}

/** The path the graph actually took, from the node spans (graph.<node>) in the order they ran. */
export function graphRun(trace: Trace): GraphRun | null {
  const nodes = trace.spans
    .filter((s) => s.name.startsWith(NODE_PREFIX) && !NOT_NODES.has(s.name))
    .sort((a, b) => a.startMs - b.startMs);
  if (!nodes.length) return null;
  const path = nodes.map((s) => s.name.slice(NODE_PREFIX.length));
  const failed = nodes.find((s) => s.status === 'error');
  const run = first(trace, 'graph.run');
  const finished = !failed && run?.status === 'ok';
  const hops = ['__start__', ...path, ...(finished ? ['__end__'] : [])];
  const edges = new Set<string>();
  const repeated = new Set<string>();
  for (let i = 0; i + 1 < hops.length; i++) {
    const edge = `${hops[i]}→${hops[i + 1]}`;
    if (edges.has(edge)) repeated.add(edge);
    edges.add(edge);
  }
  const runs: Record<string, number> = {};
  for (const n of path) runs[n] = (runs[n] ?? 0) + 1;
  return {
    path,
    runs,
    edges,
    repeated,
    failedAt: failed ? failed.name.slice(NODE_PREFIX.length) : null,
    finished,
  };
}

/** The routing decisions (graph.route marks), in order. */
export function routes(trace: Trace): TraceSpan[] {
  return byName(trace, 'graph.route').sort((a, b) => a.startMs - b.startMs);
}

// --- Parallel retrieval --------------------------------------------------------------------------

export interface Lane {
  key: 'embed' | 'dense' | 'bm25' | 'fusion' | 'rerank' | 'similarity';
  span: TraceSpan;
  /** model.load / model.predict / model.encode inside this stage. */
  model: TraceSpan[];
}

export interface RetrievalView {
  span: TraceSpan;
  lanes: Lane[];
  /** Milliseconds both searches were running at once (0 if they didn't overlap or one is missing). */
  overlapMs: number | null;
  fallback: TraceSpan | undefined;
}

const LANES: [Lane['key'], string][] = [
  ['embed', 'retrieval.embed_query'],
  ['dense', 'retrieval.dense'],
  ['bm25', 'retrieval.bm25'],
  ['fusion', 'retrieval.fusion'],
  ['rerank', 'retrieval.rerank'],
  ['similarity', 'retrieval.similarity_lookup'],
];

/** One retrieval run's stages, as lanes on its own time axis. */
export function retrievalView(trace: Trace, span: TraceSpan): RetrievalView {
  const inside = descendants(trace, span);
  const lanes: Lane[] = [];
  for (const [key, name] of LANES) {
    for (const s of inside.filter((x) => x.name === name)) {
      const model = descendants(trace, s).filter((x) => x.name.startsWith('model.'));
      lanes.push({ key, span: s, model });
    }
  }
  const dense = lanes.find((l) => l.key === 'dense')?.span;
  const bm25 = lanes.find((l) => l.key === 'bm25')?.span;
  return {
    span,
    lanes,
    overlapMs: dense && bm25 ? overlap(dense, bm25) : null,
    fallback: inside.find((s) => s.name === 'retrieval.fallback'),
  };
}

export function overlap(a: TraceSpan, b: TraceSpan): number {
  return Math.max(0, Math.min(a.endMs, b.endMs) - Math.max(a.startMs, b.startMs));
}

export interface Ranked {
  chunkId: number;
  score: number | null;
}

/** A stage's ranking, as it recorded it: chunk ids with that method's scores. */
export function ranking(span: TraceSpan, limit = 5): Ranked[] {
  const ids = list<number>(span.meta, 'chunk_ids');
  const scores = list<number>(span.meta, 'scores');
  return ids.slice(0, limit).map((chunkId, i) => ({ chunkId, score: scores[i] ?? null }));
}

// --- Attempts, retries and abstention ---------------------------------------------------------------

export interface AnswerAttempt {
  n: number;
  generate: TraceSpan;
  verify: TraceSpan | undefined;
  /** The routing decision made after this attempt (retry, respond or abstain), if it was recorded. */
  next: TraceSpan | undefined;
}

/** Each generate → verify round of a document answer, in order. */
export function answerAttempts(trace: Trace): AnswerAttempt[] {
  const generations = byName(trace, 'answer.generate').sort((a, b) => a.startMs - b.startMs);
  const verifications = byName(trace, 'answer.verify').sort((a, b) => a.startMs - b.startMs);
  const decisions = routes(trace);
  return generations.map((generate, i) => {
    const until = generations[i + 1]?.startMs ?? Infinity;
    const verify = verifications.find((v) => v.startMs >= generate.endMs && v.startMs < until);
    const after = verify ?? generate;
    const from = verify ? 'verify' : 'generate';
    const next = decisions.find((d) => d.startMs >= after.endMs && d.meta['from_node'] === from);
    return { n: i + 1, generate, verify, next };
  });
}

export interface ModelCall {
  call: TraceSpan;
  attempts: TraceSpan[];
}

/** Each structured LLM call with its attempts (an attempt fails when the reply was unusable). */
export function modelCalls(trace: Trace): ModelCall[] {
  return byName(trace, 'llm.generate_structured').map((call) => ({
    call,
    attempts: trace.spans
      .filter((s) => s.name === 'llm.attempt' && s.parentId === call.id)
      .sort((a, b) => a.startMs - b.startMs),
  }));
}

// --- Models: loaded already, or loaded during this request ------------------------------------------

export interface ModelUse {
  model: string;
  purpose: string;
  /** true: in memory before this request used it; false: loaded (or waited for) during it; null: not reported. */
  wasLoaded: boolean | null;
  /** Time spent in model.load for this request (loading, or waiting for another request's load). */
  loadMs: number | null;
  /** Whether this request did the loading itself (false: it waited for another request). */
  loadedHere: boolean | null;
  /** Time spent scoring or encoding (model.predict / model.encode). */
  useMs: number;
  calls: number;
}

/** The local models a request used, from model.load / model.predict / model.encode spans only. */
export function modelUses(trace: Trace): ModelUse[] {
  const uses = new Map<string, ModelUse>();
  const get = (s: TraceSpan): ModelUse => {
    const model = str(s.meta, 'model') ?? 'unknown';
    const purpose = str(s.meta, 'purpose') ?? '';
    const key = `${purpose}|${model}`;
    if (!uses.has(key))
      uses.set(key, { model, purpose, wasLoaded: null, loadMs: null, loadedHere: null, useMs: 0, calls: 0 });
    return uses.get(key)!;
  };
  for (const s of [...trace.spans].sort((a, b) => a.startMs - b.startMs)) {
    if (s.name === 'model.load') {
      const use = get(s);
      use.loadMs = (use.loadMs ?? 0) + s.durationMs;
      const here = s.meta['loaded_here'];
      if (typeof here === 'boolean') use.loadedHere = here;
    } else if (s.name === 'model.predict' || s.name === 'model.encode') {
      const use = get(s);
      if (use.calls === 0 && typeof s.meta['model_was_loaded'] === 'boolean')
        use.wasLoaded = s.meta['model_was_loaded'] as boolean;
      use.useMs += s.durationMs;
      use.calls += 1;
    }
  }
  return [...uses.values()];
}

/** What Ollama itself reported for one generation (all values are Ollama's own measurements). */
export interface OllamaTiming {
  span: TraceSpan;
  loadMs: number | null;
  promptEvalMs: number | null;
  evalMs: number | null;
  totalMs: number | null;
  promptTokens: number | null;
  outputTokens: number | null;
  tokensPerSecond: number | null;
}

export function ollamaTimings(trace: Trace): OllamaTiming[] {
  return byName(trace, 'llm.inference').map((span) => ({
    span,
    loadMs: num(span.meta, 'load_ms'),
    promptEvalMs: num(span.meta, 'prompt_eval_ms'),
    evalMs: num(span.meta, 'eval_ms'),
    totalMs: num(span.meta, 'ollama_total_ms'),
    promptTokens: num(span.meta, 'prompt_tokens'),
    outputTokens: num(span.meta, 'output_tokens'),
    tokensPerSecond: num(span.meta, 'tokens_per_second'),
  }));
}

/** Totals for the summary strip: only what the trace measured. */
export function summary(trace: Trace) {
  const inference = ollamaTimings(trace);
  const sum = (xs: (number | null)[]) =>
    xs.some((x) => x !== null) ? xs.reduce<number>((a, x) => a + (x ?? 0), 0) : null;
  return {
    stages: trace.spans.length,
    modelCalls: inference.length,
    promptTokens: sum(inference.map((i) => i.promptTokens)),
    outputTokens: sum(inference.map((i) => i.outputTokens)),
    failedStages: trace.spans.filter((s) => s.status === 'error').length,
  };
}
