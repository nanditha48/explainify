import { Trace, TraceSpan } from '../../models/trace.model';
import { descendants, str } from './trace-view';

/**
 * A request's journey: the stages that actually ran, in the order and with the parallelism they
 * actually had, as stations on a line. Built only from the trace: a station exists only when its
 * span exists, and nothing is estimated or filled in.
 *
 * Which spans become stations:
 *   - Containers are walked through, not shown as stations: the request root, the answer
 *     workflow, graph.run, a retrieval run, and the LangGraph node spans (graph.<node>).
 *   - Every other span directly under containers is a station: request.validation, prompt
 *     construction, the model call, retrieval.dense, answer.verify, … A span the code doesn't
 *     know about is a station too, shown under its real name.
 *   - A LangGraph node with nothing inside it (classify, for example) is a station itself.
 *   - Spans inside a station are its inner steps (prompt construction and the LLM tries inside
 *     answer generation, the model.* spans inside reranking). They appear in its details, not on
 *     the line.
 *   - graph.route marks are the workflow's decisions: they label the line between stations.
 *
 * Parallel stations are stations whose real time intervals overlap (dense and BM25 search run
 * concurrently). Stations that ran one after the other never overlap, so they are never grouped.
 */

export type StationKind =
  | 'browser'
  | 'api'
  | 'service'
  | 'memory'
  | 'prompt'
  | 'model'
  | 'retrieval'
  | 'context'
  | 'verify'
  | 'answer'
  | 'tool'
  | 'other';

export type StationTone = 'ok' | 'attention' | 'error';

export interface Station {
  /** The span's id, or 'browser.sent' / 'browser.received' for the two browser stations. */
  id: string;
  /** The span this station is (null for browser stations). */
  span: TraceSpan | null;
  /** The span name, e.g. retrieval.dense ('browser.sent' for the browser stations). */
  name: string;
  kind: StationKind;
  tone: StationTone;
  /** Real start and end, in ms since the trace started (browser stations: 0 and the trace end). */
  startMs: number;
  endMs: number;
  /** 1 the first time a stage of this name ran in this request, 2 the second time (a retry), … */
  run: number;
  /** The LLM tries inside this station (llm.attempt spans), in order; empty if there were none. */
  tries: TraceSpan[];
  /** Every span inside this station, in start order. */
  inner: TraceSpan[];
  /** A label for the group the station belongs to, when one request ran several (search modes). */
  group: string | null;
}

export interface Decision {
  /** The graph.route mark that made it. */
  span: TraceSpan;
  from: string;
  to: string;
  retry: boolean;
  abstainReason: string | null;
}

export interface Step {
  /** One station, or several that ran at the same time. */
  stations: Station[];
  /** The workflow decision(s) recorded between the previous step and this one. */
  decisions: Decision[];
  startMs: number;
  endMs: number;
}

export interface BrowserTiming {
  /** From the moment the browser sent the request to the moment the response arrived. */
  totalMs: number;
}

export interface Journey {
  trace: Trace;
  steps: Step[];
  /** Every station, in order (the browser stations first and last, when measured). */
  stations: Station[];
  /** Time measured by the browser that the server didn't see (network, proxy, browser), or null. */
  outsideServerMs: number | null;
  /** Spans that are neither stations nor inside one (containers, decisions): for completeness checks. */
  containers: TraceSpan[];
}

const CONTAINERS = new Set(['request', 'answer.workflow', 'graph.run', 'retrieval', 'mcp.tool_call']);
const DECISION = 'graph.route';

const KIND: [RegExp, StationKind][] = [
  [/^request\.validation$/, 'api'],
  [/^(memory\.|follow_up\.resolve$)/, 'memory'],
  [/^prompt\.construction$/, 'prompt'],
  [/^(llm\.|answer\.generate$|rewrite$)/, 'model'],
  [/^retrieval\./, 'retrieval'],
  [/^(context\.selection$|coverage\.check$)/, 'context'],
  [/^answer\.verify$/, 'verify'],
  [/^(answer\.(compose|abstain)$|response\.assembly$)/, 'answer'],
  [/^(style\.selection|model\.selection|quiz\.shuffle)$/, 'service'],
  [/^graph\./, 'service'],
  [/^mcp\./, 'tool'],
];

export function stationKind(name: string): StationKind {
  return KIND.find(([pattern]) => pattern.test(name))?.[1] ?? 'other';
}

function isContainer(span: TraceSpan, trace: Trace): boolean {
  if (span.parentId === null || CONTAINERS.has(span.name)) return true;
  // A LangGraph node is a container when something ran inside it; otherwise it is a station.
  if (span.name.startsWith('graph.') && span.name !== DECISION && span.name !== 'graph.run')
    return trace.spans.some((s) => s.parentId === span.id && s.name !== DECISION);
  return false;
}

/** The overlap of two real time intervals, in ms (0 if they don't overlap). */
function overlaps(a: { startMs: number; endMs: number }, b: { startMs: number; endMs: number }): boolean {
  return a.startMs < b.endMs && b.startMs < a.endMs;
}

function tone(span: TraceSpan, tries: TraceSpan[]): StationTone {
  if (span.status === 'error') return 'error';
  const status = str(span.meta, 'status');
  if (span.name === 'answer.verify' && status !== null && status !== 'supported') return 'attention';
  if (span.name === 'answer.abstain' || span.name === 'retrieval.fallback') return 'attention';
  if (tries.some((t) => t.status === 'error')) return 'attention';
  return 'ok';
}

export function journey(trace: Trace, browser: BrowserTiming | null = null): Journey {
  const byId = new Map(trace.spans.map((s) => [s.id, s]));
  const containers: TraceSpan[] = [];
  const picked: TraceSpan[] = [];
  for (const span of trace.spans) {
    if (span.name === DECISION) {
      containers.push(span);
      continue;
    }
    if (isContainer(span, trace)) {
      containers.push(span);
      continue;
    }
    // A station when every ancestor is a container; otherwise it is inside a station.
    let parent = span.parentId ? byId.get(span.parentId) : undefined;
    let underContainersOnly = true;
    while (parent) {
      if (!isContainer(parent, trace)) {
        underContainersOnly = false;
        break;
      }
      parent = parent.parentId ? byId.get(parent.parentId) : undefined;
    }
    if (underContainersOnly) picked.push(span);
  }

  const retrievalRuns = trace.spans.filter((s) => s.name === 'retrieval');
  const groupOf = (span: TraceSpan): string | null => {
    if (retrievalRuns.length < 2) return null;
    let p = span.parentId ? byId.get(span.parentId) : undefined;
    while (p && p.name !== 'retrieval') p = p.parentId ? byId.get(p.parentId) : undefined;
    return p ? (str(p.meta, 'requested_mode') ?? null) : null;
  };

  const seen = new Map<string, number>();
  const stations: Station[] = picked
    .sort((a, b) => a.startMs - b.startMs || trace.spans.indexOf(a) - trace.spans.indexOf(b))
    .map((span) => {
      const inner = descendants(trace, span).sort((a, b) => a.startMs - b.startMs);
      const tries = inner.filter((s) => s.name === 'llm.attempt');
      const run = (seen.get(span.name) ?? 0) + 1;
      seen.set(span.name, run);
      return {
        id: span.id,
        span,
        name: span.name,
        kind: stationKind(span.name),
        tone: tone(span, tries),
        startMs: span.startMs,
        endMs: span.endMs,
        run,
        tries,
        inner,
        group: groupOf(span),
      };
    });

  // Steps: consecutive stations whose real intervals overlap run at the same time.
  const steps: Step[] = [];
  for (const station of stations) {
    const last = steps[steps.length - 1];
    if (last && last.stations.some((s) => overlaps(s, station))) {
      last.stations.push(station);
      last.endMs = Math.max(last.endMs, station.endMs);
    } else {
      steps.push({ stations: [station], decisions: [], startMs: station.startMs, endMs: station.endMs });
    }
  }

  // Decisions: each graph.route mark labels the line into the first step that started at or after it.
  const decisions = trace.spans
    .filter((s) => s.name === DECISION)
    .sort((a, b) => a.startMs - b.startMs)
    .map(
      (span): Decision => ({
        span,
        from: str(span.meta, 'from_node') ?? '',
        to: str(span.meta, 'to_node') ?? '',
        retry: span.meta['retry'] === true,
        abstainReason: str(span.meta, 'abstain_reason'),
      }),
    );
  for (const d of decisions) {
    const into = steps.find((s) => s.startMs >= d.span.startMs);
    if (into) into.decisions.push(d);
  }

  // The browser's own measurement brackets the server's work; how it splits before/after is unknown.
  let outsideServerMs: number | null = null;
  if (browser && Number.isFinite(browser.totalMs) && browser.totalMs >= trace.durationMs) {
    outsideServerMs = browser.totalMs - trace.durationMs;
    const sent: Station = browserStation('browser.sent', 0);
    const received: Station = browserStation('browser.received', trace.durationMs);
    steps.unshift({ stations: [sent], decisions: [], startMs: 0, endMs: 0 });
    steps.push({ stations: [received], decisions: [], startMs: trace.durationMs, endMs: trace.durationMs });
    stations.unshift(sent);
    stations.push(received);
  }

  return { trace, steps, stations, outsideServerMs, containers };
}

function browserStation(name: 'browser.sent' | 'browser.received', at: number): Station {
  return {
    id: name,
    span: null,
    name,
    kind: 'browser',
    tone: 'ok',
    startMs: at,
    endMs: at,
    run: 1,
    tries: [],
    inner: [],
    group: null,
  };
}

/** Whether any station of this journey is one of these stages (e.g. to check what ran). */
export function ran(j: Journey, name: string): boolean {
  return j.stations.some((s) => s.name === name || s.inner.some((i) => i.name === name));
}
