/**
 * Execution traces as GET /api/traces/{id} returns them (backend/app/schemas/traces.py).
 *
 * A trace is what actually ran for one request: every stage recorded while the backend worked,
 * with real timings, statuses and safe measurements. It never holds prompts, answers, topics,
 * document passages, preferences or tokens, so nothing here can show them.
 */

export type MetaValue = number | boolean | string | null | (number | boolean | string | null)[];

export interface TraceSpan {
  id: string;
  parentId: string | null;
  /** What ran, e.g. retrieval.dense, llm.inference, graph.verify. */
  name: string;
  status: 'ok' | 'error' | 'incomplete';
  startedAt: string;
  /** Milliseconds since the trace started. */
  startMs: number;
  endMs: number;
  durationMs: number;
  /** Measurements recorded by the code that ran this stage (snake_case keys). */
  meta: Record<string, MetaValue>;
  error: { code: string } | null;
  /** module:qualname of the code that ran. */
  codeRef: string | null;
}

export type TraceOperation = 'explain' | 'quiz' | 'ask' | 'search' | 'mcp_tool';

export interface Trace {
  traceId: string;
  requestId: string;
  operation: TraceOperation | string;
  startedAt: string;
  durationMs: number;
  outcome: { status: 'ok' | 'error'; httpStatus: number | null; errorCode: string | null };
  spans: TraceSpan[];
}

/** The answer workflow's structure, read from the compiled LangGraph graph. */
export interface WorkflowGraph {
  nodes: string[];
  edges: { source: string; target: string; conditional: boolean }[];
}

/** Response headers: see backend/app/core/tracing.py. */
export const TRACE_HEADER = 'X-Explainify-Trace';
export const TRACE_ID_HEADER = 'X-Explainify-Trace-Id';
export const TRACE_ID_PATTERN = /^[0-9a-f]{32}$/;
