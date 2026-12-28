/**
 * Where each part of Explainify sits on the Explorer's canvas (world coordinates; the canvas zooms
 * and pans over this world). Requests flow left to right through labelled columns: where you ask,
 * the front door (with memory), the services that decide and write, the model and the workflow,
 * the searches, then storage and the small helper models. Cross-cutting parts (tracing, evaluation,
 * the training experiment) sit in a small strip of their own.
 *
 * Positions and sizes are presentation only: which parts exist and every arrow between them come
 * from the catalogue (an unknown part is still drawn, in a spare slot).
 */

export type NodeSize = 'hero' | 'normal' | 'small';

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
  size: NodeSize;
}

export const SIZES: Record<NodeSize, { w: number; h: number }> = {
  hero: { w: 228, h: 88 },
  normal: { w: 204, h: 72 },
  small: { w: 184, h: 58 },
};

/** Kept for callers that need one representative size. */
export const NODE_W = SIZES.normal.w;
export const NODE_H = SIZES.normal.h;

const COL0 = 110;
const COL_PITCH = 258;
const ROW0 = 118;
const ROW_PITCH = 116;
const col = (c: number) => COL0 + c * COL_PITCH;
const row = (r: number) => ROW0 + r * ROW_PITCH;

/** The grid cell and size of each known part. */
export const GRID: Record<string, { c: number; r: number; size?: NodeSize }> = {
  'angular-app': { c: 0, r: 2 },
  mcp: { c: 0, r: 4 },
  'conversation-memory': { c: 1, r: 0 },
  'learner-preferences': { c: 1, r: 1 },
  fastapi: { c: 1, r: 2 },
  'explanation-service': { c: 2, r: 0, size: 'hero' },
  prompts: { c: 2, r: 1 },
  'rag-answering': { c: 2, r: 2, size: 'hero' },
  verification: { c: 2, r: 3 },
  ollama: { c: 3, r: 1, size: 'hero' },
  langgraph: { c: 3, r: 2 },
  'retrieval-service': { c: 4, r: 2, size: 'hero' },
  reranker: { c: 4, r: 4 },
  'dense-retrieval': { c: 5, r: 1 },
  'hybrid-rrf': { c: 5, r: 2 },
  bm25: { c: 5, r: 3 },
  pgvector: { c: 6, r: 1 },
  ingestion: { c: 6, r: 2 },
  'local-models': { c: 6, r: 3 },
  observability: { c: 1, r: 4, size: 'small' },
  evaluation: { c: 2, r: 4, size: 'small' },
  'lora-experiment': { c: 3, r: 4, size: 'small' },
};

export const POSITIONS: Record<string, { x: number; y: number }> = Object.fromEntries(
  Object.entries(GRID).map(([id, g]) => [id, { x: col(g.c), y: row(g.r) }]),
);

/** Column headings: what the parts in each column have in common. */
export const COLUMNS: { x: number; beginner: string; technical: string }[] = [
  { x: col(0), beginner: 'Where you ask', technical: 'Clients' },
  { x: col(1), beginner: 'Front door & memory', technical: 'API & memory' },
  { x: col(2), beginner: 'Deciding & writing', technical: 'Orchestration' },
  { x: col(3), beginner: 'Thinking', technical: 'LLM & workflow' },
  { x: (col(4) + col(5)) / 2, beginner: 'Finding information', technical: 'Retrieval' },
  { x: col(6), beginner: 'Library & helpers', technical: 'Storage & local models' },
];
export const COLUMN_LABEL_Y = 40;

/** A group drawn behind some parts, labelled (the cross-cutting strip). */
export const GROUPS: { ids: string[]; beginner: string; technical: string }[] = [
  { ids: ['observability', 'evaluation', 'lora-experiment'], beginner: 'Watching & improving', technical: 'Observability & evaluation' },
];

/**
 * Boxes for every component: the laid-out ones, and a spare slot in a row below the map for any
 * component the layout doesn't know yet (so a new part of the map is never left undrawn).
 */
export function placeAll(ids: string[]): Map<string, Box> {
  const out = new Map<string, Box>();
  let spare = 0;
  for (const id of ids) {
    const g = GRID[id];
    const size: NodeSize = g?.size ?? 'normal';
    const p = g ? { x: col(g.c), y: row(g.r) } : { x: col(spare++ % 7), y: row(5) + 20 };
    out.set(id, { ...p, ...SIZES[size], size });
  }
  return out;
}

/** The smallest rectangle around some boxes, with a margin. */
export function bounds(boxes: Box[], margin = 0): { x: number; y: number; w: number; h: number } {
  if (!boxes.length) return { x: 0, y: 0, w: 1, h: 1 };
  const x0 = Math.min(...boxes.map((b) => b.x - b.w / 2)) - margin;
  const x1 = Math.max(...boxes.map((b) => b.x + b.w / 2)) + margin;
  const y0 = Math.min(...boxes.map((b) => b.y - b.h / 2)) - margin;
  const y1 = Math.max(...boxes.map((b) => b.y + b.h / 2)) + margin;
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

/**
 * An arrow from one box to another (an SVG path). Between columns it leaves the side of the source
 * and enters the side of the target, so it travels through the gap between columns rather than
 * across other parts; within a column it leaves the top or bottom. `offset` shifts it sideways, so
 * the two arrows of a two-way pair sit next to each other instead of on top of each other.
 */
export function edgePath(a: Box | { x: number; y: number }, b: Box | { x: number; y: number }, offset = 0): string {
  const A = asBox(a);
  const B = asBox(b);
  const r = (n: number) => Math.round(n * 10) / 10;
  if (Math.abs(B.x - A.x) < 40) {
    const down = B.y > A.y ? 1 : -1;
    const p = { x: A.x + offset, y: A.y + (down * A.h) / 2 };
    const q = { x: B.x + offset, y: B.y - (down * B.h) / 2 };
    const k = Math.max(Math.abs(q.y - p.y) * 0.5, 16);
    return `M${r(p.x)},${r(p.y)} C${r(p.x)},${r(p.y + down * k)} ${r(q.x)},${r(q.y - down * k)} ${r(q.x)},${r(q.y)}`;
  }
  const dir = B.x > A.x ? 1 : -1;
  const p = { x: A.x + (dir * A.w) / 2, y: A.y + offset };
  const q = { x: B.x - (dir * B.w) / 2, y: B.y + offset };
  const k = Math.max(Math.abs(q.x - p.x) * 0.5, 28);
  return `M${r(p.x)},${r(p.y)} C${r(p.x + dir * k)},${r(p.y)} ${r(q.x - dir * k)},${r(q.y)} ${r(q.x)},${r(q.y)}`;
}

function asBox(b: Box | { x: number; y: number }): Box {
  return 'w' in b ? b : { ...b, ...SIZES.normal, size: 'normal' };
}
