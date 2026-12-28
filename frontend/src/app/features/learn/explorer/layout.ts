/**
 * Where each part of Explainify sits on the Explorer's canvas (world coordinates; the canvas
 * zooms and pans over this world). Requests flow left to right: the page, the front door, the
 * services that decide what to do, the searches, then the models. Memory sits above, checking
 * and measuring below. Positions are presentation only; everything drawn comes from the catalogue.
 */
export const NODE_W = 184;
export const NODE_H = 64;
export const WORLD = { width: 1760, height: 920 };

export const POSITIONS: Record<string, { x: number; y: number }> = {
  'angular-app': { x: 110, y: 340 },
  fastapi: { x: 330, y: 340 },
  mcp: { x: 330, y: 580 },
  observability: { x: 330, y: 820 },
  'learner-preferences': { x: 560, y: 100 },
  'conversation-memory': { x: 790, y: 100 },
  'explanation-service': { x: 560, y: 250 },
  'rag-answering': { x: 560, y: 450 },
  evaluation: { x: 560, y: 820 },
  prompts: { x: 790, y: 250 },
  langgraph: { x: 790, y: 450 },
  verification: { x: 790, y: 650 },
  'retrieval-service': { x: 1020, y: 450 },
  'hybrid-rrf': { x: 1020, y: 610 },
  reranker: { x: 1020, y: 770 },
  ollama: { x: 1250, y: 250 },
  'dense-retrieval': { x: 1250, y: 520 },
  bm25: { x: 1250, y: 690 },
  pgvector: { x: 1480, y: 450 },
  'local-models': { x: 1480, y: 650 },
  ingestion: { x: 1480, y: 830 },
  'lora-experiment': { x: 1480, y: 100 },
};

/**
 * Positions for every component: the hand-placed ones, and a free slot in a bottom row for any
 * component the layout doesn't know yet (so a new part of the map is never left undrawn).
 */
export function placeAll(ids: string[]): Map<string, { x: number; y: number }> {
  const out = new Map<string, { x: number; y: number }>();
  let spare = 0;
  for (const id of ids) {
    out.set(id, POSITIONS[id] ?? { x: 110 + (spare++ % 7) * 230, y: WORLD.height + 40 });
  }
  return out;
}

/** The point where the line from a node's centre towards (tx, ty) leaves its box. */
function boundary(c: { x: number; y: number }, tx: number, ty: number): { x: number; y: number } {
  const dx = tx - c.x;
  const dy = ty - c.y;
  if (!dx && !dy) return c;
  const sx = dx ? NODE_W / 2 / Math.abs(dx) : Infinity;
  const sy = dy ? NODE_H / 2 / Math.abs(dy) : Infinity;
  const s = Math.min(sx, sy);
  return { x: c.x + dx * s, y: c.y + dy * s };
}

/** A gentle curve from one node's edge to another's (an SVG path), ending where the arrow goes. */
export function edgePath(a: { x: number; y: number }, b: { x: number; y: number }): string {
  const p = boundary(a, b.x, b.y);
  const q = boundary(b, a.x, a.y);
  const horizontal = Math.abs(b.x - a.x) >= Math.abs(b.y - a.y);
  const k = 0.45;
  const c1 = horizontal ? { x: p.x + (q.x - p.x) * k, y: p.y } : { x: p.x, y: p.y + (q.y - p.y) * k };
  const c2 = horizontal ? { x: q.x - (q.x - p.x) * k, y: q.y } : { x: q.x, y: q.y - (q.y - p.y) * k };
  const r = (n: number) => Math.round(n * 10) / 10;
  return `M${r(p.x)},${r(p.y)} C${r(c1.x)},${r(c1.y)} ${r(c2.x)},${r(c2.y)} ${r(q.x)},${r(q.y)}`;
}
