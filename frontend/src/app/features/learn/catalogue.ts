import { Injectable, signal } from '@angular/core';
import { Trace } from '../../models/trace.model';
import { CodeEntry, ConceptContent, SystemComponent, SystemMap } from './catalogue.model';
import { CODE_ENTRIES, CONCEPTS, loadSystemMap } from './content';

/**
 * The generated code catalogue and system map. Everything is bundled with the app at build time
 * from ./content: there is no endpoint that reads source files, so only the catalogued snippets
 * can ever be shown.
 */
@Injectable({ providedIn: 'root' })
export class Catalogue {
  /** The system map, once loaded (null until then, or if it failed to load). */
  readonly map = signal<SystemMap | null>(null);
  private loading: Promise<SystemMap> | null = null;

  loadMap(): Promise<SystemMap> {
    this.loading ??= loadSystemMap().then((m) => {
      this.map.set(m);
      return m;
    });
    return this.loading;
  }

  /** A code entry by id, or null when the catalogue has no such entry. */
  entry(id: string): Promise<CodeEntry | null> {
    const load = Object.hasOwn(CODE_ENTRIES, id) ? CODE_ENTRIES[id] : undefined;
    return load ? load() : Promise.resolve(null);
  }

  concept(id: string): Promise<ConceptContent | null> {
    const load = Object.hasOwn(CONCEPTS, id) ? CONCEPTS[id] : undefined;
    return load ? load() : Promise.resolve(null);
  }
}

/**
 * Whether a component ran in a trace. A component "ran" only when the trace holds at least one
 * span the component records (component.spanNames ∩ trace span names ≠ ∅); nothing is inferred
 * from the static map.
 *   ran        – the trace contains one of its spans
 *   not_run    – it records spans, and none of them is in this trace
 *   not_traced – it records no spans, so a trace can't say whether it was involved
 */
export type ComponentState = 'ran' | 'not_run' | 'not_traced';

export interface ComponentRun {
  state: ComponentState;
  /** Its span names found in the trace, with how many times each was recorded and for how long. */
  spans: { name: string; count: number; totalMs: number; failed: number }[];
}

export function componentRun(component: SystemComponent, trace: Trace): ComponentRun {
  if (!component.spanNames.length) return { state: 'not_traced', spans: [] };
  const mine = new Set(component.spanNames);
  const byName = new Map<string, { name: string; count: number; totalMs: number; failed: number }>();
  for (const span of trace.spans) {
    if (!mine.has(span.name)) continue;
    const row = byName.get(span.name) ?? { name: span.name, count: 0, totalMs: 0, failed: 0 };
    row.count += 1;
    row.totalMs += span.durationMs;
    if (span.status === 'error') row.failed += 1;
    byName.set(span.name, row);
  }
  const spans = component.spanNames.filter((n) => byName.has(n)).map((n) => byName.get(n)!);
  return { state: spans.length ? 'ran' : 'not_run', spans };
}

/**
 * Span names in the trace that no component of the map records: shown as they are, so a trace
 * from newer code (or a span the map doesn't know) is never silently dropped or guessed at.
 */
export function unmatchedSpans(map: SystemMap, trace: Trace): { name: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const span of trace.spans) {
    if (!Object.hasOwn(map.spanIndex, span.name)) counts.set(span.name, (counts.get(span.name) ?? 0) + 1);
  }
  return [...counts].map(([name, count]) => ({ name, count }));
}

/**
 * The map's edges this trace shows being used. An edge A → B lights when a span of B ran INSIDE a
 * span of A: walking up from B's span, the first enclosing span of another component that has an
 * edge to B is A. (A span's parent is the span that was open, on the same call path, when it
 * started.) Nothing is inferred from the static map alone: an edge with no such nesting stays dark.
 */
export function executedEdges(map: SystemMap, trace: Trace): Map<string, number> {
  const byId = new Map(trace.spans.map((s) => [s.id, s]));
  const edges = new Set(map.components.flatMap((c) => c.dependsOn.map((d) => `${c.id}>${d.to}`)));
  const owner = (name: string) => (Object.hasOwn(map.spanIndex, name) ? map.spanIndex[name] : null);
  const out = new Map<string, number>();
  for (const span of trace.spans) {
    const to = owner(span.name);
    if (!to) continue;
    let p = span.parentId ? byId.get(span.parentId) : undefined;
    while (p) {
      const from = owner(p.name);
      if (from && from !== to && edges.has(`${from}>${to}`)) {
        out.set(`${from}>${to}`, (out.get(`${from}>${to}`) ?? 0) + 1);
        break;
      }
      p = p.parentId ? byId.get(p.parentId) : undefined;
    }
  }
  return out;
}

/** The code entry that explains a trace code_ref, or null when there is no walkthrough for it. */
export function entryForCodeRef(map: SystemMap, codeRef: string | null): string | null {
  if (!codeRef) return null;
  return Object.hasOwn(map.codeRefIndex, codeRef) ? map.codeRefIndex[codeRef] : null;
}

/** The components that depend on `id` (the reverse of dependsOn). */
export function usedBy(map: SystemMap, id: string): { from: SystemComponent; evidence: SystemComponent['dependsOn'][number]['evidence'] }[] {
  return map.components.flatMap((c) => c.dependsOn.filter((d) => d.to === id).map((d) => ({ from: c, evidence: d.evidence })));
}

export const LAYER_LABELS: Record<string, { beginner: string; technical: string }> = {
  interface: { beginner: 'What you see', technical: 'Interface' },
  api: { beginner: 'Receiving requests', technical: 'API' },
  orchestration: { beginner: 'Deciding the steps', technical: 'Orchestration' },
  retrieval: { beginner: 'Finding passages', technical: 'Retrieval' },
  models: { beginner: 'The AI models', technical: 'Models' },
  quality: { beginner: 'Checking and measuring', technical: 'Quality' },
  memory: { beginner: 'Remembering', technical: 'Memory' },
  training: { beginner: 'Experiments', technical: 'Training' },
};

/** "abc1234" from a full hash. */
export function short(hash: string): string {
  return hash.slice(0, 7);
}
