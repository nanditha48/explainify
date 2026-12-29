import { Component, computed, input, output, signal } from '@angular/core';
import data from '../../recorded/graph-routes.json';
import { LabHead, ZoomPan } from '../lab-kit';
import type { Lab } from '.';

interface Edge { source: string; target: string; conditional: boolean }
interface Row { router: string; state: Record<string, boolean | number | string>; next: string }
export const GRAPH = data as unknown as { nodes: string[]; edges: Edge[]; rows: Row[]; accepted: string[] };
const END = '__end__';

/** Hand-placed positions for drawing (presentation only; nodes and edges come from the compiled graph). */
const POS: Record<string, [number, number]> = {
  __start__: [60, 120], prepare: [170, 120], load_memory: [280, 40], classify: [390, 120], rewrite: [500, 40],
  retrieve: [610, 120], select_context: [740, 120], check_coverage: [660, 230], generate: [510, 230],
  verify: [360, 230], respond: [360, 340], abstain: [790, 340], save_turn: [200, 340], __end__: [60, 340],
};
/** Edges drawn as curves, so they don't cross the boxes between their ends. */
const BEND: Record<string, number> = { 'respond>__end__': 46, 'abstain>save_turn': 64, 'abstain>__end__': 96, 'generate>verify': -18, 'verify>generate': -18 };

/** What each node does, in plain words (from the workflow's own description in graph.py). */
export const SAYS: Record<string, string> = {
  __start__: 'A question about a document arrives.',
  prepare: 'Sets up the request: the question, the document, the settings.',
  load_memory: 'Only in a conversation: loads the recent turns, so a follow-up can be understood.',
  classify: 'Decides whether the question stands alone or refers back to the conversation.',
  rewrite: 'Turns a follow-up like “why is it green?” into a standalone question.',
  retrieve: 'Keyword and meaning search, fused and reranked.',
  select_context: 'Keeps the passages that are relevant enough. None? Then there’s nothing to answer from.',
  check_coverage: 'Checks the passages mention the question’s key terms at all.',
  generate: 'llama3.1 writes a draft from the passages, with citations.',
  verify: 'Checks every claim of the draft against the passages it cites.',
  respond: 'Sends the answer with its sources.',
  abstain: 'Says honestly that the document doesn’t contain enough information.',
  save_turn: 'Only in a conversation: stores the question and the answer shown.',
  __end__: 'Done.',
};
const label = (n: string) => (n === '__start__' ? 'START' : n === END ? 'END' : n);

@Component({
  selector: 'app-graph-svg',
  imports: [ZoomPan],
  template: `
    <app-zoom-pan label="The answer workflow graph">
      <svg viewBox="0 0 860 440" role="img" [attr.aria-label]="'Workflow graph' + (path().length ? ', path taken: ' + path().map(lab).join(' → ') : '')">
        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" class="ah" /></marker>
        </defs>
        @for (e of edges(); track e.key) {
          <path [attr.d]="e.d" class="edge" [class.cond]="e.conditional" [class.taken]="e.taken" marker-end="url(#arr)" />
        }
        @for (n of nodes; track n) {
          <g class="node" [class.on]="path().includes(n)" [class.sel]="selected() === n" tabindex="0" role="button" [attr.aria-label]="lab(n) + ': ' + says[n]"
             (click)="pick.emit(n)" (keydown.enter)="pick.emit(n)" (keydown.space)="pick.emit(n); $event.preventDefault()">
            <rect [attr.x]="pos[n][0] - 56" [attr.y]="pos[n][1] - 17" width="112" height="34" rx="10" />
            <text [attr.x]="pos[n][0]" [attr.y]="pos[n][1] + 4" text-anchor="middle">{{ lab(n) }}</text>
          </g>
        }
      </svg>
    </app-zoom-pan>
  `,
  styles: `
    svg { display: block; width: 100%; height: auto; }
    .edge { fill: none; stroke: var(--ink-muted); stroke-width: 1.4; opacity: 0.55; transition: stroke 0.3s, opacity 0.3s; }
    .edge.cond { stroke-dasharray: 5 4; }
    .edge.taken { stroke: hsl(var(--hue) 70% 48%); stroke-width: 3; opacity: 1; stroke-dasharray: none; }
    .ah { fill: var(--ink-muted); }
    .node { cursor: pointer; outline: none; }
    .node rect { fill: var(--surface); stroke: var(--border); stroke-width: 1.5; transition: fill 0.3s, stroke 0.3s; }
    .node.on rect { fill: hsl(var(--hue) 70% 55% / 0.2); stroke: hsl(var(--hue) 60% 48%); }
    .node.sel rect, .node:focus-visible rect { stroke: var(--accent); stroke-width: 3; }
    .node text { font-size: 12px; font-family: ui-monospace, Menlo, monospace; fill: var(--ink); }
    @media (prefers-reduced-motion: reduce) { .edge, .node rect { transition: none; } }
  `,
})
export class GraphSvg {
  readonly path = input<string[]>([]);
  readonly selected = input<string | null>(null);
  readonly pick = output<string>();
  protected readonly nodes = GRAPH.nodes;
  protected readonly pos = POS;
  protected readonly says = SAYS;
  protected readonly lab = label;
  protected readonly edges = computed(() => {
    const p = this.path();
    const taken = new Set(p.slice(1).map((n, i) => `${p[i]}>${n}`));
    return GRAPH.edges.map((e) => {
      const key = `${e.source}>${e.target}`;
      const [x1, y1] = POS[e.source];
      const [x2, y2] = POS[e.target];
      const bend = BEND[key] ?? 0;
      // Start and end at the box edges, along the line between the centres.
      const len = Math.hypot(x2 - x1, y2 - y1) || 1;
      const ux = (x2 - x1) / len;
      const uy = (y2 - y1) / len;
      const cut = (u: number, v: number) => Math.min(56 / Math.max(Math.abs(u), 0.01), 17 / Math.max(Math.abs(v), 0.01));
      const c = cut(ux, uy) + 2;
      const [sx, sy, tx, ty] = [x1 + ux * c, y1 + uy * c, x2 - ux * c, y2 - uy * c];
      const [mx, my] = [(sx + tx) / 2 - uy * bend, (sy + ty) / 2 + ux * bend];
      return { key, conditional: e.conditional, taken: taken.has(key), d: `M${sx} ${sy} Q${mx} ${my} ${tx} ${ty}` };
    });
  });
}

@Component({
  selector: 'app-langgraph-visual',
  imports: [LabHead, GraphSvg],
  template: `
    <div class="lab">
      <app-lab-head title="Explainify’s answer workflow" kind="code" detail="the compiled graph’s real nodes and edges" />
      <p class="say">Tap a step. Dashed arrows are decisions: a small routing function picks one of them.</p>
      <app-graph-svg [selected]="sel()" [path]="[sel()]" (pick)="sel.set($event)" />
      <p class="stage say" aria-live="polite"><code>{{ sel() }}</code>: {{ says[sel()] }}</p>
      <p class="note">There is exactly one cycle, generate ⇄ verify: the bounded retry. Every other path runs forward to an end.</p>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class LanggraphVisual {
  protected readonly says = SAYS;
  protected readonly sel = signal('generate');
}

type GenOutcome = 'draft' | 'abstain' | 'keep';
const STATUSES = ['supported', 'partial', 'unsupported', 'contradicted', 'unverified'];

/** One router decision, looked up in the table recorded by calling the real router on that state. */
export function route(router: string, state: Record<string, boolean | number | string>): string {
  const row = GRAPH.rows.find((r) => r.router === router && Object.entries(r.state).every(([k, v]) => state[k] === v));
  if (!row) throw new Error(`no recorded decision for ${router} ${JSON.stringify(state)}`);
  return row.next === 'END' ? END : row.next;
}

export interface Scenario {
  conversation: boolean;
  followUp: boolean;
  passages: boolean;
  coverage: boolean;
  covered: boolean;
  verifier: boolean;
  generate: [GenOutcome, GenOutcome];
  verify: [string, string];
}

/** Walks the graph: fixed edges are followed, and each decision is the real router's recorded answer. */
export function walk(s: Scenario): { path: string[]; decisions: { node: string; router: string; next: string }[] } {
  const fixed = new Map(GRAPH.edges.filter((e) => !e.conditional).map((e) => [e.source, e.target]));
  const path = ['__start__'];
  const decisions: { node: string; router: string; next: string }[] = [];
  let node = fixed.get('__start__')!;
  let attempts = 0;
  while (node !== END && path.length < 30) {
    path.push(node);
    let router: string | null = null;
    let state: Record<string, boolean | number | string> = {};
    if (node === 'generate') attempts++;
    const g = s.generate[Math.min(attempts, 2) - 1];
    switch (node) {
      case 'prepare': router = 'route_after_prepare'; state = { conversation: s.conversation }; break;
      case 'classify': router = 'route_after_classify'; state = { rewriteSkipped: !s.followUp }; break;
      case 'select_context': router = 'route_after_context'; state = { abstain: !s.passages, coverageEnabled: s.coverage }; break;
      case 'check_coverage': router = 'route_after_coverage'; state = { abstain: !s.covered }; break;
      case 'generate': router = 'route_after_generate'; state = { abstain: g === 'abstain', draftSupported: g === 'draft', verifyEnabled: s.verifier }; break;
      case 'verify': router = 'route_after_verify'; state = { abstain: false, status: s.verify[attempts - 1], attempts, maxAttempts: 2 }; break;
      case 'respond': case 'abstain': router = 'route_after_answer'; state = { conversation: s.conversation }; break;
    }
    const next = router ? route(router, state) : fixed.get(node)!;
    if (router) decisions.push({ node, router, next });
    node = next;
  }
  path.push(END);
  return { path, decisions };
}

@Component({
  selector: 'app-langgraph-experiment',
  imports: [LabHead, GraphSvg],
  template: `
    <div class="lab">
      <app-lab-head title="Change what happens, see the path" kind="simulated" detail="the real routers, called on these situations" />
      <div class="toggles">
        @for (t of toggles; track t.key) {
          <label class="chip tog"><input type="checkbox" [checked]="s()[t.key]" (change)="set(t.key, $any($event.target).checked)" /> {{ t.label }}</label>
        }
      </div>
      <div class="grid2">
        @for (a of [0, 1]; track a) {
          <fieldset class="stage">
            <legend>Attempt {{ a + 1 }}</legend>
            <label>The model’s draft
              <select (change)="setGen(a, $any($event.target).value)">
                <option value="draft" [selected]="s().generate[a] === 'draft'">answers, with citations</option>
                <option value="abstain" [selected]="s().generate[a] === 'abstain'">“the passages don’t answer this” (nothing kept)</option>
                @if (a === 1) { <option value="keep" [selected]="s().generate[a] === 'keep'">gives up, earlier partial answer kept</option> }
              </select>
            </label>
            <label>The check says
              <select (change)="setVerify(a, $any($event.target).value)">
                @for (st of statuses; track st) { <option [value]="st" [selected]="s().verify[a] === st">{{ st }}</option> }
              </select>
            </label>
          </fieldset>
        }
      </div>
      <app-graph-svg [path]="result().path" />
      <ol class="rows" aria-live="polite" aria-label="Decisions">
        @for (d of result().decisions; track $index) {
          <li class="row"><span class="rank">{{ $index + 1 }}</span><span class="txt"><code>{{ d.node }}</code> → <code>{{ d.router }}</code> chose <strong><code>{{ d.next === '__end__' ? 'END' : d.next }}</code></strong></span></li>
        }
      </ol>
      <p class="note">
        Each decision is what Explainify’s own <code>route_after_*</code> function returned for that situation (recorded by
        calling it on every combination). The situations are scripted here; nothing was retrieved or generated.
        Accepted check results: {{ accepted.join(', ') }}.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .toggles { display: flex; flex-wrap: wrap; gap: 6px; }
    .tog { display: inline-flex; align-items: center; gap: 6px; }
    fieldset { display: grid; gap: var(--space-2); margin: 0; }
    legend { font-weight: 700; }
    fieldset label { display: grid; gap: 4px; font-size: var(--text-xs); font-weight: 600; }
  `,
})
export class LanggraphExperiment {
  protected readonly accepted = GRAPH.accepted;
  protected readonly statuses = STATUSES;
  protected readonly toggles: { key: 'conversation' | 'followUp' | 'passages' | 'coverage' | 'covered' | 'verifier'; label: string }[] = [
    { key: 'conversation', label: 'Part of a conversation' },
    { key: 'followUp', label: 'A follow-up that needs rewriting' },
    { key: 'passages', label: 'Relevant passages found' },
    { key: 'coverage', label: 'Coverage check on' },
    { key: 'covered', label: 'Key terms covered' },
    { key: 'verifier', label: 'Verifier on' },
  ];
  protected readonly s = signal<Scenario>({
    conversation: false, followUp: false, passages: true, coverage: true, covered: true, verifier: true,
    generate: ['draft', 'draft'], verify: ['partial', 'supported'],
  });
  protected readonly result = computed(() => walk(this.s()));
  protected set(key: keyof Scenario, v: boolean): void {
    this.s.set({ ...this.s(), [key]: v });
  }
  protected setGen(a: number, v: GenOutcome): void {
    const g: [GenOutcome, GenOutcome] = [...this.s().generate];
    g[a] = v;
    this.s.set({ ...this.s(), generate: g });
  }
  protected setVerify(a: number, v: string): void {
    const x: [string, string] = [...this.s().verify];
    x[a] = v;
    this.s.set({ ...this.s(), verify: x });
  }
}

export const LAB: Lab = { visual: LanggraphVisual, experiment: LanggraphExperiment };
