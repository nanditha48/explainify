import { Component, computed, input, signal } from '@angular/core';
import { Trace } from '../../models/trace.model';
import { beginnerFacts, fmtMeta, fmtMs } from './format';
import { ExplainMode, errorText, stageInfo, stageLabel } from './stage-catalogue';
import { SpanNode, spanTree } from './trace-view';

interface Row {
  node: SpanNode;
  hasChildren: boolean;
  expanded: boolean;
  /** A decision recorded at one moment (no duration of its own). */
  instant: boolean;
  left: number;
  width: number;
}

/** Names recorded as instant decisions (tracing.mark): drawn as a point, not a bar. */
const INSTANT = new Set(['graph.route', 'retrieval.fallback', 'answer.abstain', 'memory.personalisation', 'style.selection']);

/**
 * The execution timeline: every recorded stage, nested as it ran, with a bar at its real start
 * and length on the request's time axis. Stages can be expanded (their sub-stages) and opened
 * (what they are, and what they recorded).
 */
@Component({
  selector: 'app-execution-timeline',
  template: `
    <div class="toolbar">
      <label class="toggle">
        <input type="checkbox" [checked]="showRoutes()" (change)="showRoutes.set(!showRoutes())" />
        Show routing decisions
      </label>
      <button type="button" class="btn btn-ghost" (click)="expandAll()">Expand all</button>
      <button type="button" class="btn btn-ghost" (click)="collapseAll()">Collapse all</button>
    </div>
    <div class="axis" aria-hidden="true">
      <span>0</span><span>{{ fmt(trace().durationMs / 2) }}</span><span>{{ fmt(trace().durationMs) }}</span>
    </div>
    <ol class="rows" role="tree" [attr.aria-label]="'Stages of this ' + trace().operation + ' request'">
      @for (row of rows(); track row.node.span.id) {
        @let s = row.node.span;
        <li
          role="treeitem"
          [attr.aria-level]="row.node.depth + 1"
          [attr.aria-expanded]="row.hasChildren ? row.expanded : null"
          [class.error]="s.status === 'error'"
          [class.open]="opened().has(s.id)"
        >
          <div class="row">
            <div class="label" [style.padding-left.px]="row.node.depth * 16">
              @if (row.hasChildren) {
                <button
                  type="button"
                  class="chevron"
                  [attr.aria-label]="(row.expanded ? 'Collapse ' : 'Expand ') + label(s.name)"
                  (click)="toggle(s.id)"
                >
                  {{ row.expanded ? '▾' : '▸' }}
                </button>
              } @else {
                <span class="chevron-space"></span>
              }
              <button type="button" class="name" (click)="open(s.id)" [attr.aria-pressed]="opened().has(s.id)">
                <span class="dot" [class]="s.status" aria-hidden="true"></span>
                <span class="text" [class.mono]="mode() === 'technical'">{{ label(s.name) }}</span>
                @if (s.status === 'error') {
                  <span class="visually-hidden">(failed)</span>
                }
                @if (runLabel(row); as r) {
                  <span class="run">{{ r }}</span>
                }
              </button>
            </div>
            <div class="track" aria-hidden="true">
              @if (row.instant) {
                <span class="mark" [style.left.%]="row.left"></span>
              } @else {
                <span class="bar" [class]="barClass(s.name)" [style.left.%]="row.left" [style.width.%]="row.width"></span>
              }
            </div>
            <div class="ms">{{ row.instant ? '' : fmt(s.durationMs) }}</div>
          </div>
          @if (opened().has(s.id)) {
            <div class="details" [style.margin-left.px]="row.node.depth * 16 + 28">
              @if (info(s.name); as i) {
                <p>{{ mode() === 'beginner' ? i.beginner : i.technical }}</p>
              }
              @if (s.error) {
                <p class="err" role="note">
                  <strong>Failed:</strong> {{ errorText(s.error.code) }}
                  @if (mode() === 'technical') {
                    <code>{{ s.error.code }}</code>
                  }
                </p>
              }
              @if (mode() === 'beginner') {
                @for (f of facts(s); track $index) {
                  <p class="fact">{{ f }}</p>
                }
              } @else {
                <dl class="meta">
                  <dt>status</dt>
                  <dd>{{ s.status }}</dd>
                  <dt>start → end</dt>
                  <dd>{{ s.startMs.toFixed(2) }} → {{ s.endMs.toFixed(2) }} ms ({{ s.durationMs.toFixed(2) }} ms)</dd>
                  @for (kv of metaEntries(s); track kv[0]) {
                    <dt>{{ kv[0] }}</dt>
                    <dd>{{ kv[1] }}</dd>
                  }
                  @if (s.codeRef) {
                    <dt>code</dt>
                    <dd><code>{{ s.codeRef }}</code></dd>
                  }
                </dl>
              }
            </div>
          }
        </li>
      }
    </ol>
  `,
  styleUrl: './execution-timeline.scss',
})
export class ExecutionTimeline {
  readonly trace = input.required<Trace>();
  readonly mode = input<ExplainMode>('beginner');

  protected readonly showRoutes = signal(false);
  /** Stages whose sub-stages are hidden (by id). Everything below depth 3 starts collapsed. */
  private readonly collapsed = signal<Set<string> | null>(null);
  protected readonly opened = signal(new Set<string>());

  private readonly tree = computed(() => spanTree(this.trace()));

  private readonly defaultCollapsed = computed(() => {
    const out = new Set<string>();
    const walk = (nodes: SpanNode[]) => {
      for (const n of nodes) {
        if (n.children.length && n.depth >= 3) out.add(n.span.id);
        walk(n.children);
      }
    };
    walk(this.tree());
    return out;
  });

  protected readonly rows = computed<Row[]>(() => {
    const total = Math.max(this.trace().durationMs, 0.001);
    const collapsed = this.collapsed() ?? this.defaultCollapsed();
    const out: Row[] = [];
    const walk = (nodes: SpanNode[]) => {
      for (const node of nodes) {
        const s = node.span;
        if (s.name === 'graph.route' && !this.showRoutes()) continue;
        const instant = INSTANT.has(s.name);
        const children = node.children.filter((c) => this.showRoutes() || c.span.name !== 'graph.route');
        const expanded = !collapsed.has(s.id);
        out.push({
          node,
          hasChildren: children.length > 0,
          expanded,
          instant,
          left: Math.min(100, (s.startMs / total) * 100),
          width: Math.max(0.25, (s.durationMs / total) * 100),
        });
        if (expanded) walk(node.children);
      }
    };
    walk(this.tree());
    return out;
  });

  protected readonly fmt = fmtMs;
  protected readonly errorText = errorText;
  protected readonly info = stageInfo;
  protected readonly facts = beginnerFacts;

  protected label(name: string): string {
    return stageLabel(name, this.mode());
  }

  protected runLabel(row: Row): string | null {
    const m = row.node.span.meta;
    if (row.node.span.name.startsWith('graph.') && typeof m['run'] === 'number' && m['run'] > 1)
      return `run ${m['run']}`;
    if (row.node.span.name === 'llm.attempt' && typeof m['attempt'] === 'number') return `try ${m['attempt']}`;
    if (row.node.span.name === 'answer.generate' && m['is_retry'] === true) return 'retry';
    return null;
  }

  protected barClass(name: string): string {
    if (name.startsWith('llm.')) return 'llm';
    if (name.startsWith('retrieval') || name.startsWith('model.')) return 'retrieval';
    if (name.startsWith('memory.')) return 'memory';
    if (name.startsWith('answer.verify')) return 'verify';
    return 'other';
  }

  protected metaEntries(s: { meta: Record<string, unknown> }): [string, string][] {
    return Object.entries(s.meta).map(([k, v]) => [k, fmtMeta(v as never)]);
  }

  protected toggle(id: string): void {
    const next = new Set(this.collapsed() ?? this.defaultCollapsed());
    if (next.has(id)) next.delete(id);
    else next.add(id);
    this.collapsed.set(next);
  }

  protected open(id: string): void {
    const next = new Set(this.opened());
    if (next.has(id)) next.delete(id);
    else next.add(id);
    this.opened.set(next);
  }

  protected expandAll(): void {
    this.collapsed.set(new Set());
  }

  protected collapseAll(): void {
    this.collapsed.set(new Set(this.tree().map((n) => n.span.id)));
  }
}
