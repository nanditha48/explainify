import { Component, computed, input, signal } from '@angular/core';
import { Trace, WorkflowGraph } from '../../models/trace.model';
import { fmtMs } from './format';
import { ExplainMode, nodeInfo } from './stage-catalogue';
import { GraphRun, byName, graphRun } from './trace-view';

interface Point {
  x: number;
  y: number;
}

/**
 * Where each node is drawn. The positions are only a layout: the nodes and edges themselves come
 * from the compiled graph (GET /api/workflows/answer-graph), so a node this table doesn't know is
 * still drawn (in an extra row), and an edge that doesn't exist is never drawn.
 */
const LAYOUT: Record<string, Point> = {
  __start__: { x: 40, y: 130 },
  prepare: { x: 150, y: 130 },
  load_memory: { x: 240, y: 42 },
  classify: { x: 330, y: 130 },
  rewrite: { x: 420, y: 42 },
  retrieve: { x: 510, y: 130 },
  select_context: { x: 660, y: 130 },
  check_coverage: { x: 810, y: 130 },
  generate: { x: 940, y: 130 },
  verify: { x: 940, y: 260 },
  respond: { x: 780, y: 260 },
  abstain: { x: 590, y: 340 },
  save_turn: { x: 410, y: 260 },
  __end__: { x: 240, y: 260 },
};
/** Edges drawn as curves so they don't run through other nodes or overlap their reverse. */
const BEND: Record<string, number> = {
  'verify→generate': -70,
  'generate→verify': 0,
  'respond→__end__': 70,
  'generate→abstain': 40,
  'abstain→__end__': 30,
  'prepare→classify': 0,
};
const SHORT: Record<string, string> = {
  prepare: 'Prepare',
  load_memory: 'Memory',
  classify: 'Follow-up?',
  rewrite: 'Rewrite',
  retrieve: 'Search',
  select_context: 'Pick passages',
  check_coverage: 'Coverage',
  generate: 'Write answer',
  verify: 'Check answer',
  respond: 'Reply',
  abstain: 'Don’t know',
  save_turn: 'Save turn',
  __start__: 'start',
  __end__: 'end',
};
const W = 124;
const H = 40;
const TERMINAL = 14;

interface DrawnNode {
  name: string;
  at: Point;
  terminal: boolean;
  ran: boolean;
  failed: boolean;
  runs: number;
}

interface DrawnEdge {
  key: string;
  d: string;
  taken: boolean;
  repeated: boolean;
  conditional: boolean;
  label: Point | null;
}

@Component({
  selector: 'app-workflow-graph',
  template: `
    @let g = drawn();
    <svg
      [attr.viewBox]="'0 0 1010 ' + g.height"
      role="img"
      [attr.aria-label]="ariaLabel()"
      class="graph"
    >
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" class="arrowhead" />
        </marker>
        <marker id="arrow-taken" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" class="arrowhead taken" />
        </marker>
      </defs>
      @for (e of g.edges; track e.key) {
        <path
          [attr.d]="e.d"
          class="edge"
          [class.taken]="e.taken"
          [class.conditional]="e.conditional"
          [attr.marker-end]="e.taken ? 'url(#arrow-taken)' : 'url(#arrow)'"
        />
        @if (e.repeated && e.label) {
          <text [attr.x]="e.label.x" [attr.y]="e.label.y" class="edge-label">again</text>
        }
      }
      @for (n of g.nodes; track n.name) {
        @if (n.terminal) {
          <g class="terminal" [class.ran]="n.ran">
            <circle [attr.cx]="n.at.x" [attr.cy]="n.at.y" [attr.r]="terminalR" />
            <text [attr.x]="n.at.x" [attr.y]="n.at.y + 30" class="terminal-label">{{ short(n.name) }}</text>
          </g>
        } @else {
          <g
            class="node"
            [class.ran]="n.ran"
            [class.failed]="n.failed"
            [class.selected]="selected() === n.name"
            tabindex="0"
            role="button"
            [attr.aria-label]="nodeAria(n)"
            (click)="select(n.name)"
            (keydown.enter)="select(n.name)"
            (keydown.space)="select(n.name); $event.preventDefault()"
          >
            <rect [attr.x]="n.at.x - w / 2" [attr.y]="n.at.y - h / 2" [attr.width]="w" [attr.height]="h" rx="10" />
            <text [attr.x]="n.at.x" [attr.y]="n.at.y + 4" [class.mono]="mode() === 'technical'">
              {{ mode() === 'technical' ? n.name : short(n.name) }}
            </text>
            @if (n.runs > 1) {
              <g class="badge">
                <circle [attr.cx]="n.at.x + w / 2 - 4" [attr.cy]="n.at.y - h / 2 + 2" r="11" />
                <text [attr.x]="n.at.x + w / 2 - 4" [attr.y]="n.at.y - h / 2 + 6">×{{ n.runs }}</text>
              </g>
            }
          </g>
        }
      }
    </svg>

    <ul class="legend" aria-hidden="true">
      <li><span class="key ran"></span> ran</li>
      <li><span class="key failed"></span> failed here</li>
      <li><span class="key idle"></span> did not run</li>
      <li><span class="key line taken"></span> path taken</li>
      <li><span class="key line conditional"></span> possible route (chosen at run time)</li>
    </ul>

    @if (run(); as r) {
      <p class="path">
        <strong>{{ mode() === 'beginner' ? 'What happened:' : 'path:' }}</strong>
        @for (n of r.path; track $index) {
          <span class="step">{{ mode() === 'technical' ? n : short(n) }}</span>
          @if (!$last) {
            <span aria-hidden="true">→</span>
          }
        }
        @if (r.failedAt) {
          <span class="stopped">(stopped: {{ r.failedAt }} failed)</span>
        }
      </p>
    }

    @if (selected(); as name) {
      <div class="node-details" role="region" [attr.aria-label]="'About ' + name">
        <h4>{{ mode() === 'technical' ? name : (info(name)?.title ?? name) }}</h4>
        @if (info(name); as i) {
          <p>{{ mode() === 'beginner' ? i.beginner : i.technical }}</p>
        }
        @let spans = nodeSpans(name);
        @if (spans.length) {
          <ul>
            @for (s of spans; track s.id) {
              <li>
                Run {{ $index + 1 }}: {{ fmt(s.durationMs) }}{{ s.status === 'error' ? ' · failed (' + s.error?.code + ')' : '' }}
              </li>
            }
          </ul>
        } @else {
          <p class="muted">This step did not run for this request.</p>
        }
      </div>
    }
  `,
  styleUrl: './workflow-graph.scss',
})
export class WorkflowGraphView {
  readonly graph = input.required<WorkflowGraph>();
  readonly trace = input.required<Trace>();
  readonly mode = input<ExplainMode>('beginner');

  protected readonly w = W;
  protected readonly h = H;
  protected readonly terminalR = TERMINAL;
  protected readonly selected = signal<string | null>(null);
  protected readonly run = computed<GraphRun | null>(() => graphRun(this.trace()));
  protected readonly fmt = fmtMs;
  protected readonly info = nodeInfo;

  protected readonly drawn = computed(() => {
    const graph = this.graph();
    const run = this.run();
    const positions: Record<string, Point> = {};
    let extra = 0;
    for (const name of graph.nodes) {
      positions[name] = LAYOUT[name] ?? { x: 90 + (extra++ % 7) * 140, y: 420 + Math.floor((extra - 1) / 7) * 70 };
    }
    const height = extra ? 420 + Math.ceil(extra / 7) * 70 : 390;
    const ranNodes = new Set(run ? ['__start__', ...run.path, ...(run.finished ? ['__end__'] : [])] : []);
    const nodes: DrawnNode[] = graph.nodes.map((name) => ({
      name,
      at: positions[name],
      terminal: name === '__start__' || name === '__end__',
      ran: ranNodes.has(name),
      failed: run?.failedAt === name,
      runs: run?.runs[name] ?? 0,
    }));
    const edges: DrawnEdge[] = graph.edges.map((e) => {
      const key = `${e.source}→${e.target}`;
      const geometry = edgePath(e.source, e.target, positions[e.source], positions[e.target], BEND[key] ?? 0);
      return {
        key,
        d: geometry.d,
        label: geometry.mid,
        taken: run?.edges.has(key) ?? false,
        repeated: run?.repeated.has(key) ?? false,
        conditional: e.conditional,
      };
    });
    // Taken edges last, so they are drawn on top.
    edges.sort((a, b) => Number(a.taken) - Number(b.taken));
    return { nodes, edges, height };
  });

  protected readonly ariaLabel = computed(() => {
    const r = this.run();
    const path = r ? r.path.join(', then ') : 'no steps recorded';
    return `The answer workflow (${this.graph().nodes.length - 2} steps). This request ran: ${path}.`;
  });

  protected short(name: string): string {
    return SHORT[name] ?? name;
  }

  protected nodeAria(n: DrawnNode): string {
    const state = n.failed ? 'failed here' : n.ran ? (n.runs > 1 ? `ran ${n.runs} times` : 'ran') : 'did not run';
    return `${this.short(n.name)}: ${state}`;
  }

  protected select(name: string): void {
    this.selected.set(this.selected() === name ? null : name);
  }

  protected nodeSpans(name: string) {
    return byName(this.trace(), `graph.${name}`).sort((a, b) => a.startMs - b.startMs);
  }
}

function isTerminal(name: string): boolean {
  return name === '__start__' || name === '__end__';
}

/** A straight or curved edge from the border of one node to the border of the other. */
function edgePath(source: string, target: string, a: Point, b: Point, bend: number): { d: string; mid: Point } {
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy) || 1;
  // Control point: perpendicular to the straight line, `bend` px away.
  const c = { x: mx - (dy / len) * bend, y: my + (dx / len) * bend };
  const start = border(a, bend ? c : b, isTerminal(source));
  const end = border(b, bend ? c : a, isTerminal(target));
  const d = bend
    ? `M ${start.x} ${start.y} Q ${c.x} ${c.y} ${end.x} ${end.y}`
    : `M ${start.x} ${start.y} L ${end.x} ${end.y}`;
  const mid = bend
    ? { x: 0.25 * start.x + 0.5 * c.x + 0.25 * end.x, y: 0.25 * start.y + 0.5 * c.y + 0.25 * end.y }
    : { x: mx, y: my - 6 };
  return { d, mid };
}

/** Where the line from `center` towards `toward` leaves the node's box (or circle). */
function border(center: Point, toward: Point, terminal: boolean): Point {
  const dx = toward.x - center.x;
  const dy = toward.y - center.y;
  const len = Math.hypot(dx, dy) || 1;
  if (terminal) return { x: center.x + (dx / len) * TERMINAL, y: center.y + (dy / len) * TERMINAL };
  const scale = Math.min(W / 2 / Math.abs(dx || 1e-9), H / 2 / Math.abs(dy || 1e-9));
  return { x: center.x + dx * scale, y: center.y + dy * scale };
}
