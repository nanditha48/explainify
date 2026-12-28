import { Component, ElementRef, afterNextRender, computed, inject, input, output, signal } from '@angular/core';
import { ExplainMode } from '../../under-the-hood/stage-catalogue';
import { ComponentRun } from '../catalogue';
import { SystemMap } from '../catalogue.model';
import { LAYER_HUE, iconFor } from './icons';
import { NODE_H, NODE_W, WORLD, edgePath, placeAll } from './layout';

/** How an edge looks with a recorded request laid over the map. */
export type EdgeState = 'traced' | 'both' | 'idle';

interface ViewBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

const FULL: ViewBox = { x: -20, y: -10, w: WORLD.width + 40, h: WORLD.height + 20 };
const MIN_W = 420;
const MAX_W = FULL.w * 1.6;

/**
 * The architecture as a connected map: one node per component, one curved arrow per dependency
 * (each backed by a line of code in the catalogue). Zoom with the buttons, the mouse wheel or + / −;
 * pan by dragging or with the arrow keys; 0 resets. Selecting a node highlights what it uses
 * (outgoing) and what uses it (incoming).
 *
 * Run state is drawn only from what the page passes in, which comes from a real trace: without one,
 * the map shows no run state at all.
 */
@Component({
  selector: 'app-map-canvas',
  template: `
    <div
      class="canvas"
      tabindex="0"
      role="application"
      aria-roledescription="architecture map"
      aria-label="Architecture map. Use plus and minus to zoom, arrow keys to move, 0 to reset; Tab moves between parts."
      (keydown)="onKey($event)"
    >
      <svg
        class="world"
        [attr.viewBox]="vbAttr()"
        preserveAspectRatio="xMidYMid meet"
        (wheel)="onWheel($event)"
        (pointerdown)="onDown($event)"
        (pointermove)="onMove($event)"
        (pointerup)="onUp($event)"
        (pointercancel)="onUp($event)"
        [class.dragging]="dragging()"
      >
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" class="arrow-head" />
          </marker>
          <marker id="arrow-hot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" class="arrow-head hot" />
          </marker>
        </defs>

        <g class="edges">
          @for (e of edges(); track e.key) {
            <path
              class="edge"
              [attr.d]="e.d"
              [attr.data-edge]="e.key"
              [attr.data-state]="e.state"
              [class.related]="e.related"
              [class.dim]="e.dim"
              [class.traced]="e.state === 'traced'"
              [class.both]="e.state === 'both'"
              [class.idle]="e.state === 'idle'"
              [attr.marker-end]="e.related || e.state === 'traced' ? 'url(#arrow-hot)' : 'url(#arrow)'"
            />
            @if (e.state === 'traced') {
              <path class="flow" [attr.d]="e.d" aria-hidden="true" />
            }
          }
        </g>

        <g class="nodes">
          @for (n of nodes(); track n.id) {
            <g
              class="node"
              [attr.transform]="'translate(' + (n.x - w / 2) + ',' + (n.y - h / 2) + ')'"
              [attr.data-component]="n.id"
              [attr.data-state]="n.state"
              [class.selected]="n.id === selectedId()"
              [class.related]="n.related"
              [class.dim]="n.dim"
              [class.focus]="n.focus"
              [class.state-ran]="n.state === 'ran'"
              [class.state-not_run]="n.state === 'not_run'"
              [class.state-not_traced]="n.state === 'not_traced'"
              [class.experiment]="!n.inProduction"
              [style.--hue]="n.hue"
              tabindex="0"
              role="button"
              [attr.aria-pressed]="n.id === selectedId()"
              [attr.aria-label]="n.aria"
              (click)="pick(n.id, $event)"
              (keydown.enter)="pick(n.id, $event)"
              (keydown.space)="pick(n.id, $event)"
            >
              <rect class="halo" [attr.x]="-6" [attr.y]="-6" [attr.width]="w + 12" [attr.height]="h + 12" rx="18" />
              <rect class="box" [attr.width]="w" [attr.height]="h" rx="14" />
              <rect class="stripe" [attr.width]="6" [attr.height]="h - 20" x="0" y="10" rx="3" />
              <circle class="disc" cx="32" [attr.cy]="h / 2" r="20" />
              <text class="icon" x="32" [attr.y]="h / 2 + 7" text-anchor="middle" aria-hidden="true">{{ n.icon }}</text>
              <foreignObject x="56" y="4" [attr.width]="w - 60" [attr.height]="h - 8">
                <div class="label" xmlns="http://www.w3.org/1999/xhtml">
                  <span class="friendly">{{ mode() === 'beginner' ? n.friendly : n.name }}</span>
                  <span class="tech">{{ mode() === 'beginner' ? n.name : n.friendly }}</span>
                </div>
              </foreignObject>
              @if (n.state === 'ran') {
                <g class="badge" [attr.transform]="'translate(' + (w - 10) + ',-6)'" aria-hidden="true">
                  <circle r="11" />
                  <text y="4" text-anchor="middle">✓</text>
                </g>
              }
            </g>
          }
        </g>
      </svg>

      <div class="controls" role="group" aria-label="Zoom">
        <button type="button" (click)="zoom(0.8)" aria-label="Zoom in" title="Zoom in (+)">+</button>
        <button type="button" (click)="zoom(1.25)" aria-label="Zoom out" title="Zoom out (−)">−</button>
        <button type="button" (click)="reset()" aria-label="Reset the view" title="Reset (0)">⤢</button>
      </div>

      <svg class="minimap" [attr.viewBox]="fullAttr" aria-hidden="true" (click)="onMinimap($event)">
        @for (n of nodes(); track n.id) {
          <rect [attr.x]="n.x - w / 2" [attr.y]="n.y - h / 2" [attr.width]="w" [attr.height]="h" rx="12"
                [class.on]="n.state === 'ran' || n.focus || n.id === selectedId()" [style.--hue]="n.hue" />
        }
        <rect class="view" [attr.x]="vb().x" [attr.y]="vb().y" [attr.width]="vb().w" [attr.height]="vb().h" />
      </svg>
    </div>
  `,
  styleUrl: './map-canvas.scss',
})
export class MapCanvas {
  private readonly host = inject(ElementRef<HTMLElement>);

  readonly map = input.required<SystemMap>();
  readonly selectedId = input<string | null>(null);
  readonly mode = input<ExplainMode>('beginner');
  /** Each component's state in the overlaid request; empty without one. */
  readonly runs = input<Map<string, ComponentRun>>(new Map());
  /** Each edge's state ("from>to") in the overlaid request; null without one. */
  readonly edgeStates = input<Map<string, EdgeState> | null>(null);
  /** Components to spotlight (the current step of a walkthrough), or null. */
  readonly focus = input<Set<string> | null>(null);

  readonly select = output<string | null>();

  protected readonly w = NODE_W;
  protected readonly h = NODE_H;
  protected readonly fullAttr = `${FULL.x} ${FULL.y} ${FULL.w} ${FULL.h}`;

  readonly vb = signal<ViewBox>({ ...FULL });
  protected readonly vbAttr = computed(() => {
    const v = this.vb();
    return `${round(v.x)} ${round(v.y)} ${round(v.w)} ${round(v.h)}`;
  });
  protected readonly dragging = signal(false);
  private drag: { px: number; py: number; vb: ViewBox; moved: boolean } | null = null;
  private suppressClick = false;

  private readonly positions = computed(() => placeAll(this.map().components.map((c) => c.id)));

  constructor() {
    // On a narrow screen the whole map would be too small to read: start zoomed in on the
    // beginning of the path (the web page and the front door) and let the learner pan.
    afterNextRender(() => {
      const width = this.host.nativeElement.getBoundingClientRect().width;
      if (width > 0 && width < 700) this.vb.set({ x: FULL.x, y: 380, w: 620, h: (620 * FULL.h) / FULL.w });
    });
  }

  /** Components linked to the selected one: what it uses and what uses it. */
  private readonly neighbours = computed(() => {
    const id = this.selectedId();
    const out = new Set<string>();
    if (!id) return out;
    for (const c of this.map().components) {
      for (const d of c.dependsOn) {
        if (c.id === id) out.add(d.to);
        if (d.to === id) out.add(c.id);
      }
    }
    return out;
  });

  protected readonly nodes = computed(() => {
    const pos = this.positions();
    const sel = this.selectedId();
    const near = this.neighbours();
    const focus = this.focus();
    return this.map().components.map((c) => {
      const p = pos.get(c.id)!;
      const state = this.runs().get(c.id)?.state ?? null;
      const stateText = state === 'ran' ? ', ran in this request' : state === 'not_run' ? ', did not run in this request'
        : state === 'not_traced' ? ', not traced' : '';
      return {
        id: c.id,
        x: p.x,
        y: p.y,
        name: c.name,
        friendly: c.learn.friendly,
        icon: iconFor(c.learn.icon),
        hue: LAYER_HUE[c.layer] ?? 220,
        inProduction: c.inProduction,
        state,
        related: near.has(c.id),
        focus: !!focus?.has(c.id),
        dim: (!!sel && sel !== c.id && !near.has(c.id)) || (!!focus && !focus.has(c.id)),
        aria: `${c.learn.friendly} (${c.name})${stateText}`,
      };
    });
  });

  protected readonly edges = computed(() => {
    const pos = this.positions();
    const sel = this.selectedId();
    const states = this.edgeStates();
    const focus = this.focus();
    return this.map().components.flatMap((c) =>
      c.dependsOn.map((d) => {
        const key = `${c.id}>${d.to}`;
        const related = !!sel && (c.id === sel || d.to === sel);
        return {
          key,
          d: edgePath(pos.get(c.id)!, pos.get(d.to)!),
          state: states ? (states.get(key) ?? 'idle') : null,
          related,
          dim: (!!sel && !related) || (!!focus && !(focus.has(c.id) && focus.has(d.to))),
        };
      }),
    );
  });

  protected pick(id: string, event: Event): void {
    event.preventDefault();
    event.stopPropagation();
    if (this.suppressClick) return;
    this.select.emit(this.selectedId() === id ? null : id);
  }

  /** Zoom by `factor` (< 1 zooms in) around a world point (the centre by default). */
  zoom(factor: number, at?: { x: number; y: number }): void {
    const v = this.vb();
    const w = clamp(v.w * factor, MIN_W, MAX_W);
    const f = w / v.w;
    const h = v.h * f;
    const cx = at?.x ?? v.x + v.w / 2;
    const cy = at?.y ?? v.y + v.h / 2;
    this.vb.set({ x: cx - (cx - v.x) * f, y: cy - (cy - v.y) * f, w, h });
  }

  reset(): void {
    this.vb.set({ ...FULL });
  }

  /** Move the view by a fraction of its size. */
  pan(fx: number, fy: number): void {
    const v = this.vb();
    this.vb.set({ ...v, x: v.x + v.w * fx, y: v.y + v.h * fy });
  }

  /**
   * Bring a component into a comfortable view, left of centre so a panel open on the right
   * doesn't cover it.
   */
  focusOn(id: string): void {
    const p = this.positions().get(id);
    if (!p) return;
    const v = this.vb();
    const w = Math.min(v.w, 1180);
    const h = (v.h * w) / v.w;
    this.vb.set({ x: p.x - w * 0.32, y: p.y - h / 2, w, h });
  }

  /** Centre the view on a component (used when a walkthrough step or a link selects it). */
  centreOn(id: string): void {
    const p = this.positions().get(id);
    if (!p) return;
    const v = this.vb();
    this.vb.set({ ...v, x: p.x - v.w / 2, y: p.y - v.h / 2 });
  }

  protected onKey(e: KeyboardEvent): void {
    const keys: Record<string, () => void> = {
      '+': () => this.zoom(0.8),
      '=': () => this.zoom(0.8),
      '-': () => this.zoom(1.25),
      '0': () => this.reset(),
      ArrowLeft: () => this.pan(-0.1, 0),
      ArrowRight: () => this.pan(0.1, 0),
      ArrowUp: () => this.pan(0, -0.1),
      ArrowDown: () => this.pan(0, 0.1),
      Escape: () => this.select.emit(null),
    };
    const run = keys[e.key];
    if (run) {
      e.preventDefault();
      run();
    }
  }

  protected onWheel(e: WheelEvent): void {
    e.preventDefault();
    this.zoom(e.deltaY < 0 ? 0.9 : 1 / 0.9, this.toWorld(e.clientX, e.clientY));
  }

  protected onDown(e: PointerEvent): void {
    if ((e.target as Element | null)?.closest?.('.node')) return;
    this.drag = { px: e.clientX, py: e.clientY, vb: this.vb(), moved: false };
    (e.currentTarget as Element | null)?.setPointerCapture?.(e.pointerId);
  }

  protected onMove(e: PointerEvent): void {
    if (!this.drag) return;
    const k = this.scale();
    const dx = (e.clientX - this.drag.px) * k;
    const dy = (e.clientY - this.drag.py) * k;
    if (Math.abs(dx) + Math.abs(dy) > 2) {
      this.drag.moved = true;
      this.dragging.set(true);
    }
    this.vb.set({ ...this.drag.vb, x: this.drag.vb.x - dx, y: this.drag.vb.y - dy });
  }

  protected onUp(e: PointerEvent): void {
    if (!this.drag) return;
    const moved = this.drag.moved;
    this.drag = null;
    this.dragging.set(false);
    (e.currentTarget as Element | null)?.releasePointerCapture?.(e.pointerId);
    if (!moved && !(e.target as Element | null)?.closest?.('.node')) this.select.emit(null);
    if (moved) {
      this.suppressClick = true;
      setTimeout(() => (this.suppressClick = false));
    }
  }

  protected onMinimap(e: MouseEvent): void {
    const svg = e.currentTarget as SVGSVGElement;
    const r = svg.getBoundingClientRect();
    if (!r.width) return;
    const x = FULL.x + ((e.clientX - r.left) / r.width) * FULL.w;
    const y = FULL.y + ((e.clientY - r.top) / r.height) * FULL.h;
    const v = this.vb();
    this.vb.set({ ...v, x: x - v.w / 2, y: y - v.h / 2 });
  }

  /** World units per screen pixel (1 when the page isn't laid out, e.g. in tests). */
  private scale(): number {
    const svg = this.host.nativeElement.querySelector('svg.world') as SVGSVGElement | null;
    const r = svg?.getBoundingClientRect();
    if (!r?.width || !r.height) return 1;
    const v = this.vb();
    return Math.max(v.w / r.width, v.h / r.height);
  }

  private toWorld(cx: number, cy: number): { x: number; y: number } | undefined {
    const svg = this.host.nativeElement.querySelector('svg.world') as SVGSVGElement | null;
    const r = svg?.getBoundingClientRect();
    if (!r?.width || !r.height) return undefined;
    const v = this.vb();
    const k = this.scale();
    // preserveAspectRatio meet: the world is centred in the box.
    const ox = (r.width - v.w / k) / 2;
    const oy = (r.height - v.h / k) / 2;
    return { x: v.x + (cx - r.left - ox) * k, y: v.y + (cy - r.top - oy) * k };
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round(n: number): number {
  return Math.round(n * 10) / 10;
}
