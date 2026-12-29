import {
  Component, DestroyRef, ElementRef, afterNextRender, computed, effect, inject, input, output, signal, untracked,
} from '@angular/core';
import { ExplainMode } from '../../under-the-hood/stage-catalogue';
import { ComponentRun } from '../catalogue';
import { SystemMap } from '../catalogue.model';
import { LAYER_HUE, iconFor } from './icons';
import { Box, COLUMNS, COLUMN_LABEL_Y, GROUPS, bounds, edgePath, placeAll } from './layout';

/** How an edge looks with a recorded request laid over the map. */
export type EdgeState = 'traced' | 'both' | 'idle';

/** What the walkthrough is showing: the current step's parts, earlier steps, and arrows travelled. */
export interface Spotlight {
  active: Set<string>;
  trail: Set<string>;
  /** "from>to" keys of the catalogue's arrows the walkthrough is moving along. */
  edges: Set<string>;
}

/** Screen space (px) covered by things floating over the canvas: the camera keeps parts clear of it. */
export interface Insets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export interface ViewBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const NO_INSETS: Insets = { top: 0, right: 0, bottom: 0, left: 0 };
/** Canvas size assumed before (or without) layout, e.g. in unit tests. */
const FALLBACK = { w: 1600, h: 800 };
/** How far in the camera goes on its own (screen px per world unit). */
const AUTO_MAX_SCALE = 1;
/** On a narrow canvas, a whole-map fit smaller than this starts on the request path instead. */
const MIN_READABLE_SCALE = 0.5;
/** Where a narrow screen starts: the first steps of every request. */
const START_PATH = ['angular-app', 'fastapi'];
/** On a narrow screen the camera never shows parts smaller than this (screen px per world unit). */
const NARROW_MIN_SCALE = 0.62;
const CAMERA_MS = 560;
const MIN_VIEW_W = 360;

/**
 * The architecture as a connected map: one tile per component, one arrow per dependency (each backed
 * by a line of code in the catalogue). Zoom with the buttons, the mouse wheel, a pinch or + / −; pan
 * by dragging or with the arrow keys; 0 fits the whole map again. Selecting a tile highlights what it
 * uses and what uses it, and the camera brings them into the visible area; the walkthrough does the
 * same for each step.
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
      aria-label="Architecture map. Use plus and minus to zoom, arrow keys to move, 0 to fit the whole map; Tab moves between parts."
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
          <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" class="arrow-head" />
          </marker>
          <marker id="arrow-hot" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" class="arrow-head hot" />
          </marker>
          <marker id="arrow-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" class="arrow-head ok" />
          </marker>
        </defs>

        <g class="backdrop" aria-hidden="true">
          @for (c of columns; track c.x) {
            <text class="col-label" [attr.x]="c.x" [attr.y]="colY" text-anchor="middle">{{ mode() === 'beginner' ? c.beginner : c.technical }}</text>
          }
          @for (g of groups(); track g.label) {
            <rect class="group" [attr.x]="g.x" [attr.y]="g.y" [attr.width]="g.w" [attr.height]="g.h" rx="26" />
            <text class="group-label" [attr.x]="g.x + g.w / 2" [attr.y]="g.y + g.h + 20" text-anchor="middle">{{ g.label }}</text>
          }
        </g>

        <g class="edges">
          @for (e of edges(); track e.key) {
            <path
              class="edge"
              [attr.d]="e.d"
              [attr.data-edge]="e.key"
              [attr.data-state]="e.state"
              [class.related]="e.related"
              [class.travel]="e.travel"
              [class.dim]="e.dim"
              [class.traced]="e.state === 'traced'"
              [class.both]="e.state === 'both'"
              [class.idle]="e.state === 'idle'"
              [attr.marker-end]="e.marker"
            />
            @if (e.state === 'traced' && !e.travel) {
              <path class="flow" [class.dim]="e.dim" [attr.d]="e.d" aria-hidden="true" />
            }
          }
        </g>

        <!-- Work travelling along the walkthrough's arrows: an arrow-shaped particle pointing the way. -->
        @if (!reduceMotion()) {
          <g class="particles" aria-hidden="true">
            @for (e of travelling(); track e.key) {
              @for (delay of particleDelays; track delay) {
                <g class="particle">
                  <circle class="glow" r="9" />
                  <path class="chevron" d="M-6,-5 L6,0 L-6,5 L-3,0 z" />
                  <animateMotion [attr.path]="e.d" dur="1.8s" [attr.begin]="delay" repeatCount="indefinite" rotate="auto" calcMode="spline"
                                 keyTimes="0;1" keySplines="0.4 0 0.6 1" />
                </g>
              }
            }
          </g>
        }

        <g class="nodes">
          @for (n of nodes(); track n.id) {
            <g
              [class]="'node size-' + n.size"
              [attr.transform]="'translate(' + (n.x - n.w / 2) + ',' + (n.y - n.h / 2) + ')'"
              [attr.data-component]="n.id"
              [attr.data-state]="n.state"
              [class.selected]="n.id === selectedId()"
              [class.related]="n.related"
              [class.dim]="n.dim"
              [class.focus]="n.active"
              [class.trail]="n.trail"
              [class.state-ran]="n.state === 'ran'"
              [class.state-not_run]="n.state === 'not_run'"
              [class.state-not_traced]="n.state === 'not_traced'"
              [class.experiment]="!n.inProduction"
              [class.hovered]="n.id === hoverId()"
              [style.--hue]="n.hue"
              tabindex="0"
              role="button"
              [attr.aria-pressed]="n.id === selectedId()"
              [attr.aria-label]="n.aria"
              (click)="pick(n.id, $event)"
              (keydown.enter)="pick(n.id, $event)"
              (keydown.space)="pick(n.id, $event)"
            >
              <title>{{ n.friendly }} · {{ n.name }}</title>
              <g class="tile">
              <rect class="halo" x="-7" y="-7" [attr.width]="n.w + 14" [attr.height]="n.h + 14" [attr.rx]="n.h / 2 + 7" />
              <rect class="box" [attr.width]="n.w" [attr.height]="n.h" [attr.rx]="n.h / 2" />
              <circle class="disc" [attr.cx]="n.h * 0.46" [attr.cy]="n.h / 2" [attr.r]="n.h * 0.3" />
              <text class="icon" [attr.x]="n.h * 0.46" [attr.y]="n.h / 2 + 1" text-anchor="middle" dominant-baseline="central"
                    [style.font-size.px]="n.h * 0.32" aria-hidden="true">{{ n.icon }}</text>
              <foreignObject [attr.x]="n.h * 0.84" y="2" [attr.width]="n.w - n.h * 0.84 - 14" [attr.height]="n.h - 4">
                <div class="label" xmlns="http://www.w3.org/1999/xhtml">
                  <span class="friendly">{{ mode() === 'beginner' ? n.friendly : n.name }}</span>
                  <span class="tech">{{ mode() === 'beginner' ? n.name : n.friendly }}</span>
                </div>
              </foreignObject>
              @if (n.active) {
                <g class="now" [attr.transform]="'translate(' + n.w / 2 + ',-16)'" aria-hidden="true">
                  <rect x="-24" y="-11" width="48" height="22" rx="11" />
                  <text text-anchor="middle" dominant-baseline="central">Now</text>
                </g>
              }
              @if (n.state === 'ran') {
                <g class="badge" [attr.transform]="'translate(' + (n.w - n.h * 0.32) + ',4)'" aria-hidden="true">
                  <circle r="11" />
                  <text text-anchor="middle" dominant-baseline="central">✓</text>
                </g>
              }
              </g>
            </g>
          }
        </g>
      </svg>

      @if (hint() && !selectedId() && !spot()) {
        <p class="map-tip" role="note">
          <span>Drag to move · Pinch to zoom · Tap a part</span>
          <button type="button" class="map-tip-close" aria-label="Hide this tip" (click)="hideHint()">×</button>
        </p>
      }

      <div class="controls" role="group" aria-label="Zoom" [style.right.px]="insets().right + 12">
        <button type="button" (click)="zoom(0.8)" aria-label="Zoom in" title="Zoom in (+)">+</button>
        <button type="button" (click)="zoom(1.25)" aria-label="Zoom out" title="Zoom out (−)">−</button>
        <button type="button" (click)="reset()" aria-label="Reset the view" title="Fit the whole map (0)">⤢</button>
      </div>

      @if (!spot()) {
      <svg class="minimap" [attr.viewBox]="worldAttr()" aria-hidden="true" (click)="onMinimap($event)"
           [style.right.px]="insets().right + 12" [style.bottom.px]="insets().bottom + 12">
        @for (n of nodes(); track n.id) {
          <rect [attr.x]="n.x - n.w / 2" [attr.y]="n.y - n.h / 2" [attr.width]="n.w" [attr.height]="n.h" [attr.rx]="n.h / 2"
                [class.on]="n.state === 'ran' || n.active || n.id === selectedId()" [style.--hue]="n.hue" />
        }
        <rect class="view" [attr.x]="vb().x" [attr.y]="vb().y" [attr.width]="vb().w" [attr.height]="vb().h" />
      </svg>
      }
    </div>
  `,
  styleUrls: ['./map-canvas.scss', './map-nodes.scss', './map-hint.scss'],
})
export class MapCanvas {
  private readonly host = inject(ElementRef<HTMLElement>);
  private readonly destroyRef = inject(DestroyRef);

  readonly map = input.required<SystemMap>();
  readonly selectedId = input<string | null>(null);
  readonly mode = input<ExplainMode>('beginner');
  /** Each component's state in the overlaid request; empty without one. */
  readonly runs = input<Map<string, ComponentRun>>(new Map());
  /** Each edge's state ("from>to") in the overlaid request; null without one. */
  readonly edgeStates = input<Map<string, EdgeState> | null>(null);
  /** What the walkthrough is showing, or null when it isn't being used. */
  readonly spot = input<Spotlight | null>(null);
  /** A part to point out (e.g. while the panel's link to it is hovered). */
  readonly hoverId = input<string | null>(null);
  /** Screen space covered by the panel and the walkthrough dock. */
  readonly insets = input<Insets>(NO_INSETS);

  readonly select = output<string | null>();

  protected readonly columns = COLUMNS;
  protected readonly particleDelays = ['0s', '0.9s'];
  /** Reduced motion: no travelling particles (the arrow is still highlighted). */
  protected readonly reduceMotion = signal(prefersReducedMotion());
  protected readonly colY = COLUMN_LABEL_Y;

  /** The canvas's size in screen pixels (measured; null before layout). */
  private readonly size = signal<{ w: number; h: number } | null>(null);
  readonly vb = signal<ViewBox>({ x: 0, y: 0, w: FALLBACK.w, h: FALLBACK.h });
  protected readonly vbAttr = computed(() => {
    const v = this.vb();
    return `${round(v.x)} ${round(v.y)} ${round(v.w)} ${round(v.h)}`;
  });
  protected readonly dragging = signal(false);
  /**
   * A one-line tip on touch-sized screens (the CSS shows it only there): how to move around the
   * map. It goes once the learner touches the map or closes it, and stays gone in this browser.
   */
  protected readonly hint = signal(!hintSeen());
  private drag: { px: number; py: number; vb: ViewBox; moved: boolean } | null = null;
  private readonly pointers = new Map<number, { x: number; y: number }>();
  private pinch: { d: number; vb: ViewBox } | null = null;
  private suppressClick = false;
  private raf: number | null = null;

  protected readonly boxes = computed(() => placeAll(this.map().components.map((c) => c.id)));
  /** The whole drawing (parts, headings, groups), for fitting and the minimap. */
  readonly world = computed(() => {
    const b = bounds([...this.boxes().values()], 24);
    const top = Math.min(b.y, COLUMN_LABEL_Y - 24);
    return { x: b.x, y: top, w: b.w, h: b.y + b.h - top + 28 };
  });
  protected readonly worldAttr = computed(() => {
    const w = this.world();
    return `${w.x} ${w.y} ${w.w} ${w.h}`;
  });

  protected readonly groups = computed(() =>
    GROUPS.map((g) => {
      const members = g.ids.map((id) => this.boxes().get(id)).filter((b): b is Box => !!b);
      return { ...bounds(members, 14), label: this.mode() === 'beginner' ? g.beginner : g.technical, n: members.length };
    }).filter((g) => g.n > 0),
  );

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
    const boxes = this.boxes();
    const sel = this.selectedId();
    const near = this.neighbours();
    const spot = this.spot();
    return this.map().components.map((c) => {
      const b = boxes.get(c.id)!;
      const state = this.runs().get(c.id)?.state ?? null;
      const stateText = state === 'ran' ? ', ran in this request' : state === 'not_run' ? ', did not run in this request'
        : state === 'not_traced' ? ', not traced' : '';
      const active = !!spot?.active.has(c.id);
      const trail = !active && !!spot?.trail.has(c.id);
      return {
        id: c.id,
        ...b,
        name: c.name,
        friendly: c.learn.friendly,
        icon: iconFor(c.learn.icon),
        hue: LAYER_HUE[c.layer] ?? 220,
        inProduction: c.inProduction,
        state,
        related: !spot && near.has(c.id),
        active,
        trail,
        dim: spot ? !active && !trail : !!sel && sel !== c.id && !near.has(c.id),
        aria: `${c.learn.friendly} (${c.name})${stateText}`,
      };
    });
  });

  protected readonly edges = computed(() => {
    const boxes = this.boxes();
    const sel = this.selectedId();
    const states = this.edgeStates();
    const spot = this.spot();
    const keys = new Set(this.map().components.flatMap((c) => c.dependsOn.map((d) => `${c.id}>${d.to}`)));
    return this.map().components.flatMap((c) =>
      c.dependsOn.map((d) => {
        const key = `${c.id}>${d.to}`;
        const related = !spot && !!sel && (c.id === sel || d.to === sel);
        const travel = !!spot?.edges.has(key);
        const state = states ? (states.get(key) ?? 'idle') : null;
        // The two arrows of a two-way pair sit side by side.
        const offset = keys.has(`${d.to}>${c.id}`) ? (c.id < d.to ? -9 : 9) : 0;
        return {
          key,
          d: edgePath(boxes.get(c.id)!, boxes.get(d.to)!, offset),
          state,
          related,
          travel,
          dim: spot ? !travel : !!sel && !related,
          marker: related || travel ? 'url(#arrow-hot)' : state === 'traced' || state === 'both' ? 'url(#arrow-ok)' : 'url(#arrow)',
        };
      }),
    );
  });

  /** The walkthrough's arrows, in the direction the work travels. */
  protected readonly travelling = computed(() => this.edges().filter((e) => e.travel));

  /** What the camera should frame: the walkthrough step (and where it came from), else the selection. */
  private readonly target = computed<string[] | null>(() => {
    const spot = this.spot();
    if (spot) {
      const from = [...spot.edges].map((k) => k.split('>')[0]).filter((id) => !spot.active.has(id));
      const ids = [...spot.active, ...new Set(from)];
      return ids.length ? ids : null;
    }
    const sel = this.selectedId();
    return sel ? [sel, ...this.neighbours()] : null;
  });

  constructor() {
    afterNextRender(() => {
      const el = this.host.nativeElement as HTMLElement;
      const measure = () => {
        const r = el.querySelector('.canvas')?.getBoundingClientRect();
        if (r && r.width > 0 && r.height > 0) this.size.set({ w: Math.round(r.width), h: Math.round(r.height) });
      };
      measure();
      if (typeof ResizeObserver === 'function') {
        const ro = new ResizeObserver(measure);
        ro.observe(el);
        this.destroyRef.onDestroy(() => ro.disconnect());
      }
    });
    this.destroyRef.onDestroy(() => this.cancelTween());
    if (typeof matchMedia === 'function') {
      const mq = matchMedia('(prefers-reduced-motion: reduce)');
      const update = () => this.reduceMotion.set(mq.matches);
      mq.addEventListener?.('change', update);
      this.destroyRef.onDestroy(() => mq.removeEventListener?.('change', update));
    }

    // Frame the right thing whenever it changes, or when the canvas or the floating panels change
    // size: the whole map, or what the walkthrough step or the selection is about.
    let last = '';
    effect(() => {
      const ids = this.target();
      const size = this.size();
      const ins = this.insets();
      this.world();
      const key = JSON.stringify([ids, size, ins]);
      if (key === last) return;
      const animate = !!last && !!size;
      last = key;
      untracked(() => (ids ? this.frameIds(ids, animate) : this.fitAll(animate)));
    });
  }

  private sz(): { w: number; h: number } {
    return this.size() ?? FALLBACK;
  }

  protected pick(id: string, event: Event): void {
    event.preventDefault();
    event.stopPropagation();
    if (this.suppressClick) return;
    this.select.emit(this.selectedId() === id ? null : id);
  }

  /** Zoom by `factor` (< 1 zooms in) around a world point (the centre by default). */
  zoom(factor: number, at?: { x: number; y: number }): void {
    this.cancelTween();
    const v = this.vb();
    const w = clamp(v.w * factor, MIN_VIEW_W, this.world().w * 2.2);
    const f = w / v.w;
    const h = v.h * f;
    const cx = at?.x ?? v.x + v.w / 2;
    const cy = at?.y ?? v.y + v.h / 2;
    this.vb.set({ x: cx - (cx - v.x) * f, y: cy - (cy - v.y) * f, w, h });
  }

  /** Fit the whole map (on a narrow screen: the start of the request path, at a readable size). */
  reset(): void {
    this.fitAll(!!this.size());
  }

  /** Move the view by a fraction of its size. */
  pan(fx: number, fy: number): void {
    this.cancelTween();
    const v = this.vb();
    this.vb.set({ ...v, x: v.x + v.w * fx, y: v.y + v.h * fy });
  }

  /** Bring a component into the visible area. */
  focusOn(id: string): void {
    if (this.boxes().has(id)) this.frameIds([id], !!this.size());
  }

  private fitAll(animate: boolean): void {
    const all = this.world();
    if (this.scaleFor(all) < MIN_READABLE_SCALE) {
      const path = START_PATH.map((id) => this.boxes().get(id)).filter((b): b is Box => !!b);
      if (path.length) return this.frame(bounds(path, 24), animate, 0.8);
    }
    this.frame(all, animate);
  }

  /** Frame some parts; the first one matters most (on a narrow screen it may be all that fits). */
  private frameIds(ids: string[], animate: boolean): void {
    const boxes = ids.map((id) => this.boxes().get(id)).filter((b): b is Box => !!b);
    if (!boxes.length) return;
    if (this.avail().w < 700) {
      const all = bounds(boxes, 40);
      const one = this.scaleFor(all) >= NARROW_MIN_SCALE ? all : bounds([boxes[0]], 40);
      return this.frame(one, animate, 0.9, NARROW_MIN_SCALE);
    }
    // Never zoom out further than the whole map needs, and never closer than comfortable.
    const fitAll = this.scaleFor(this.world());
    const r = bounds(boxes, 56);
    const s = Math.max(Math.min(this.scaleFor(r), AUTO_MAX_SCALE), Math.min(fitAll, AUTO_MAX_SCALE));
    this.frame(r, animate, s, s);
  }

  private avail(): { w: number; h: number } {
    const ins = this.insets();
    const { w, h } = this.sz();
    return { w: Math.max(w - ins.left - ins.right, 120), h: Math.max(h - ins.top - ins.bottom, 120) };
  }

  private scaleFor(r: { w: number; h: number }): number {
    const a = this.avail();
    return Math.min(a.w / r.w, a.h / r.h);
  }

  /** Point the camera so `r` is centred in the area the floating panels don't cover. */
  private frame(r: { x: number; y: number; w: number; h: number }, animate: boolean, maxScale = Infinity, minScale = 0): void {
    const ins = this.insets();
    const { w, h } = this.sz();
    const a = this.avail();
    const s = Math.max(Math.min(this.scaleFor(r), maxScale), minScale);
    const cx = r.x + r.w / 2;
    const cy = r.y + r.h / 2;
    this.moveTo({ x: cx - (ins.left + a.w / 2) / s, y: cy - (ins.top + a.h / 2) / s, w: w / s, h: h / s }, animate);
  }

  private moveTo(target: ViewBox, animate: boolean): void {
    this.cancelTween();
    const reduce = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!animate || reduce || typeof requestAnimationFrame !== 'function') {
      this.vb.set(target);
      return;
    }
    const from = this.vb();
    const t0 = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - t0) / CAMERA_MS);
      const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      this.vb.set({
        x: from.x + (target.x - from.x) * e,
        y: from.y + (target.y - from.y) * e,
        w: from.w + (target.w - from.w) * e,
        h: from.h + (target.h - from.h) * e,
      });
      this.raf = t < 1 ? requestAnimationFrame(step) : null;
    };
    this.raf = requestAnimationFrame(step);
  }

  private cancelTween(): void {
    if (this.raf !== null && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(this.raf);
    this.raf = null;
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

  protected hideHint(): void {
    this.hint.set(false);
    rememberHintSeen();
  }

  protected onDown(e: PointerEvent): void {
    if (this.hint()) this.hideHint();
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()];
      this.pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), vb: this.vb() };
      this.drag = null;
      this.dragging.set(false);
      return;
    }
    if ((e.target as Element | null)?.closest?.('.node')) return;
    this.cancelTween();
    this.drag = { px: e.clientX, py: e.clientY, vb: this.vb(), moved: false };
    (e.currentTarget as Element | null)?.setPointerCapture?.(e.pointerId);
  }

  protected onMove(e: PointerEvent): void {
    if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.pinch && this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d > 0) {
        const v = this.pinch.vb;
        const f = clamp(this.pinch.d / d, MIN_VIEW_W / v.w, (this.world().w * 2.2) / v.w);
        const cx = v.x + v.w / 2;
        const cy = v.y + v.h / 2;
        this.vb.set({ x: cx - (v.w * f) / 2, y: cy - (v.h * f) / 2, w: v.w * f, h: v.h * f });
        this.suppressClick = true;
      }
      return;
    }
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
    this.pointers.delete(e.pointerId);
    if (this.pinch) {
      if (this.pointers.size < 2) {
        this.pinch = null;
        setTimeout(() => (this.suppressClick = false));
      }
      return;
    }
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
    const world = this.world();
    const k = Math.max(world.w / r.width, world.h / r.height);
    const ox = (r.width - world.w / k) / 2;
    const oy = (r.height - world.h / k) / 2;
    const x = world.x + (e.clientX - r.left - ox) * k;
    const y = world.y + (e.clientY - r.top - oy) * k;
    const v = this.vb();
    this.cancelTween();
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
    const ox = (r.width - v.w / k) / 2;
    const oy = (r.height - v.h / k) / 2;
    return { x: v.x + (cx - r.left - ox) * k, y: v.y + (cy - r.top - oy) * k };
  }
}

function prefersReducedMotion(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round(n: number): number {
  return Math.round(n * 10) / 10;
}

const HINT_KEY = 'explainify.explorer.hint';

function hintSeen(): boolean {
  try {
    return localStorage.getItem(HINT_KEY) === 'seen';
  } catch {
    return false;
  }
}

function rememberHintSeen(): void {
  try {
    localStorage.setItem(HINT_KEY, 'seen');
  } catch {
    // Storage may be blocked: the tip then simply returns on the next visit.
  }
}
