import { Component, DestroyRef, ElementRef, computed, inject, input, signal } from '@angular/core';
import { Provenance, ProvenanceKind } from '../../../shared/components/provenance/provenance';

/** Each learning path's colour (a hue), so a concept carries its path's identity everywhere. */
export const PATH_HUES: Record<number, number> = { 1: 262, 2: 205, 3: 152, 4: 28, 5: 330 };
export const hueOf = (path: number) => PATH_HUES[path] ?? 220;

/** True when the visitor asked for less motion: animations then show their end state, and nothing autoplays. */
export function prefersReducedMotion(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/**
 * A step counter for a short animation: plays through `count` steps (looping), or stays on the
 * last one when motion is reduced. The learner can always pause and step by hand.
 */
export function stepper(count: () => number, ms = 1400) {
  const reduced = prefersReducedMotion();
  const step = signal(reduced ? Math.max(0, count() - 1) : 0);
  const playing = signal(!reduced);
  const timer = setInterval(() => {
    if (playing()) step.set((step() + 1) % Math.max(1, count()));
  }, ms);
  inject(DestroyRef).onDestroy(() => clearInterval(timer));
  return {
    step,
    playing,
    reduced,
    toggle: () => playing.set(!playing()),
    go: (i: number) => {
      playing.set(false);
      step.set(Math.min(Math.max(0, i), count() - 1));
    },
  };
}

/** Where a recorded example came from: when, at which commit, with which models, on what machine. */
export interface RecordedMetaData {
  recordedOn: string;
  commit: string;
  models: Record<string, string>;
  machine: string;
  generator: string;
}

/** The header of every lab block: a title, and exactly one provenance label. */
@Component({
  selector: 'app-lab-head',
  imports: [Provenance],
  template: `
    <div class="lab-head">
      <h3>{{ title() }}</h3>
      <app-provenance [kind]="kind()" [detail]="detail()" />
    </div>
    @if (meta(); as m) {
      <p class="lab-meta">
        Recorded {{ m.recordedOn }} at commit <code>{{ m.commit }}</code> on {{ m.machine }}, with
        @for (e of models(); track e[0]; let last = $last) {<code>{{ e[1] }}</code>{{ last ? '' : ', ' }}}
        · by <code>{{ m.generator }}</code>
      </p>
    }
  `,
  styles: `
    :host { display: block; }
    .lab-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2); }
    h3 { margin: 0; font-size: var(--text-base); }
    .lab-meta { margin: var(--space-1) 0 0; font-size: var(--text-xs); color: var(--ink-muted); overflow-wrap: anywhere; }
  `,
})
export class LabHead {
  readonly title = input.required<string>();
  readonly kind = input.required<ProvenanceKind>();
  readonly detail = input<string | null>(null);
  readonly meta = input<RecordedMetaData | null>(null);
  protected readonly models = computed(() => Object.entries(this.meta()?.models ?? {}));
}

/**
 * A diagram you can zoom and pan: buttons (and keyboard + / − / 0 when focused), pinch-free
 * dragging with one finger or the mouse. Wide diagrams stay readable on a phone.
 */
@Component({
  selector: 'app-zoom-pan',
  template: `
    <div class="zp-tools" role="group" aria-label="Zoom">
      <button type="button" (click)="zoom(1.25)" aria-label="Zoom in">+</button>
      <button type="button" (click)="zoom(0.8)" aria-label="Zoom out">−</button>
      <button type="button" (click)="reset()" aria-label="Reset zoom">⟲</button>
    </div>
    <div
      class="zp-view"
      tabindex="0"
      [attr.aria-label]="label() + ' (use + and − to zoom, arrow keys to move)'"
      role="group"
      (pointerdown)="down($event)"
      (pointermove)="move($event)"
      (pointerup)="up($event)"
      (pointercancel)="up($event)"
      (keydown)="key($event)"
    >
      <div class="zp-inner" [style.transform]="transform()"><ng-content /></div>
    </div>
  `,
  styles: `
    :host { display: block; position: relative; }
    .zp-tools { position: absolute; top: 6px; right: 6px; z-index: 1; display: flex; gap: 4px; }
    .zp-tools button { width: 32px; height: 32px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); color: var(--ink); font: inherit; font-weight: 700; cursor: pointer; }
    .zp-view { overflow: hidden; border-radius: var(--radius-sm); touch-action: none; cursor: grab; }
    .zp-view:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
    .zp-inner { transform-origin: 0 0; }
  `,
})
export class ZoomPan {
  readonly label = input('Diagram');
  private readonly scale = signal(1);
  private readonly x = signal(0);
  private readonly y = signal(0);
  private drag: { id: number; x: number; y: number } | null = null;
  private readonly host = inject(ElementRef<HTMLElement>);
  protected readonly transform = computed(() => `translate(${this.x()}px, ${this.y()}px) scale(${this.scale()})`);

  protected zoom(f: number): void {
    const s = Math.min(3, Math.max(1, this.scale() * f));
    if (s === 1) this.reset();
    else this.scale.set(s);
  }

  protected reset(): void {
    this.scale.set(1);
    this.x.set(0);
    this.y.set(0);
  }

  protected down(e: PointerEvent): void {
    if (this.scale() === 1) return;
    this.drag = { id: e.pointerId, x: e.clientX - this.x(), y: e.clientY - this.y() };
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
  }

  protected move(e: PointerEvent): void {
    if (!this.drag || this.drag.id !== e.pointerId) return;
    this.setPan(e.clientX - this.drag.x, e.clientY - this.drag.y);
  }

  protected up(e: PointerEvent): void {
    if (this.drag?.id === e.pointerId) this.drag = null;
  }

  protected key(e: KeyboardEvent): void {
    const moves: Record<string, [number, number]> = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] };
    if (e.key === '+' || e.key === '=') this.zoom(1.25);
    else if (e.key === '-') this.zoom(0.8);
    else if (e.key === '0') this.reset();
    else if (moves[e.key] && this.scale() > 1) this.setPan(this.x() + moves[e.key][0], this.y() + moves[e.key][1]);
    else return;
    e.preventDefault();
  }

  /** Keeps the diagram covering the view: it can't be dragged off into empty space. */
  private setPan(x: number, y: number): void {
    const el = this.host.nativeElement as HTMLElement;
    const w = el.clientWidth;
    const h = el.clientHeight;
    const s = this.scale();
    this.x.set(Math.min(0, Math.max(w - w * s, x)));
    this.y.set(Math.min(0, Math.max(h - h * s, y)));
  }
}

/** Formats a number the way the labs show scores. */
export function fmt(n: number | null | undefined, digits = 3): string {
  return n === null || n === undefined ? '—' : n.toFixed(digits);
}
