import { Component, computed, input } from '@angular/core';

/**
 * Where what's on screen comes from (docs/part2-redesign-spec.md §7). Every learning block shows
 * exactly one of these, so real execution, recorded runs, simulations and illustrations can't be
 * mistaken for one another.
 */
export type ProvenanceKind = 'code' | 'live' | 'recorded' | 'simulated' | 'illustration';

const LABELS: Record<ProvenanceKind, { label: string; title: string }> = {
  code: { label: 'In the code', title: 'A fact about Explainify’s source code.' },
  live: { label: 'Ran for you', title: 'Recorded while Explainify handled your own request.' },
  recorded: { label: 'Recorded run', title: 'A real run captured earlier with real models.' },
  simulated: { label: 'Simulated', title: 'Real Explainify code ran, but some inputs were scripted.' },
  illustration: { label: 'Illustration', title: 'A teaching picture, not measured data.' },
};

@Component({
  selector: 'app-provenance',
  template: `<span class="prov" [class]="'prov ' + kind()" [attr.title]="info().title">
    <span class="dot" aria-hidden="true"></span>{{ info().label }}@if (detail()) {<span class="detail"> · {{ detail() }}</span>}
  </span>`,
  styles: `
    .prov {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 2px var(--space-2);
      border-radius: 999px;
      font-size: var(--text-xs);
      font-weight: 600;
      white-space: nowrap;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
    }
    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
    }
    .live .dot { background: var(--success); }
    .recorded .dot { background: var(--accent); }
    .simulated { background: var(--warning-soft); color: var(--warning-ink); }
    .illustration .dot { background: var(--ink-muted); }
    .code .dot { background: var(--accent); }
    .detail { font-weight: 400; color: var(--ink-muted); }
  `,
})
export class Provenance {
  readonly kind = input.required<ProvenanceKind>();
  readonly detail = input<string | null>(null);
  protected readonly info = computed(() => LABELS[this.kind()]);
}
