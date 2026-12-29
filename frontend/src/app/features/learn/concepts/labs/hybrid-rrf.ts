import { Component, computed, signal } from '@angular/core';
import { LabHead, ZoomPan, fmt } from '../lab-kit';
import { reciprocalRankFusion } from '../ports/rrf';
import { RETRIEVAL, Query, passage } from './retrieval-data';
import type { Lab } from '.';

const ROW = 46;

/** Fuses a recorded query's two rankings, in production's order (dense, then BM25). */
export function fuse(q: Query, k: number, weights: { dense: number; bm25: number } | null = null): [string, number][] {
  return reciprocalRankFusion({ dense: q.dense.map((d) => d[0]), bm25: q.bm25.map((b) => b[0]) }, k, weights);
}

@Component({
  selector: 'app-rrf-visual',
  imports: [LabHead, ZoomPan],
  template: `
    <div class="lab">
      <app-lab-head title="Two rankings become one" kind="copy" detail="reciprocal_rank_fusion() on recorded rankings" />
      <div class="chips" role="group" aria-label="Question">
        @for (q of queries; track q.id) {
          <button type="button" class="chip" [attr.aria-pressed]="q.id === id()" (click)="id.set(q.id)">{{ q.question }}</button>
        }
      </div>
      <app-zoom-pan label="Lines joining each passage's place in the keyword, meaning and fused rankings">
        <svg [attr.viewBox]="'0 0 520 ' + height()" role="img" [attr.aria-label]="'Fused order: ' + fused().map(f => f[0]).join(', ')">
          <text x="60" y="16" text-anchor="middle" class="h">Keyword</text>
          <text x="260" y="16" text-anchor="middle" class="h">Fused</text>
          <text x="460" y="16" text-anchor="middle" class="h">Meaning</text>
          @for (l of links(); track l.id + l.side) {
            <path [attr.d]="l.d" class="ln" [class.left]="l.side === 'b'" />
          }
          @for (c of columns(); track c.key) {
            <g class="node" [style.--h]="c.hue">
              <rect [attr.x]="c.x - 40" [attr.y]="c.y - 15" width="80" height="30" rx="8" />
              <text [attr.x]="c.x" [attr.y]="c.y + 4" text-anchor="middle">{{ c.label }}</text>
            </g>
          }
        </svg>
      </app-zoom-pan>
      <p class="note">
        Each passage scores 1 / (60 + its rank) in every list it appears in, and the scores are added. A passage
        near the top of both lists beats one that is first in only one. Missing from a list? It gets nothing from it.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .h { font-size: 12px; font-weight: 700; }
    .ln { fill: none; stroke: hsl(205 65% 50% / 0.55); stroke-width: 2; }
    .ln.left { stroke: hsl(28 80% 50% / 0.55); }
    .node rect { fill: hsl(var(--h) 70% 55% / 0.16); stroke: hsl(var(--h) 60% 50%); }
    .node text { font-size: 12px; font-weight: 600; }
  `,
})
export class RrfVisual {
  protected readonly queries = RETRIEVAL.queries;
  protected readonly id = signal('q-paraphrase');
  private readonly q = computed(() => RETRIEVAL.queries.find((x) => x.id === this.id())!);
  protected readonly fused = computed(() => fuse(this.q(), RETRIEVAL.rrfK));
  protected readonly height = computed(() => 40 + this.fused().length * 40);
  private y(i: number): number {
    return 44 + i * 40;
  }
  protected readonly columns = computed(() => {
    const q = this.q();
    return [
      ...q.bm25.map((b, i) => ({ key: 'b' + b[0], x: 60, y: this.y(i), label: `${i + 1}. ${b[0]}`, hue: 28 })),
      ...this.fused().map((f, i) => ({ key: 'f' + f[0], x: 260, y: this.y(i), label: `${i + 1}. ${f[0]}`, hue: 262 })),
      ...q.dense.map((d, i) => ({ key: 'd' + d[0], x: 460, y: this.y(i), label: `${i + 1}. ${d[0]}`, hue: 205 })),
    ];
  });
  protected readonly links = computed(() => {
    const q = this.q();
    const at = new Map(this.fused().map((f, i) => [f[0], this.y(i)]));
    const curve = (x1: number, y1: number, x2: number, y2: number) => `M${x1} ${y1} C${(x1 + x2) / 2} ${y1}, ${(x1 + x2) / 2} ${y2}, ${x2} ${y2}`;
    return [
      ...q.bm25.map((b, i) => ({ id: b[0], side: 'b', d: curve(100, this.y(i), 220, at.get(b[0])!) })),
      ...q.dense.map((d, i) => ({ id: d[0], side: 'd', d: curve(420, this.y(i), 300, at.get(d[0])!) })),
    ];
  });
}

@Component({
  selector: 'app-rrf-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Tune the fusion" kind="copy" detail="reciprocal_rank_fusion(), checked against the Python" />
      <select aria-label="Question" (change)="id.set($any($event.target).value)">
        @for (q of queries; track q.id) { <option [value]="q.id" [selected]="q.id === id()">{{ q.question }}</option> }
      </select>
      <div class="controls">
        <label>k = {{ k() }} <input type="range" min="0" max="200" step="1" [value]="k()" (input)="k.set(+$any($event.target).value)" aria-label="k" /></label>
        <label>Keyword weight {{ wb().toFixed(1) }} <input type="range" min="0" max="2" step="0.1" [value]="wb()" (input)="wb.set(+$any($event.target).value)" aria-label="Keyword weight" /></label>
        <label>Meaning weight {{ wd().toFixed(1) }} <input type="range" min="0" max="2" step="0.1" [value]="wd()" (input)="wd.set(+$any($event.target).value)" aria-label="Meaning weight" /></label>
        <button type="button" class="chip" (click)="reset()">Explainify’s setting (k {{ realK }}, weights 1 and 1)</button>
      </div>
      <ol class="rows moving" [style.height.px]="rows().length * row" aria-label="Fused ranking" aria-live="polite">
        @for (r of rows(); track r.id) {
          <li class="row abs" [style.transform]="'translateY(' + r.pos * row + 'px)'" [class.hot]="r.pos === 0">
            <span class="rank">{{ r.pos + 1 }}</span>
            <span class="txt"><strong>{{ r.id }}</strong> {{ r.text }}</span>
            <span class="num">{{ r.parts }} = {{ fmt(r.score, 4) }}</span>
          </li>
        }
      </ol>
      <p class="note">
        With k near 0, a list’s first place dominates (1/1 against 1/2). With large k, every rank scores almost the
        same, so agreement between the lists decides. Explainify uses k = {{ realK }}, the value from the original paper.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .moving { position: relative; }
    .row.abs { position: absolute; left: 0; right: 0; top: 0; height: 40px; }
    .row .txt { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  `,
})
export class RrfExperiment {
  protected readonly row = ROW;
  protected readonly fmt = fmt;
  protected readonly realK = RETRIEVAL.rrfK;
  protected readonly queries = RETRIEVAL.queries;
  protected readonly id = signal('q-paraphrase');
  protected readonly k = signal(RETRIEVAL.rrfK);
  protected readonly wb = signal(1);
  protected readonly wd = signal(1);
  protected readonly rows = computed(() => {
    const q = RETRIEVAL.queries.find((x) => x.id === this.id())!;
    const fused = fuse(q, this.k(), { dense: this.wd(), bm25: this.wb() });
    const pos = new Map(fused.map((f, i) => [f[0], i]));
    const rankIn = (list: [string, number][], id: string) => list.findIndex((x) => x[0] === id) + 1;
    // Rows keep a fixed DOM order (by id), and move to their place: the reordering animates.
    return [...fused].sort((a, b) => a[0].localeCompare(b[0])).map(([id, score]) => {
      const rb = rankIn(q.bm25, id);
      const rd = rankIn(q.dense, id);
      const parts = [rb ? `kw #${rb}` : null, rd ? `mn #${rd}` : null].filter(Boolean).join(' + ');
      return { id, score, pos: pos.get(id)!, parts, text: passage(id).text };
    });
  });

  protected reset(): void {
    this.k.set(RETRIEVAL.rrfK);
    this.wb.set(1);
    this.wd.set(1);
  }
}

export const LAB: Lab = { visual: RrfVisual, experiment: RrfExperiment };
