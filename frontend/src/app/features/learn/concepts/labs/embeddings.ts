import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/embeddings.json';
import { LabHead, RecordedMetaData, ZoomPan, fmt } from '../lab-kit';
import type { Lab } from '.';

const E = data as unknown as { meta: RecordedMetaData; dimension: number; sentences: string[]; cosine: number[][]; head: number[][]; pca: [number, number][] };
const W = 760;
const H = 330;
const PAD = 30;
const LINE = 15;

/** Points from the real PCA, scaled to the picture, each with a label placed so labels never overlap. */
function scaled(): { x: number; y: number; ly: number }[] {
  const xs = E.pca.map((p) => p[0]);
  const ys = E.pca.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pts = E.pca.map(([x, y]) => ({ x: PAD + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * PAD - 190), y: PAD + ((y - y0) / (y1 - y0 || 1)) * (H - 2 * PAD), ly: 0 }));
  const placed: { x: number; y: number }[] = [];
  for (const i of pts.map((_, i) => i).sort((a, b) => pts[a].y - pts[b].y)) {
    let ly = pts[i].y + 4;
    while (placed.some((q) => Math.abs(q.y - ly) < LINE && Math.abs(q.x - pts[i].x) < 180)) ly += LINE;
    pts[i].ly = ly;
    placed.push({ x: pts[i].x, y: ly });
  }
  return pts;
}

const short = (s: string) => (s.length > 26 ? s.slice(0, 24) + '…' : s);

@Component({
  selector: 'app-embeddings-visual',
  imports: [LabHead, ZoomPan],
  template: `
    <div class="lab">
      <app-lab-head title="A map of meaning" kind="recorded" detail="real vectors, flattened from 384 numbers to 2" [meta]="meta" />
      <p class="say">Tap a sentence. Lines join it to the others; the thicker the line, the closer the meaning.</p>
      <app-zoom-pan label="Map of the sentences by meaning">
        <svg [attr.viewBox]="'0 0 ' + w + ' ' + (h + 30)" role="img" [attr.aria-label]="'Closest in meaning to “' + sentences[sel()] + '”: ' + nearest().join('; ')">
          @for (o of others(); track o.i) {
            <line [attr.x1]="pts[sel()].x" [attr.y1]="pts[sel()].y" [attr.x2]="pts[o.i].x" [attr.y2]="pts[o.i].y"
              [attr.stroke-width]="0.5 + Math.max(0, o.cos) * 6" [attr.stroke-opacity]="0.15 + Math.max(0, o.cos) * 0.8" class="link" />
          }
          @for (p of pts; track $index; let i = $index) {
            <g class="pt" [class.on]="i === sel()" [class.near]="nearIdx().includes(i)" (click)="sel.set(i)" (keydown.enter)="sel.set(i)" tabindex="0" role="button" [attr.aria-label]="sentences[i]">
              <circle [attr.cx]="p.x" [attr.cy]="p.y" r="12" class="hit" />
              <circle [attr.cx]="p.x" [attr.cy]="p.y" [attr.r]="i === sel() ? 8 : 6" />
              <line class="lead" [attr.x1]="p.x" [attr.y1]="p.y" [attr.x2]="p.x + 10" [attr.y2]="p.ly - 4" />
            </g>
          }
          <!-- Labels sit in their own layer above every dot, with a dark outline, so no dot covers a word. -->
          @for (p of pts; track $index; let i = $index) {
            <text class="lbl" aria-hidden="true" [attr.x]="p.x + 12" [attr.y]="p.ly" (click)="sel.set(i)">{{ short(sentences[i]) }}</text>
          }
        </svg>
      </app-zoom-pan>
      <p class="note">
        “The bike will not come out of the dock” and “I can’t release my bicycle from the station” share almost no
        words, yet their similarity is {{ cosine[0][1].toFixed(2) }}. The two “bank” sentences share their key word
        but not their meaning: {{ cosine[5][6].toFixed(2) }}. The map is a real projection (PCA) of the real vectors,
        but squashing 384 numbers into 2 loses detail, so points can look closer than they are: the similarity
        numbers are the truth.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .link { stroke: hsl(var(--hue) 65% 50%); }
    .pt { cursor: pointer; outline: none; }
    .pt circle:not(.hit) { fill: var(--ink-muted); transition: r 0.3s, fill 0.3s; }
    .pt .hit { fill: transparent; }
    .pt.near circle:not(.hit) { fill: var(--success); }
    .pt.on circle:not(.hit) { fill: hsl(var(--hue) 65% 50%); }
    .pt:focus-visible circle:not(.hit) { stroke: var(--accent); stroke-width: 3; }
    .lbl { font-size: 12px; cursor: pointer; paint-order: stroke; stroke: var(--surface, #14161c); stroke-width: 4px; stroke-linejoin: round; } .lead { stroke: var(--border); }
  `,
})
export class EmbeddingsVisual {
  protected readonly Math = Math;
  protected readonly w = W;
  protected readonly h = H;
  protected readonly meta = E.meta;
  protected readonly sentences = E.sentences;
  protected readonly cosine = E.cosine;
  protected readonly pts = scaled();
  protected readonly short = short;
  protected readonly sel = signal(0);
  protected readonly others = computed(() => E.cosine[this.sel()].map((cos, i) => ({ i, cos })).filter((o) => o.i !== this.sel()));
  protected readonly nearIdx = computed(() => [...this.others()].sort((a, b) => b.cos - a.cos).slice(0, 2).map((o) => o.i));
  protected readonly nearest = computed(() => this.nearIdx().map((i) => E.sentences[i]));
}

@Component({
  selector: 'app-embeddings-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Compare two sentences" kind="recorded" detail="all-MiniLM-L6-v2, cosine similarity" [meta]="meta" />
      <div class="grid2">
        @for (side of [0, 1]; track side) {
          <div class="stage">
            <select [attr.aria-label]="side ? 'Second sentence' : 'First sentence'" (change)="set(side, +$any($event.target).value)">
              @for (s of sentences; track $index) { <option [value]="$index" [selected]="$index === pair()[side]">{{ s }}</option> }
            </select>
            <p class="note">The first 8 of its {{ dim }} numbers:</p>
            <div class="vec" aria-hidden="true">
              @for (v of head[pair()[side]]; track $index) {
                <span class="cell" [style.--v]="v / maxAbs"><i></i><small>{{ v.toFixed(2) }}</small></span>
              }
            </div>
          </div>
        }
      </div>
      <div class="stage gauge" aria-live="polite">
        <span class="big">{{ fmt(cos(), 2) }}</span>
        <span class="bar" style="flex: 1"><i [style.width.%]="Math.max(0, cos()) * 100"></i></span>
        <span class="pill" [class.good]="cos() >= 0.5" [class.warn]="cos() < 0.5 && cos() >= 0.25">{{ verdict() }}</span>
      </div>
      <p class="note">
        Cosine similarity compares the directions of the two lists of numbers: 1 means the same direction (same
        meaning), around 0 means unrelated. Explainify embeds every chunk once when you upload, and the question
        when you ask, then looks for the chunks with the highest similarity.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .vec { display: grid; grid-template-columns: repeat(8, 1fr); gap: 3px; }
    .cell { display: grid; gap: 2px; justify-items: center; }
    .cell i { display: block; width: 100%; height: 34px; border-radius: 4px; background: hsl(calc(var(--v) * 60 + 205) 70% 55% / calc(0.2 + max(var(--v), calc(var(--v) * -1)) * 0.8)); }
    .cell small { font-size: 10px; color: var(--ink-muted); font-family: ui-monospace, Menlo, monospace; }
    .gauge { display: flex; align-items: center; gap: var(--space-3); flex-wrap: wrap; }
  `,
})
export class EmbeddingsExperiment {
  protected readonly Math = Math;
  protected readonly fmt = fmt;
  protected readonly meta = E.meta;
  protected readonly dim = E.dimension;
  protected readonly sentences = E.sentences;
  protected readonly head = E.head;
  protected readonly maxAbs = Math.max(...E.head.flat().map(Math.abs));
  protected readonly pair = signal<[number, number]>([0, 1]);
  protected readonly cos = computed(() => E.cosine[this.pair()[0]][this.pair()[1]]);
  protected readonly verdict = computed(() => (this.cos() >= 0.5 ? 'close in meaning' : this.cos() >= 0.25 ? 'somewhat related' : 'unrelated'));

  protected set(side: number, i: number): void {
    const p: [number, number] = [...this.pair()];
    p[side] = i;
    this.pair.set(p);
  }
}

export const LAB: Lab = { visual: EmbeddingsVisual, experiment: EmbeddingsExperiment };
