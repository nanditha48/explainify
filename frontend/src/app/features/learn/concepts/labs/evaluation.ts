import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/evaluation.json';
import { LabHead, fmt } from '../lab-kit';
import { dcgAtK, ndcgAtK, reciprocalRank } from '../ports/metrics';
import type { Lab } from '.';

type Metric = 'MRR' | 'nDCG@5' | 'P@1' | 'R@3';
interface Run { label: string; 'P@1': number; 'R@3': number; MRR: number; 'nDCG@5': number; latency_ms_mean: number; byKind: Record<string, number> }
const EVAL = data as unknown as { queries: number; source: string; runs: Run[] };
const METRICS: { id: Metric; say: string }[] = [
  { id: 'MRR', say: 'How high the first right passage is, on average (1 = always first).' },
  { id: 'nDCG@5', say: 'How well the top 5 is ordered, rewarding right passages near the top.' },
  { id: 'P@1', say: 'How often the very first result is right.' },
  { id: 'R@3', say: 'How often a right passage is somewhere in the top 3.' },
];

@Component({
  selector: 'app-eval-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Measuring each search method" kind="recorded" [detail]="'committed results, ' + queries + ' questions'" />
      <div class="chips" role="group" aria-label="Measure">
        @for (m of metrics; track m.id) {
          <button type="button" class="chip" [attr.aria-pressed]="m.id === metric()" (click)="metric.set(m.id)">{{ m.id }}</button>
        }
        <button type="button" class="chip" [attr.aria-pressed]="kind() === 'paraphrase'" (click)="kind.set(kind() ? null : 'paraphrase')">only reworded questions (MRR)</button>
      </div>
      <p class="note">{{ kind() ? 'MRR on questions that use different words from the document.' : say() }}</p>
      <ul class="rows" aria-label="Results by method">
        @for (r of rows(); track r.label) {
          <li class="row" [class.hot]="r.best">
            <span class="txt">{{ r.label }}</span>
            <span class="bar" style="flex: 2"><i [style.width.%]="r.value * 100"></i></span>
            <span class="num">{{ fmt(r.value, 3) }} · {{ r.ms }} ms</span>
          </li>
        }
      </ul>
      <p class="note">
        Each step is measured, not assumed: fusing keyword and meaning search beats either alone, and reranking adds
        the most, at the cost of time (the ms column, mean per question). From <code>{{ source }}</code>.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class EvalVisual {
  protected readonly fmt = fmt;
  protected readonly metrics = METRICS;
  protected readonly queries = EVAL.queries;
  protected readonly source = EVAL.source;
  protected readonly metric = signal<Metric>('MRR');
  protected readonly kind = signal<string | null>(null);
  protected readonly say = computed(() => METRICS.find((m) => m.id === this.metric())!.say);
  protected readonly rows = computed(() => {
    const k = this.kind();
    const vals = EVAL.runs.map((r) => (k ? r.byKind[k] : r[this.metric()]));
    const best = Math.max(...vals);
    return EVAL.runs.map((r, i) => ({ label: r.label, value: vals[i], ms: r.latency_ms_mean, best: vals[i] === best }));
  });
}

@Component({
  selector: 'app-eval-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Score a result list yourself" kind="copy" detail="reciprocal_rank() and ndcg_at_k()" />
      <p class="say">Tap the results that are right answers.</p>
      <ol class="rows" aria-label="Top 5 results">
        @for (r of relevant(); track $index; let i = $index) {
          <li>
            <button type="button" class="row slot" [class.good]="r" [attr.aria-pressed]="r" (click)="toggle(i)">
              <span class="rank">#{{ i + 1 }}</span>
              <span class="txt">{{ r ? 'right passage' : 'wrong passage' }}</span>
              <span class="num">counts × {{ fmt(discount(i), 2) }}</span>
            </button>
          </li>
        }
      </ol>
      <div class="controls">
        <label>Right passages in the document {{ available() }}
          <input type="range" [min]="Math.max(1, marked())" max="5" [value]="available()" (input)="available.set(+$any($event.target).value)" aria-label="Right passages that exist" />
        </label>
      </div>
      <div class="grid2" aria-live="polite">
        <div class="stage"><p class="note">Reciprocal rank</p><p class="big">{{ fmt(rr(), 3) }}</p><p class="note">1 ÷ the place of the first right one.</p></div>
        <div class="stage"><p class="note">nDCG@5</p><p class="big">{{ fmt(ndcg(), 3) }}</p><p class="note">DCG {{ fmt(dcg(), 3) }} ÷ best possible {{ fmt(ideal(), 3) }}.</p></div>
      </div>
      <p class="note">MRR is the average reciprocal rank over all questions; the evaluation averages nDCG the same way.</p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `.slot { width: 100%; color: inherit; font: inherit; text-align: left; cursor: pointer; } ol.rows { list-style: none; }`,
})
export class EvalExperiment {
  protected readonly fmt = fmt;
  protected readonly relevant = signal([false, true, false, true, false]);
  protected readonly available = signal(2);
  protected readonly Math = Math;
  protected readonly marked = computed(() => this.relevant().filter(Boolean).length);
  protected readonly rr = computed(() => reciprocalRank(this.relevant()));
  protected readonly ndcg = computed(() => ndcgAtK(this.relevant(), 5, this.available()));
  protected readonly dcg = computed(() => dcgAtK(this.relevant().map((r) => (r ? 1 : 0)), 5));
  protected readonly ideal = computed(() => dcgAtK(new Array(Math.min(5, this.available())).fill(1), 5));
  protected discount(i: number): number {
    return 1 / Math.log2(i + 2);
  }
  protected toggle(i: number): void {
    const r = [...this.relevant()];
    r[i] = !r[i];
    this.relevant.set(r);
    // A document can't have fewer right passages than the list already shows.
    if (this.marked() > this.available()) this.available.set(this.marked());
  }
}

export const LAB: Lab = { visual: EvalVisual, experiment: EvalExperiment };
