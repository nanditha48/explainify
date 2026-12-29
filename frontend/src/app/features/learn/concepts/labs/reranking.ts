import { Component, computed, signal } from '@angular/core';
import { LabHead, fmt, prefersReducedMotion } from '../lab-kit';
import { RETRIEVAL, passage } from './retrieval-data';
import type { Lab } from '.';

const ROW = 46;

@Component({
  selector: 'app-rerank-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Reading each pair closely" kind="illustration" detail="how a cross-encoder differs" />
      <div class="grid2">
        <div class="stage">
          <h4>Before: two separate summaries</h4>
          <div class="flow"><span class="box">question → 384 numbers</span><span class="box">passage → 384 numbers</span><span class="arrow">compare the numbers</span></div>
          <p class="note">Fast: passages are summarised once, at upload. But the two texts never “see” each other.</p>
        </div>
        <div class="stage">
          <h4>Reranker: one careful read</h4>
          <div class="flow"><span class="box joined">question + passage, read together</span><span class="arrow">one relevance score</span></div>
          <p class="note">Slower: one model run per pair, so Explainify only reranks the top candidates of the fused list.</p>
        </div>
      </div>
      <div class="funnel" aria-hidden="true">
        @for (n of [8, 5, 3, 1]; track n; let i = $index) {
          <span [style.width.%]="30 + n * 8.5" [style.--d]="i">{{ ['Fused candidates', 'Read in pairs', 'Reordered', 'Best first'][i] }}</span>
        }
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    h4 { margin: 0 0 var(--space-2); }
    .flow { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .box { padding: 6px 10px; border: 1px dashed var(--ink-muted); border-radius: 8px; background: var(--surface); font-size: 12px; }
    .box.joined { border-style: solid; border-color: hsl(var(--hue) 60% 50%); background: hsl(var(--hue) 70% 55% / 0.12); }
    .arrow { font-size: 12px; color: var(--ink-muted); } .arrow::before { content: '→ '; }
    .funnel { display: grid; justify-items: center; gap: 4px; }
    .funnel span { padding: 6px; border-radius: 8px; text-align: center; font-size: 12px; font-weight: 600; background: hsl(var(--hue) 70% 55% / calc(0.12 + var(--d) * 0.1)); animation: in 0.6s both; animation-delay: calc(var(--d) * 0.25s); }
    @keyframes in { from { opacity: 0; transform: translateY(-6px); } }
    @media (prefers-reduced-motion: reduce) { .funnel span { animation: none; } }
  `,
})
export class RerankVisual {}

@Component({
  selector: 'app-rerank-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Watch the reranker reorder" kind="recorded" detail="real cross-encoder scores" [meta]="meta" />
      <select aria-label="Question" (change)="pick($any($event.target).value)">
        @for (q of queries; track q.id) { <option [value]="q.id" [selected]="q.id === id()">{{ q.question }}</option> }
      </select>
      <div class="play">
        <button type="button" (click)="reranked.set(!reranked())" [attr.aria-pressed]="reranked()">
          {{ reranked() ? 'Show the fused order' : 'Rerank' }}
        </button>
        <span class="num">{{ reranked() ? 'cross-encoder order' : 'fused order (before reranking)' }}</span>
      </div>
      <ol class="rows moving" [style.height.px]="rows().length * row" aria-live="polite" aria-label="Ranking">
        @for (r of rows(); track r.id) {
          <li class="row abs" [style.transform]="'translateY(' + r.pos * row + 'px)'" [class.hot]="r.pos === 0">
            <span class="rank">{{ r.pos + 1 }}</span>
            <span class="txt"><strong>{{ r.id }}</strong> {{ r.text }}</span>
            <span class="num">{{ reranked() ? fmt(r.rerank, 2) : 'was #' + (r.fusedPos + 1) }}</span>
          </li>
        }
      </ol>
      <p class="note">
        Reranker scores are raw relevance scores (higher is more relevant; negative means the model thinks it’s
        unrelated). They are only compared with each other for the same question.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `.moving { position: relative; } .row.abs { position: absolute; left: 0; right: 0; top: 0; height: 40px; } .row .txt { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }`,
})
export class RerankExperiment {
  protected readonly row = ROW;
  protected readonly fmt = fmt;
  protected readonly meta = RETRIEVAL.meta;
  protected readonly queries = RETRIEVAL.queries;
  protected readonly id = signal('q-paraphrase');
  protected readonly reranked = signal(prefersReducedMotion());
  protected readonly rows = computed(() => {
    const q = RETRIEVAL.queries.find((x) => x.id === this.id())!;
    const fusedPos = new Map(q.fused.map((f, i) => [f[0], i]));
    const rerankPos = new Map(q.rerank.map((r, i) => [r[0], i]));
    const score = new Map(q.rerank);
    return [...q.fused].sort((a, b) => a[0].localeCompare(b[0])).map(([id]) => ({
      id, text: passage(id).text, fusedPos: fusedPos.get(id)!, rerank: score.get(id) ?? null,
      pos: this.reranked() ? (rerankPos.get(id) ?? fusedPos.get(id)!) : fusedPos.get(id)!,
    }));
  });

  protected pick(id: string): void {
    this.id.set(id);
    this.reranked.set(prefersReducedMotion());
  }
}

export const LAB: Lab = { visual: RerankVisual, experiment: RerankExperiment };
