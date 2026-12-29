import { Component, computed, signal } from '@angular/core';
import { LabHead, fmt, stepper } from '../lab-kit';
import { RETRIEVAL, highlight, passage } from './retrieval-data';
import type { Lab } from '.';

@Component({
  selector: 'app-bm25-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Two searchers, one question" kind="recorded" detail="real BM25 index and embedding model" [meta]="meta" />
      <div class="chips" role="group" aria-label="Question">
        @for (q of contrast; track q.id) {
          <button type="button" class="chip" [attr.aria-pressed]="q.id === query().id" (click)="pick(q.id)">{{ q.question }}</button>
        }
      </div>
      <p class="note">{{ query().why }}</p>
      <div class="grid2">
        <section class="stage lane" aria-label="Keyword search">
          <h4>🔎 Keyword search (BM25)</h4>
          <p class="chips" [style.opacity]="play.step() >= 1 ? 1 : 0.3">
            @for (t of query().bm25Terms; track t) { <span class="tok">{{ t }}</span> }
          </p>
          <ol class="rows" [style.opacity]="play.step() >= 2 ? 1 : 0.15">
            @for (r of query().bm25.slice(0, 3); track r[0]; let i = $index) {
              <li class="row" [class.hot]="i === 0">
                <span class="rank">{{ r[0] }}</span>
                <span class="txt">
                  @for (h of hl(r[0]); track $index) { @if (h.hit) { <mark>{{ h.text }}</mark> } @else { {{ h.text }} } }
                </span>
                <span class="num">{{ fmt(r[1], 2) }}</span>
              </li>
            } @empty { <li class="row bad"><span class="txt">No passage shares a word with the question.</span></li> }
          </ol>
        </section>
        <section class="stage lane" aria-label="Meaning search">
          <h4>🧭 Meaning search (dense)</h4>
          <p class="chips" [style.opacity]="play.step() >= 1 ? 1 : 0.3"><span class="tok">384 numbers for the whole question</span></p>
          <ol class="rows" [style.opacity]="play.step() >= 2 ? 1 : 0.15">
            @for (r of query().dense.slice(0, 3); track r[0]; let i = $index) {
              <li class="row" [class.hot]="i === 0">
                <span class="rank">{{ r[0] }}</span>
                <span class="txt">{{ text(r[0]) }}</span>
                <span class="num">{{ fmt(r[1], 2) }}</span>
              </li>
            }
          </ol>
        </section>
      </div>
      <div class="play">
        <button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button>
        <span class="dots">
          @for (n of ['Question', 'Read it', 'Results']; track n; let i = $index) {
            <button type="button" [class.on]="i === play.step()" (click)="play.go(i)">{{ i + 1 }}</button>
          }
        </span>
      </div>
      <p class="note">Highlighted words are the ones whose BM25 term matches the question’s terms.</p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `h4 { margin: 0 0 var(--space-2); } .lane .rows, .lane .chips { transition: opacity 0.4s; } mark { background: var(--warning-soft); color: inherit; border-radius: 3px; }`,
})
export class Bm25Visual {
  protected readonly meta = RETRIEVAL.meta;
  protected readonly contrast = RETRIEVAL.queries.filter((q) => q.id === 'q-code' || q.id === 'q-paraphrase');
  protected readonly id = signal('q-code');
  protected readonly query = computed(() => RETRIEVAL.queries.find((q) => q.id === this.id())!);
  protected readonly play = stepper(() => 3, 1500);
  protected readonly fmt = fmt;
  protected pick(id: string): void {
    this.id.set(id);
    if (!this.play.reduced) this.play.step.set(0);
  }
  protected text(id: string): string {
    return passage(id).text;
  }
  protected hl(id: string) {
    return highlight(passage(id).text, this.query().bm25Terms);
  }
}

@Component({
  selector: 'app-bm25-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Where each passage ranks" kind="recorded" detail="every handbook passage, both searches" [meta]="meta" />
      <select aria-label="Question" (change)="id.set($any($event.target).value)">
        @for (q of queries; track q.id) { <option [value]="q.id" [selected]="q.id === id()">{{ q.question }}</option> }
      </select>
      <p class="note">Search terms: @for (t of query().bm25Terms; track t) { <code>{{ t }}</code> } · {{ query().why }}</p>
      <ul class="table" aria-label="Ranks in both searches">
        <li class="tr th" aria-hidden="true"><span>Passage</span><span>Keyword</span><span>Meaning</span></li>
        @for (r of table(); track r.id) {
          <li>
            <button type="button" class="tr" [class.on]="open() === r.id" (click)="open.set(open() === r.id ? null : r.id)" [attr.aria-expanded]="open() === r.id">
              <span class="txt"><strong>{{ r.id }}</strong> {{ r.text.slice(0, 60) }}…</span>
              <span class="num">{{ r.bm25 ? 'keyword #' + r.bm25.rank + ' · ' + fmt(r.bm25.score, 2) : 'keyword: not found' }}</span>
              <span class="num">meaning #{{ r.dense.rank }} · {{ fmt(r.dense.score, 2) }}</span>
            </button>
            @if (open() === r.id) {
              <p class="full">@for (h of hl(r.id); track $index) { @if (h.hit) { <mark>{{ h.text }}</mark> } @else { {{ h.text }} } }</p>
            }
          </li>
        }
      </ul>
      <p class="note">
        Keyword scores are unbounded counts-and-rarity numbers; meaning scores are cosine similarities between −1 and 1.
        They can’t be added together directly, which is why the next concept fuses ranks instead.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .table { display: grid; gap: 4px; margin: 0; padding: 0; list-style: none; }
    .tr { display: grid; width: 100%; grid-template-columns: minmax(0, 1fr) 9.5em 9.5em; gap: var(--space-2); align-items: center; min-height: 44px; padding: 6px var(--space-2); border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--surface); color: inherit; font: inherit; text-align: left; cursor: pointer; }
    .tr.th { border: 0; background: none; font-size: var(--text-xs); font-weight: 700; color: var(--ink-muted); cursor: default; }
    .tr.on { border-color: hsl(var(--hue) 60% 50%); }
    .full { margin: 0 0 var(--space-2); padding: var(--space-2) var(--space-3); font-size: 13px; }
    mark { background: var(--warning-soft); color: inherit; border-radius: 3px; }
    @media (max-width: 560px) { .tr { grid-template-columns: 1fr; gap: 2px; } .tr.th { display: none; } }
  `,
})
export class Bm25Experiment {
  protected readonly meta = RETRIEVAL.meta;
  protected readonly queries = RETRIEVAL.queries;
  protected readonly fmt = fmt;
  protected readonly id = signal('q-paraphrase');
  protected readonly open = signal<string | null>(null);
  protected readonly query = computed(() => RETRIEVAL.queries.find((q) => q.id === this.id())!);
  protected readonly table = computed(() => {
    const q = this.query();
    return q.dense.map(([id, score], i) => {
      const b = q.bm25.findIndex((x) => x[0] === id);
      return { id, text: passage(id).text, dense: { rank: i + 1, score }, bm25: b === -1 ? null : { rank: b + 1, score: q.bm25[b][1] } };
    });
  });
  protected hl(id: string) {
    return highlight(passage(id).text, this.query().bm25Terms);
  }
}

export const LAB: Lab = { visual: Bm25Visual, experiment: Bm25Experiment };
