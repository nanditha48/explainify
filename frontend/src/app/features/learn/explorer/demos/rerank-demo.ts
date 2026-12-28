import { Component, computed, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

/** Sample passages and hand-picked scores, based on the Phase 4 example in docs/phase4-retrieval.md. */
const SHORTLIST = [
  { text: 'Antibiotics do not work against viruses.', careful: 2.1 },
  { text: 'Antivirals such as oseltamivir treat some viral infections.', careful: 7.4 },
  { text: 'Bacteria can become resistant to antibiotics.', careful: -3.2 },
  { text: 'Viruses are much smaller than bacteria.', careful: -1.0 },
];

@Component({
  selector: 'app-rerank-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Choosing the best information</p><app-provenance kind="illustration" /></div>
      <p class="note">Question: “Which medicines work against viruses?”</p>
      <ol class="rows" [style.height.px]="shortlist.length * 44">
        @for (p of shortlist; track p.text) {
          <li class="row abs" [style.transform]="'translateY(' + position(p) * 44 + 'px)'" [class.good]="done() && position(p) === 0">
            <span class="rank">{{ position(p) + 1 }}</span><span>{{ p.text }}</span>
            @if (done()) { <span class="score">{{ p.careful.toFixed(1) }}</span> }
          </li>
        }
      </ol>
      <button type="button" class="go" (click)="done.set(!done())">{{ done() ? 'Back to the search order' : 'Read each one carefully' }}</button>
      <p class="note">
        The first searches compare the question and each passage separately, which is fast but rough: the top passage
        here shares the most words but doesn't answer the question. A careful model (a cross-encoder) reads the
        question and one passage together and gives a score. Explainify does this for the top 20 candidates. Passages
        and scores here are made up to show the idea.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class RerankDemo {
  protected readonly shortlist = SHORTLIST;
  protected readonly done = signal(false);
  private readonly order = computed(() =>
    this.done() ? [...SHORTLIST].sort((a, b) => b.careful - a.careful) : SHORTLIST,
  );
  protected position(p: (typeof SHORTLIST)[number]): number {
    return this.order().indexOf(p);
  }
}
