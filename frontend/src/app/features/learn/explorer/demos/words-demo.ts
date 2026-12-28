import { Component, computed, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

const CHUNKS = [
  'Antibiotics kill bacteria or stop them from growing.',
  'Some bacteria carry genes that make antibiotics useless against them.',
  'The rule of 72 estimates how long money takes to double.',
  'Bacteria share resistance genes, so resistance spreads quickly.',
];
const STOP = new Set(['the', 'a', 'an', 'do', 'does', 'why', 'how', 'what', 'is', 'are', 'of', 'to', 'or', 'so', 'them']);

/** Illustration: searching by matching words, with rare words counting more. */
@Component({
  selector: 'app-words-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Finding matching words</p><app-provenance kind="illustration" /></div>
      <input type="text" aria-label="A question" [value]="q()" (input)="q.set($any($event.target).value)" maxlength="120" />
      <ol class="rows">
        @for (r of ranked(); track r.text) {
          <li class="row" [class.off]="!r.score">
            <span>
              @for (w of r.words; track $index) {
                @if (w.hit) { <mark>{{ w.text }}</mark> } @else { {{ w.text }} }
              }
            </span>
            <span class="score">{{ r.score ? r.score.toFixed(1) : 'no match' }}</span>
          </li>
        }
      </ol>
      <p class="note">
        Each matching word adds to a piece's score, and a word found in few pieces adds more than a word found
        everywhere. Explainify uses the BM25 formula for this, on all the pieces of your document. The scores here are
        a simplified version on four sample pieces.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class WordsDemo {
  protected readonly q = signal('Why do bacteria resist antibiotics?');
  protected readonly ranked = computed(() => {
    const terms = (this.q().toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((t) => !STOP.has(t));
    const stem = (w: string) => w.toLowerCase().replace(/(ance|ant|s)$/, '');
    const qs = new Set(terms.map(stem));
    const df = new Map<string, number>();
    for (const c of CHUNKS) for (const t of new Set((c.toLowerCase().match(/[a-z0-9]+/g) ?? []).map(stem))) df.set(t, (df.get(t) ?? 0) + 1);
    return CHUNKS.map((text) => {
      const words = text.split(/(\s+)/).map((w) => ({ text: w, hit: qs.has(stem(w.replace(/[^A-Za-z0-9]/g, ''))) && !!w.trim() }));
      const hits = new Set(words.filter((w) => w.hit).map((w) => stem(w.text.replace(/[^A-Za-z0-9]/g, ''))));
      const score = [...hits].reduce((s, t) => s + Math.log(1 + CHUNKS.length / (df.get(t) ?? 1)), 0);
      return { text, words, score };
    }).sort((a, b) => b.score - a.score);
  });
}
