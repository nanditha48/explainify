import { Component, computed } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

const K = 60;
const LISTS = { words: ['A', 'B', 'C'], meaning: ['C', 'A', 'D'] };

/**
 * The worked example from the docstring of backend/app/services/retrieval/rrf.py, computed with the
 * same formula Explainify uses: score = Σ 1 / (k + rank), k = 60.
 */
@Component({
  selector: 'app-fusion-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Combining search results</p><app-provenance kind="illustration" detail="Explainify's formula, k = 60" /></div>
      <div class="flowline">
        <div class="box"><strong>By words</strong><br />@for (x of lists.words; track x) {<span class="chip">{{ $index + 1 }}. {{ x }}</span> }</div>
        <div class="box"><strong>By meaning</strong><br />@for (x of lists.meaning; track x) {<span class="chip">{{ $index + 1 }}. {{ x }}</span> }</div>
        <span class="arrow" aria-hidden="true">→</span>
        <ol class="rows">
          @for (r of fused(); track r.id) {
            <li class="row"><span class="rank">{{ $index + 1 }}</span><strong>{{ r.id }}</strong><span class="score">{{ r.parts }} = {{ r.score.toFixed(5) }}</span></li>
          }
        </ol>
      </div>
      <p class="note">
        Each piece earns points for its place in each list: 1 ÷ (60 + its place). A piece both searches ranked high
        (A) wins, even though neither put it first on its own. Places are combined, not scores, because the two
        searches score on completely different scales. Sample pieces A–D, from the example in Explainify's code.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class FusionDemo {
  protected readonly lists = LISTS;
  protected readonly fused = computed(() => {
    const ids = [...new Set([...LISTS.words, ...LISTS.meaning])];
    return ids
      .map((id) => {
        const ranks = [LISTS.words.indexOf(id), LISTS.meaning.indexOf(id)].filter((i) => i >= 0).map((i) => i + 1);
        return { id, score: ranks.reduce((s, r) => s + 1 / (K + r), 0), parts: ranks.map((r) => `1/${K + r}`).join(' + ') };
      })
      .sort((a, b) => b.score - a.score);
  });
}
