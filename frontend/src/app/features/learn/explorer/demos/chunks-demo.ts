import { Component, computed, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

const SAMPLE =
  'Bacteria can survive antibiotics when they carry resistance genes. Some pump the drug out of the cell. Others break the drug apart before it can act. Resistance spreads when bacteria share genes with each other.';

/** Illustration: a document cut into overlapping pieces. */
@Component({
  selector: 'app-chunks-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Cutting a page into pieces</p><app-provenance kind="illustration" /></div>
      <label>Piece size: {{ size() }} characters
        <input type="range" min="60" max="160" step="10" [value]="size()" (input)="size.set(+$any($event.target).value)" />
      </label>
      <ul class="rows">
        @for (c of chunks(); track $index) {
          <li class="row"><span class="rank">{{ $index + 1 }}</span><span><mark>{{ c.overlap }}</mark>{{ c.rest }}</span></li>
        }
      </ul>
      <p class="note">
        Each piece repeats the end of the one before it (highlighted), so a sentence cut in two still appears whole
        somewhere. Explainify uses pieces of 800 characters with 120 characters of overlap (<code>chunk_size</code>,
        <code>chunk_overlap</code>), and prefers to cut at the end of a sentence. This sample is shortened to fit.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class ChunksDemo {
  protected readonly size = signal(100);
  protected readonly chunks = computed(() => {
    const size = this.size();
    const overlap = Math.round(size * 0.15);
    const out: { overlap: string; rest: string }[] = [];
    for (let start = 0; start < SAMPLE.length; start += size - overlap) {
      const piece = SAMPLE.slice(start, start + size);
      const o = start === 0 ? 0 : overlap;
      out.push({ overlap: piece.slice(0, o), rest: piece.slice(o) });
      if (start + size >= SAMPLE.length) break;
    }
    return out;
  });
}
