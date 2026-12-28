import { Component, computed, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

/** Illustration: text is read in small pieces ("tokens"), not whole sentences. */
@Component({
  selector: 'app-tokens-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Breaking text into pieces</p><app-provenance kind="illustration" /></div>
      <input type="text" aria-label="A sentence to split" [value]="text()" (input)="text.set($any($event.target).value)" maxlength="160" />
      <ul class="chips" aria-label="Pieces">
        @for (t of tokens(); track $index) {
          <li class="chip" [style.--h]="($index * 47) % 360">{{ t }}</li>
        }
      </ul>
      <p class="note">
        {{ tokens().length }} pieces. A language model reads and writes text as pieces like these, called
        <strong>tokens</strong>: common words are one piece, rare or long words several. The longer the instructions,
        the more tokens, and the longer the Brain takes. This splitting only shows the idea; llama3.1 uses its own
        tokenizer with a vocabulary of about 128,000 pieces, so its real pieces differ.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class TokensDemo {
  protected readonly text = signal('Explainify understands unbelievably tricky questions!');
  protected readonly tokens = computed(() =>
    (this.text().match(/[A-Za-z]+|\d+|[^\sA-Za-z\d]/g) ?? []).flatMap((w) =>
      w.length <= 6 ? [w] : (w.match(/.{1,5}/g) ?? [w]),
    ),
  );
}
