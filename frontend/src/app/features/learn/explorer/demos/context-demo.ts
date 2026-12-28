import { Component, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

const FOUND = [
  { text: 'Some bacteria carry genes that make antibiotics useless.', page: 4, keep: 'relevant' },
  { text: 'Some bacteria carry genes that make antibiotics useless.', page: 9, keep: 'repeat' },
  { text: 'Bacteria share resistance genes with each other.', page: 5, keep: 'relevant' },
  { text: 'The rule of 72 estimates how money doubles.', page: 12, keep: 'not relevant' },
];

/** Illustration: only relevant, non-repeated passages are numbered into the AI's instructions. */
@Component({
  selector: 'app-context-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Giving information to the Brain</p><app-provenance kind="illustration" /></div>
      <ul class="rows">
        @for (p of found; track $index) {
          <li class="row" [class.good]="built() && p.keep === 'relevant'" [class.off]="built() && p.keep !== 'relevant'">
            <span>{{ p.text }} <span class="score">p. {{ p.page }}</span></span>
            @if (built()) { <span class="score">{{ p.keep === 'relevant' ? 'kept' : p.keep === 'repeat' ? 'dropped: a repeat' : 'dropped: not relevant' }}</span> }
          </li>
        }
      </ul>
      <button type="button" class="go" (click)="built.set(!built())">{{ built() ? 'Start again' : 'Build the instructions' }}</button>
      @if (built()) {
        <pre class="box prompt">Answer only from the sources below and cite them.
&lt;source id="1" page="4"&gt; Some bacteria carry genes … &lt;/source&gt;
&lt;source id="2" page="5"&gt; Bacteria share resistance genes … &lt;/source&gt;
Question: Why do bacteria survive antibiotics?</pre>
      }
      <p class="note">
        This is “retrieval-augmented generation” (RAG): the Brain doesn't know your PDF, so the passages are pasted
        into its instructions, numbered so it can cite them. Text from the PDF is marked as data, so instructions
        hidden inside a PDF aren't obeyed. Sample passages; the real instructions are longer.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class ContextDemo {
  protected readonly found = FOUND;
  protected readonly built = signal(false);
}
