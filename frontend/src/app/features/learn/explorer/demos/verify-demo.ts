import { Component, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

const CLAIMS = [
  { claim: 'Some bacteria carry genes that resist antibiotics. [1]', source: 'Some bacteria carry genes that make antibiotics useless.', verdict: 'supported' },
  { claim: 'Resistance was discovered in 1928. [1]', source: 'Some bacteria carry genes that make antibiotics useless.', verdict: 'unsupported' },
  { claim: 'Bacteria never share genes. [2]', source: 'Bacteria share resistance genes with each other.', verdict: 'contradicted' },
] as const;

const SAY = {
  supported: 'Supported: the passage says this.',
  unsupported: 'Unsupported: the passage doesn’t say this either way.',
  contradicted: 'Contradicted: the passage says the opposite.',
};

/** Illustration: each claim of an answer is checked against the passage it cites. */
@Component({
  selector: 'app-verify-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Checking the answer</p><app-provenance kind="illustration" /></div>
      <ul class="rows">
        @for (c of claims; track $index) {
          <li>
            <button type="button" class="row claim" [class.good]="open().has($index) && c.verdict === 'supported'"
                    [class.bad]="open().has($index) && c.verdict !== 'supported'" (click)="toggle($index)" [attr.aria-expanded]="open().has($index)">
              <span>{{ c.claim }}</span>
            </button>
            @if (open().has($index)) {
              <p class="note">Passage: “{{ c.source }}” → <strong>{{ say[c.verdict] }}</strong></p>
            }
          </li>
        }
      </ul>
      <p class="note">
        Select each claim. Explainify splits an answer into claims and has a small model judge whether each cited
        passage supports it, contradicts it, or neither. If a claim fails, the answer is written once more with the
        problem pointed out; if it still fails, Explainify says the document doesn't support an answer. Sample claims.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class VerifyDemo {
  protected readonly claims = CLAIMS;
  protected readonly say = SAY;
  protected readonly open = signal(new Set<number>());
  protected toggle(i: number): void {
    const next = new Set(this.open());
    if (next.has(i)) next.delete(i);
    else next.add(i);
    this.open.set(next);
  }
}
