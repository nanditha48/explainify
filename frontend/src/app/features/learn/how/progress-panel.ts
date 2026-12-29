import { Component, computed, inject, input, signal } from '@angular/core';
import { ConceptSummary } from '../catalogue.model';
import { LearningProgress } from '../progress';

/**
 * Your progress, in words: how many ideas are explored and understood, what the two mean, and a
 * control that forgets it (after asking once). Counts only the concepts the catalogue knows.
 */
@Component({
  selector: 'app-progress-panel',
  template: `
    <section class="panel" aria-labelledby="h-progress">
      <div class="counts">
        <h2 id="h-progress">Your progress</h2>
        <p class="nums" aria-live="polite">
          <span class="n explored"
            ><b>{{ counts().explored }}</b> of {{ concepts().length }} explored</span
          >
          <span class="n understood"
            ><b>{{ counts().understood }}</b> understood</span
          >
        </p>
        <div class="bar" aria-hidden="true">
          <span class="fill-explored" [style.width.%]="pct().explored"></span>
          <span class="fill-understood" [style.width.%]="pct().understood"></span>
        </div>
      </div>
      <ul class="legend">
        <li>
          <span class="mark explored" aria-hidden="true"></span
          ><span><b>Explored</b> means you opened it.</span>
        </li>
        <li>
          <span class="mark understood" aria-hidden="true">✓</span
          ><span><b>Understood</b> means you said you’ve got it, at the end of the idea.</span>
        </li>
      </ul>
      <p class="note">
        Nothing is locked: open any idea in any order. Progress stays in this browser, with no
        account.
      </p>
      @if (counts().explored) {
        <p class="clear">
          @if (confirming()) {
            <span role="alert">Forget your progress in this browser?</span>
            <button type="button" class="btn btn-secondary danger" (click)="clear()">
              Yes, clear it
            </button>
            <button type="button" class="btn btn-secondary" (click)="confirming.set(false)">
              Keep it
            </button>
          } @else {
            <button type="button" class="link" (click)="confirming.set(true)">
              Clear my progress
            </button>
          }
        </p>
      }
    </section>
  `,
  styleUrl: './progress-panel.scss',
})
export class ProgressPanel {
  private readonly progress = inject(LearningProgress);
  readonly concepts = input.required<ConceptSummary[]>();
  protected readonly confirming = signal(false);

  protected readonly counts = computed(() => {
    const explored = this.progress.explored();
    const understood = this.progress.understood();
    const ids = this.concepts().map((c) => c.id);
    return {
      explored: ids.filter((id) => explored.has(id)).length,
      understood: ids.filter((id) => understood.has(id)).length,
    };
  });
  protected readonly pct = computed(() => {
    const n = this.concepts().length || 1;
    return {
      explored: (100 * this.counts().explored) / n,
      understood: (100 * this.counts().understood) / n,
    };
  });

  protected clear(): void {
    this.progress.clear();
    this.confirming.set(false);
  }
}
