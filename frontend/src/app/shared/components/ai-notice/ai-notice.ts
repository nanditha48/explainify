import { Component, input } from '@angular/core';

/**
 * Honest labelling for AI output, the Phase 2 counterpart of SampleNotice: the learner should know
 * a model wrote this, which one, and that it can be wrong.
 */
@Component({
  selector: 'app-ai-notice',
  template: `
    <p class="notice" role="note">
      <span class="badge">AI</span>
      <span>
        Generated on this computer by
        @if (model()) {
          <strong>{{ model() }}</strong>
        } @else {
          a local model
        }
        via Ollama. AI can make mistakes, so double-check anything important.
      </span>
    </p>
  `,
  styles: `
    .notice {
      display: flex;
      align-items: center;
      gap: var(--space-3);
      margin: 0;
      padding: var(--space-3) var(--space-4);
      border-radius: var(--radius-md);
      background: var(--accent-soft);
      color: var(--ink-muted);
      font-size: var(--text-sm);
    }
    .badge {
      flex-shrink: 0;
      padding: 2px var(--space-2);
      border-radius: 999px;
      background: var(--accent);
      color: var(--accent-soft);
      font-size: var(--text-xs);
      font-weight: 700;
      letter-spacing: 0.04em;
    }
  `,
})
export class AiNotice {
  readonly model = input<string | undefined>();
}
