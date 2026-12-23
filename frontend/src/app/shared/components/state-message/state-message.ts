import { Component, input } from '@angular/core';

/**
 * Reusable empty / error state: an icon, a title, a message, and projected actions
 * (put buttons or links between the tags; <ng-content> renders them).
 */
@Component({
  selector: 'app-state-message',
  template: `
    <section class="state" [attr.role]="tone() === 'error' ? 'alert' : null">
      <div class="icon" [class.error]="tone() === 'error'" aria-hidden="true">{{ icon() }}</div>
      <h2 class="title">{{ title() }}</h2>
      <p class="message">{{ message() }}</p>
      <div class="actions"><ng-content /></div>
    </section>
  `,
  styles: `
    .state {
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
      gap: var(--space-3);
      padding: var(--space-12) var(--space-6);
      border: 1px dashed var(--border);
      border-radius: var(--radius-lg);
      background: var(--surface);
    }
    .icon {
      display: grid;
      place-items: center;
      width: 56px;
      height: 56px;
      border-radius: 50%;
      background: var(--accent-soft);
      font-size: 1.5rem;
      &.error {
        background: var(--error-soft);
      }
    }
    .title {
      margin: 0;
      font-size: var(--text-xl);
    }
    .message {
      margin: 0;
      max-width: 44ch;
      color: var(--ink-muted);
    }
    .actions {
      display: flex;
      gap: var(--space-3);
      margin-top: var(--space-2);
    }
  `,
})
export class StateMessage {
  readonly icon = input('✨');
  readonly title = input.required<string>();
  readonly message = input('');
  readonly tone = input<'neutral' | 'error'>('neutral');
}
