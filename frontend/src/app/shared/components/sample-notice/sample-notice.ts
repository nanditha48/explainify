import { Component } from '@angular/core';

/** A visible, honest label for content that is placeholder data rather than AI output. */
@Component({
  selector: 'app-sample-notice',
  template: `
    <p class="notice" role="note">
      <span class="badge">Sample</span>
      <span> This is hand-written sample content (offline demo mode), not AI-generated. </span>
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
      background: var(--warning-soft);
      color: var(--warning-ink);
      font-size: var(--text-sm);
    }
    .badge {
      flex-shrink: 0;
      padding: 2px var(--space-2);
      border-radius: 999px;
      background: var(--warning-ink);
      color: var(--warning-soft);
      font-size: var(--text-xs);
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
  `,
})
export class SampleNotice {}
