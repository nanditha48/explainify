import { Component, input } from '@angular/core';
import { RouterLink } from '@angular/router';

export type HowTab = 'start' | 'paths';

/**
 * The top of every How AI works page: its name, the page heading and the section's tabs.
 * (The Playground tab joins them in U4, once there is a Playground page to open.)
 */
@Component({
  selector: 'app-how-header',
  imports: [RouterLink],
  template: `
    <header class="bar">
      <div class="title">
        <p class="eyebrow">How AI works</p>
        <h1>{{ heading() }}</h1>
      </div>
      <nav class="tabs" aria-label="How AI works">
        <a routerLink="/how-ai-works" [attr.aria-current]="current() === 'start' ? 'page' : null"
          >Start here</a
        >
        <a
          routerLink="/how-ai-works/paths"
          [attr.aria-current]="current() === 'paths' ? 'page' : null"
          >Paths</a
        >
      </nav>
    </header>
  `,
  styles: `
    .bar {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: var(--space-3) var(--space-8);
    }
    .eyebrow {
      margin: 0;
      font-size: var(--text-xs);
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent);
    }
    h1 {
      margin: 0;
      font-size: var(--text-2xl);
      line-height: 1.15;
    }
    .tabs {
      display: flex;
      gap: var(--space-1);
      padding: 4px;
      border-radius: 999px;
      background: var(--surface-muted);
      font-size: var(--text-sm);
      font-weight: 600;
    }
    .tabs a {
      padding: 6px 16px;
      border-radius: 999px;
      color: var(--ink-muted);
      text-decoration: none;
      min-height: 36px;
      display: inline-flex;
      align-items: center;
    }
    .tabs a:hover {
      color: var(--ink);
    }
    .tabs a[aria-current='page'] {
      background: var(--surface);
      color: var(--accent);
      box-shadow: var(--shadow-sm);
    }
    .tabs a:focus-visible {
      outline: 3px solid var(--accent);
      outline-offset: 2px;
    }
    @media (max-width: 600px) {
      h1 {
        font-size: var(--text-xl);
      }
    }
  `,
})
export class HowHeader {
  readonly heading = input.required<string>();
  readonly current = input.required<HowTab>();
}
