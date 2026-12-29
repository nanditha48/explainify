import { Component } from '@angular/core';
import { RouterOutlet } from '@angular/router';
import { SiteHeader } from './core/layout/site-header';

/** App shell: header, routed page, footer. Pages render inside <router-outlet>. */
@Component({
  selector: 'app-root',
  imports: [RouterOutlet, SiteHeader],
  template: `
    <a class="skip-link" href="#main">Skip to content</a>
    <app-site-header />

    <main id="main" class="site-main">
      <router-outlet />
    </main>

    <footer class="site-footer">
      <div class="container">
        Explainify · Understand anything. Your way. · Runs locally, at zero cost.
      </div>
    </footer>
  `,
  styles: `
    :host {
      display: flex;
      flex-direction: column;
      min-height: 100dvh;
    }
    .skip-link {
      position: absolute;
      left: var(--space-4);
      top: -100px;
      padding: var(--space-2) var(--space-4);
      background: var(--accent);
      color: var(--accent-ink);
      border-radius: var(--radius-sm);
      z-index: 10;
      &:focus {
        top: var(--space-4);
      }
    }
    .site-main {
      flex: 1;
      padding-block: var(--space-12);
    }
    .site-footer {
      padding-block: var(--space-8);
      border-top: 1px solid var(--border);
      font-size: var(--text-sm);
      color: var(--ink-muted);
      text-align: center;
    }
  `,
})
export class App {}
