import { Component } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';

/** App shell: header, routed page, footer. Pages render inside <router-outlet>. */
@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive],
  template: `
    <a class="skip-link" href="#main">Skip to content</a>
    <header class="site-header">
      <div class="container header-inner">
        <a routerLink="/" class="brand" aria-label="Explainify home">
          <span class="brand-mark" aria-hidden="true">E</span>
          <span class="brand-name">Explainify</span>
        </a>
        <nav class="nav" aria-label="Main">
          <a
            routerLink="/"
            routerLinkActive="active"
            [routerLinkActiveOptions]="{ exact: true }"
            ariaCurrentWhenActive="page"
            >Learn</a
          >
          <a routerLink="/documents" routerLinkActive="active" ariaCurrentWhenActive="page"
            >Documents</a
          >
          <a routerLink="/under-the-hood" routerLinkActive="active" ariaCurrentWhenActive="page"
            >Under the Hood</a
          >
          <a
            routerLink="/memory"
            routerLinkActive="active"
            ariaCurrentWhenActive="page"
            class="secondary"
            >Memory</a
          >
          <span class="phase-pill">Phase 4 · Hybrid RAG</span>
        </nav>
      </div>
    </header>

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
    .site-header {
      position: sticky;
      top: 0;
      z-index: 5;
      backdrop-filter: blur(12px);
      background: color-mix(in srgb, var(--bg) 82%, transparent);
      border-bottom: 1px solid var(--border);
    }
    .header-inner {
      display: flex;
      align-items: center;
      justify-content: space-between;
      height: 64px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: var(--space-2);
      color: var(--ink);
      text-decoration: none;
    }
    .brand-mark {
      display: grid;
      place-items: center;
      width: 30px;
      height: 30px;
      border-radius: 9px;
      background: var(--accent);
      color: var(--accent-ink);
      font-family: var(--font-serif);
      font-weight: 700;
    }
    .brand-name {
      font-family: var(--font-serif);
      font-size: var(--text-lg);
      font-weight: 600;
    }
    .nav {
      display: flex;
      align-items: center;
      gap: var(--space-4);
      font-size: var(--text-sm);
      a {
        color: var(--ink-muted);
        text-decoration: none;
        &:hover,
        &.active {
          color: var(--ink);
        }
        &.active {
          font-weight: 600;
        }
        &.secondary {
          padding-left: var(--space-4);
          border-left: 1px solid var(--border);
          font-size: var(--text-xs);
        }
      }
    }
    @media (max-width: 720px) {
      .header-inner {
        height: auto;
        min-height: 64px;
        flex-wrap: wrap;
        gap: var(--space-2);
        padding-block: var(--space-2);
      }
      .nav {
        flex-wrap: wrap;
        gap: var(--space-3);
      }
      .phase-pill {
        display: none;
      }
    }
    .phase-pill {
      padding: 2px var(--space-3);
      border: 1px solid var(--border);
      border-radius: 999px;
      font-size: var(--text-xs);
      color: var(--ink-muted);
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
