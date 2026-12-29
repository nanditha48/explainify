import { Component, input } from '@angular/core';
import { RouterLink } from '@angular/router';
import { ConceptSummary } from '../learn/catalogue.model';

/** A place on the result page that a next step jumps to. */
export interface NextStep {
  /** The id of the element to bring into view and focus (a section heading, or the style switch). */
  target: string;
  icon: string;
  label: string;
}

/**
 * "What next?" under an explanation's summary: one tap to each thing the learner can do with the
 * result. Each button scrolls to a section that is already on the page and moves focus there, so
 * keyboard and screen-reader users land in the same place. On an AI topic it also offers the
 * concept that teaches it, step by step.
 */
@Component({
  selector: 'app-next-steps',
  imports: [RouterLink],
  template: `
    <nav class="next" aria-label="What next">
      <span class="label" aria-hidden="true">What next?</span>
      <ul role="list">
        @for (s of steps(); track s.target) {
          <li>
            <button type="button" (click)="go(s.target)">
              <span aria-hidden="true">{{ s.icon }}</span> {{ s.label }}
            </button>
          </li>
        }
        @if (concept(); as c) {
          <li>
            <a class="bridge" [routerLink]="['/under-the-hood/concepts', c.id]">
              <span aria-hidden="true">🤖</span> See how it works
            </a>
          </li>
        }
      </ul>
    </nav>
  `,
  styles: `
    .next {
      display: flex;
      align-items: center;
      gap: var(--space-3);
      padding: var(--space-2) var(--space-3);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      background: var(--surface);
      box-shadow: var(--shadow-sm);
    }
    .label {
      flex: none;
      font-size: var(--text-xs);
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--ink-muted);
    }
    ul {
      display: flex;
      flex-wrap: wrap;
      gap: var(--space-2);
      margin: 0;
      padding: 0;
      list-style: none;
      min-width: 0;
    }
    li {
      flex: none;
    }
    button,
    a {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      min-height: 40px;
      padding: 0 10px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: var(--bg);
      color: var(--ink);
      font: inherit;
      font-size: var(--text-sm);
      text-decoration: none;
      cursor: pointer;
      &:hover {
        border-color: var(--accent-border);
        background: var(--accent-soft);
      }
      &:focus-visible {
        outline: 2px solid var(--accent);
        outline-offset: 2px;
      }
    }
    .bridge {
      border-color: var(--accent-border);
      color: var(--accent);
      font-weight: 600;
    }
    @media (max-width: 600px) {
      .next {
        flex-direction: column;
        align-items: stretch;
        gap: var(--space-2);
      }
    }
  `,
})
export class NextSteps {
  readonly steps = input.required<readonly NextStep[]>();
  /** The concept that teaches this topic, when the topic is about AI. */
  readonly concept = input<ConceptSummary | null>(null);

  protected go(id: string): void {
    const target = document.getElementById(id);
    if (!target) return;
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    (target.closest('section, .style-switch') ?? target).scrollIntoView({
      behavior: reduced ? 'auto' : 'smooth',
      block: 'start',
    });
    // The style switch: focus the selected style, so the arrow keys change it straight away.
    const focus = target.querySelector<HTMLElement>('input:checked') ?? target;
    if (focus === target && !target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1');
    focus.focus({ preventScroll: true });
  }
}
