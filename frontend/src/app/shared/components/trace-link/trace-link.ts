import { Component, computed, inject, input } from '@angular/core';
import { RouterLink } from '@angular/router';
import { TraceRegistry } from '../../../services/trace-registry';

/**
 * "See how this was made": opens Under the Hood on the trace of the request that produced
 * `result` (or on `traceId`, for a failed request). Shows nothing when the request wasn't traced,
 * so a link never points at the wrong request.
 */
@Component({
  selector: 'app-trace-link',
  imports: [RouterLink],
  template: `
    @if (id(); as id) {
      <a class="trace-link" routerLink="/under-the-hood" [queryParams]="{ trace: id }">
        <span aria-hidden="true">⚙</span> {{ label() }}
      </a>
    }
  `,
  styles: `
    .trace-link {
      display: inline-flex;
      align-items: center;
      gap: var(--space-1);
      font-size: var(--text-sm);
      color: var(--ink-muted);
      text-decoration: none;
      &:hover {
        color: var(--accent);
        text-decoration: underline;
      }
    }
  `,
})
export class TraceLink {
  private readonly registry = inject(TraceRegistry);
  readonly result = input<unknown>(null);
  readonly traceId = input<string | null | undefined>(null);
  readonly label = input('See how this was made');
  protected readonly id = computed(() => this.traceId() || this.registry.idFor(this.result()));
}
