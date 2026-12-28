import { Component, computed, input } from '@angular/core';
import { Trace } from '../../models/trace.model';
import { journey } from './journey';
import { JourneyView } from './journey-view';
import { ExplainMode } from './stage-catalogue';

/** A trace's journey, for embedding (the "behind the scenes" panels load this lazily). */
@Component({
  selector: 'app-trace-journey',
  imports: [JourneyView],
  template: `<app-journey-view
    [journey]="j()"
    [mode]="mode()"
    [compact]="true"
    provenance="live"
    [provenanceDetail]="saved() ? 'saved copy in this tab' : 'from this request’s trace'"
  />`,
})
export class TraceJourney {
  readonly trace = input.required<Trace>();
  readonly browserMs = input<number | null>(null);
  readonly mode = input<ExplainMode>('beginner');
  readonly saved = input(false);
  protected readonly j = computed(() => {
    const ms = this.browserMs();
    return journey(this.trace(), ms === null ? null : { totalMs: ms });
  });
}
