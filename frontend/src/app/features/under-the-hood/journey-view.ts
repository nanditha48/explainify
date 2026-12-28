import { Component, computed, input, signal } from '@angular/core';
import { ProvenanceKind } from '../../shared/components/provenance/provenance';
import { Journey } from './journey';
import { PipelineCanvas } from './pipeline-canvas';
import { ExplainMode } from './stage-catalogue';
import { StationPanel } from './station-panel';

/** The journey line with the details of the selected station beside it (below it when narrow). */
@Component({
  selector: 'app-journey-view',
  imports: [PipelineCanvas, StationPanel],
  template: `
    <div class="journey" [class.compact]="compact()">
      <app-pipeline-canvas
        [journey]="journey()"
        [mode]="mode()"
        [provenance]="provenance()"
        [provenanceDetail]="provenanceDetail()"
        [selectedId]="selectedId()"
        [autoplay]="autoplay()"
        (select)="selectedId.set($event)"
      />
      <app-station-panel [journey]="journey()" [station]="selected()" [mode]="mode()" />
    </div>
  `,
  styles: `
    .journey {
      display: grid;
      grid-template-columns: minmax(0, 3fr) minmax(16rem, 2fr);
      gap: var(--space-6);
      align-items: start;
    }
    .journey app-station-panel {
      position: sticky;
      top: var(--space-4);
    }
    @media (max-width: 860px) {
      .journey {
        grid-template-columns: minmax(0, 1fr);
      }
      .journey app-station-panel {
        position: static;
      }
    }
    .journey.compact {
      grid-template-columns: minmax(0, 1fr);
    }
    .journey.compact app-station-panel {
      position: static;
    }
  `,
})
export class JourneyView {
  readonly journey = input.required<Journey>();
  readonly mode = input<ExplainMode>('beginner');
  readonly provenance = input<ProvenanceKind>('live');
  readonly provenanceDetail = input<string | null>(null);
  readonly compact = input(false);
  readonly autoplay = input(true);

  protected readonly selectedId = signal<string | null>(null);
  protected readonly selected = computed(
    () => this.journey().stations.find((s) => s.id === this.selectedId()) ?? null,
  );
}
