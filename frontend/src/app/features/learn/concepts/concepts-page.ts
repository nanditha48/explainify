import { Component, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, from, map, of, startWith } from 'rxjs';
import { Catalogue } from '../catalogue';
import { ConceptSummary, Implemented, SystemMap } from '../catalogue.model';
import { Parts } from '../rich-text';
import { hueOf } from './lab-kit';

type State = { status: 'loading' } | { status: 'error' } | { status: 'ready'; map: SystemMap };

const IMPLEMENTED: Record<Implemented, string> = {
  yes: 'Used in Explainify',
  partly: 'Partly used',
  experiment: 'Experiment',
  general: 'Background',
};

/**
 * All 15 concepts, as five learning paths drawn like transit lines: each path says what it
 * teaches, and every stop opens its concept. Any concept can be opened in any order.
 */
@Component({
  selector: 'app-concepts-page',
  imports: [RouterLink, Parts],
  templateUrl: './concepts-page.html',
  styleUrl: './concepts-page.scss',
})
export class ConceptsPage {
  private readonly catalogue = inject(Catalogue);
  protected readonly implemented = IMPLEMENTED;
  protected readonly hueOf = hueOf;

  protected readonly state = toSignal(
    from(this.catalogue.loadMap()).pipe(
      map((m): State => ({ status: 'ready', map: m })),
      startWith<State>({ status: 'loading' }),
      catchError(() => of<State>({ status: 'error' })),
    ),
    { initialValue: { status: 'loading' } as State },
  );

  protected readonly paths = computed(() => {
    const s = this.state();
    if (s.status !== 'ready') return [];
    const byId = new Map(s.map.concepts.map((c) => [c.id, c]));
    return s.map.paths.map((p) => ({ ...p, stops: p.concepts.map((id) => byId.get(id)).filter((c): c is ConceptSummary => !!c) }));
  });
  protected readonly total = computed(() => this.paths().reduce((n, p) => n + p.stops.length, 0));
}
