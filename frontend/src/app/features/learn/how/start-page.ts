import { Component, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, from, map, of, startWith } from 'rxjs';
import { Catalogue } from '../catalogue';
import { SystemMap } from '../catalogue.model';
import { LAYERS } from '../concept-layers';
import { hueOf } from '../concepts/lab-kit';
import { pathProgress, readingOrder, STATE_LABEL, suggestNext } from '../path-guide';
import { LearningProgress } from '../progress';
import { Parts } from '../rich-text';
import { HowHeader } from './how-header';
import { ProgressPanel } from './progress-panel';

type State = { status: 'loading' } | { status: 'error' } | { status: 'ready'; map: SystemMap };

/**
 * How AI works, Start here: what this section teaches, where to begin (or carry on), the five
 * paths at a glance with your progress on them, and what each idea's page holds.
 */
@Component({
  selector: 'app-how-start-page',
  imports: [RouterLink, Parts, HowHeader, ProgressPanel],
  templateUrl: './start-page.html',
  styleUrls: ['./start-page.scss', './start-trail.scss'],
})
export class StartPage {
  private readonly catalogue = inject(Catalogue);
  protected readonly progress = inject(LearningProgress);
  protected readonly layers = LAYERS;
  protected readonly hueOf = hueOf;
  protected readonly stateLabel = STATE_LABEL;

  protected readonly state = toSignal(
    from(this.catalogue.loadMap()).pipe(
      map((m): State => ({ status: 'ready', map: m })),
      startWith<State>({ status: 'loading' }),
      catchError(() => of<State>({ status: 'error' })),
    ),
    { initialValue: { status: 'loading' } as State },
  );

  private readonly map = computed(() => {
    const s = this.state();
    return s.status === 'ready' ? s.map : null;
  });
  /** Reads the progress signal, so whatever calls it recomputes when progress changes. */
  private readonly stateOf = (id: string) => this.progress.stateOf(id);

  protected readonly concepts = computed(() => {
    const m = this.map();
    return m ? readingOrder(m) : [];
  });
  protected readonly paths = computed(() => {
    const m = this.map();
    return m ? pathProgress(m, this.stateOf) : [];
  });

  /** The suggested idea, and whether this is the very start, a return visit, or the end. */
  protected readonly next = computed(() => {
    const m = this.map();
    if (!m) return null;
    const concept = suggestNext(m, this.stateOf);
    const started = this.concepts().some((c) => this.stateOf(c.id) !== 'new');
    const path = concept ? (m.paths.find((p) => p.number === concept.path) ?? null) : null;
    return { concept, started, path };
  });
}
