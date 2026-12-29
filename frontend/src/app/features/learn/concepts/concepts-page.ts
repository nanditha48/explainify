import { Component, ElementRef, afterRenderEffect, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { catchError, from, map, of, startWith } from 'rxjs';
import { Catalogue } from '../catalogue';
import { ConceptSummary, Implemented, SystemMap } from '../catalogue.model';
import { HowHeader } from '../how/how-header';
import { ProgressPanel } from '../how/progress-panel';
import { buildsOn, pathProgress, readingOrder, STATE_LABEL, suggestNext } from '../path-guide';
import { LearningProgress } from '../progress';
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
 * How AI works, Paths: all 15 concepts as five learning paths drawn like transit lines. Each stop
 * shows how far you've got with it, what it builds on and, once, what to open next. Any concept
 * can be opened in any order: the prerequisites are guidance, never a lock.
 */
@Component({
  selector: 'app-concepts-page',
  imports: [RouterLink, Parts, HowHeader, ProgressPanel],
  templateUrl: './concepts-page.html',
  styleUrls: ['./concepts-page.scss', './concepts-stops.scss'],
})
export class ConceptsPage {
  private readonly catalogue = inject(Catalogue);
  protected readonly progress = inject(LearningProgress);
  protected readonly implemented = IMPLEMENTED;
  protected readonly stateLabel = STATE_LABEL;
  protected readonly hueOf = hueOf;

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

  protected readonly paths = computed(() => {
    const m = this.map();
    return m ? pathProgress(m, this.stateOf) : [];
  });
  protected readonly concepts = computed(() => {
    const m = this.map();
    return m ? readingOrder(m) : [];
  });
  protected readonly total = computed(() => this.concepts().length);
  protected readonly next = computed(() => {
    const m = this.map();
    return m ? (suggestNext(m, this.stateOf)?.id ?? null) : null;
  });

  protected before(c: ConceptSummary): ConceptSummary[] {
    const m = this.map();
    return m ? buildsOn(m, c) : [];
  }

  /** "Tokens and Embeddings", for the screen-reader sentence of a stop. */
  protected names(list: ConceptSummary[]): string {
    const t = list.map((c) => c.title);
    return t.length < 2 ? (t[0] ?? '') : `${t.slice(0, -1).join(', ')} and ${t[t.length - 1]}`;
  }

  // /how-ai-works/paths#path-3 opens at that path once the map has rendered. (The router's own
  // scrolling sends every navigation to the top, and the map arrives after it.)
  private readonly host = inject(ElementRef<HTMLElement>);
  private readonly fragment = toSignal(inject(ActivatedRoute).fragment, { initialValue: null });
  private scrolledTo: string | null = null;
  private readonly scrollToPath = afterRenderEffect(() => {
    const f = this.fragment();
    if (!f || f === this.scrolledTo || this.state().status !== 'ready') return;
    const target = (this.host.nativeElement as HTMLElement).querySelector<HTMLElement>(`[id="${CSS.escape(f)}"]`);
    if (!target) return;
    this.scrolledTo = f;
    setTimeout(() => target.scrollIntoView({ block: 'start' }));
  });
}
