import { Component, computed, inject, input } from '@angular/core';
import { toObservable, toSignal } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { EMPTY, Observable, catchError, concatMap, defaultIfEmpty, filter, from, map, of, startWith, switchMap, take } from 'rxjs';
import { Trace } from '../../models/trace.model';
import { TraceRegistry } from '../../services/trace-registry';
import { TracesApi } from '../../services/traces-api';
import { Provenance } from '../../shared/components/provenance/provenance';
import { HoodMode } from '../under-the-hood/hood-mode';
import { journey } from '../under-the-hood/journey';
import { RetrievalBranches } from '../under-the-hood/retrieval-branches';
import { ExplainMode } from '../under-the-hood/stage-catalogue';
import { StationPanel } from '../under-the-hood/station-panel';
import { descendants } from '../under-the-hood/trace-view';
import { Catalogue } from './catalogue';
import { CodeEntry, ConceptContent, SystemMap, Visual } from './catalogue.model';
import { CodePanel } from './code-panel';
import { Parts, RichText } from './rich-text';

export type ConceptLayer = 'understand' | 'visualise' | 'code';
const LAYERS: { id: ConceptLayer; label: string }[] = [
  { id: 'understand', label: 'Understand' },
  { id: 'visualise', label: 'Visualise' },
  { id: 'code', label: 'In our code' },
];
/** How many of this tab's recent requests are looked through for a "your run" picture. */
const MAX_LOOKUPS = 5;

const IMPLEMENTED: Record<ConceptContent['implemented'], string> = {
  yes: 'Used in Explainify',
  partly: 'Partly used in Explainify',
  experiment: 'An experiment, not used in answers',
  general: 'Background',
};

type State =
  | { status: 'loading' }
  | { status: 'missing' }
  | { status: 'error' }
  | { status: 'ready'; concept: ConceptContent; map: SystemMap; entries: CodeEntry[] };

type RunState = { status: 'looking' } | { status: 'none' } | { status: 'found'; trace: Trace };

/**
 * A concept, in three layers: Understand (teaching text), Visualise (an illustration, and where
 * possible the same steps from one of the learner's own recorded requests) and In our code (the
 * catalogued source that implements it, with the design decisions behind it).
 */
@Component({
  selector: 'app-concept-page',
  imports: [RouterLink, Provenance, RichText, Parts, CodePanel, StationPanel, RetrievalBranches],
  templateUrl: './concept-page.html',
  styleUrl: './concept-page.scss',
})
export class ConceptPage {
  private readonly catalogue = inject(Catalogue);
  private readonly api = inject(TracesApi);
  private readonly registry = inject(TraceRegistry);
  private readonly hoodMode = inject(HoodMode);
  protected readonly mode = this.hoodMode.mode;
  protected readonly layers = LAYERS;
  protected readonly implemented = IMPLEMENTED;

  /** :conceptId and ?layer=, bound by withComponentInputBinding(). */
  readonly conceptId = input<string>('');
  readonly layer = input<string | undefined>();

  protected readonly current = computed<ConceptLayer>(() => {
    const l = this.layer();
    return l === 'visualise' || l === 'code' ? l : 'understand';
  });

  protected readonly state = toSignal(
    toObservable(this.conceptId).pipe(
      switchMap((id) =>
        from(this.load(id)).pipe(
          startWith<State>({ status: 'loading' }),
          catchError(() => of<State>({ status: 'error' })),
        ),
      ),
    ),
    { initialValue: { status: 'loading' } as State },
  );
  protected readonly concept = computed(() => {
    const s = this.state();
    return s.status === 'ready' ? s.concept : null;
  });

  /** The previous and next concepts of this concept's learning path. */
  protected readonly neighbours = computed(() => {
    const s = this.state();
    if (s.status !== 'ready') return { prev: null, next: null, path: null };
    const path = s.map.paths.find((p) => p.number === s.concept.path) ?? null;
    const list = path?.concepts ?? [];
    const i = list.indexOf(s.concept.id);
    const title = (id: string | undefined) => (id ? (s.map.concepts.find((c) => c.id === id) ?? null) : null);
    return { prev: i > 0 ? title(list[i - 1]) : null, next: i >= 0 ? title(list[i + 1]) : null, path };
  });

  /** For each "your run" picture: the newest request of this tab whose trace has those steps. */
  protected readonly yourRun = toSignal(
    toObservable(computed(() => (this.current() === 'visualise' ? this.concept() : null))).pipe(
      switchMap((c) => {
        const wanted = c?.visualise.filter((v) => v.kind === 'your-run') ?? [];
        if (!wanted.length) return of(new Map<string, RunState>());
        const spans = new Set(wanted.flatMap((v) => (v.kind === 'your-run' ? v.spans : [])));
        return this.newestTraceWith(spans).pipe(
          map((trace) => new Map<string, RunState>(
            wanted.map((v) => [v.title, trace && this.hasAny(trace, v) ? { status: 'found', trace } : { status: 'none' }]),
          )),
          startWith(new Map<string, RunState>(wanted.map((v) => [v.title, { status: 'looking' }]))),
        );
      }),
    ),
    { initialValue: new Map<string, RunState>() },
  );

  protected setMode(mode: ExplainMode): void {
    this.hoodMode.set(mode);
  }

  protected componentName(map: SystemMap, id: string): string {
    return map.components.find((c) => c.id === id)?.name ?? id;
  }

  protected runOf(v: Visual): RunState {
    return this.yourRun().get(v.title) ?? { status: 'looking' };
  }

  /** The journey's stations for the visual's steps (each recorded run of them). */
  protected stationsFor(trace: Trace, v: Visual) {
    if (v.kind !== 'your-run') return null;
    const j = journey(trace);
    const wanted = new Set(v.spans);
    return { journey: j, stations: j.stations.filter((s) => wanted.has(s.name)) };
  }

  /** The retrieval runs of the trace that contain one of the visual's steps. */
  protected retrievalsFor(trace: Trace, v: Visual) {
    if (v.kind !== 'your-run') return [];
    const wanted = new Set(v.spans);
    return trace.spans
      .filter((s) => s.name === 'retrieval')
      .filter((r) => descendants(trace, r).some((d) => wanted.has(d.name)));
  }

  private hasAny(trace: Trace, v: Visual): boolean {
    return v.kind === 'your-run' && trace.spans.some((s) => v.spans.includes(s.name));
  }

  private newestTraceWith(spans: Set<string>): Observable<Trace | null> {
    const ids = this.registry.recent().filter((r) => r.ok).slice(0, MAX_LOOKUPS).map((r) => r.id);
    return from(ids).pipe(
      concatMap((id) => this.api.get(id).pipe(catchError(() => EMPTY))),
      filter((t) => t.spans.some((s) => spans.has(s.name))),
      take(1),
      defaultIfEmpty(null),
    );
  }

  private async load(id: string): Promise<State> {
    const [concept, map] = await Promise.all([this.catalogue.concept(id), this.catalogue.loadMap()]);
    if (!concept) return { status: 'missing' };
    const entries = await Promise.all(concept.code.map((e) => this.catalogue.entry(e)));
    if (entries.some((e) => e === null)) return { status: 'error' };
    return { status: 'ready', concept, map, entries: entries as CodeEntry[] };
  }
}
