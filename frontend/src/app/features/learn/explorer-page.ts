import { Component, computed, inject, input, signal, viewChild } from '@angular/core';
import { toObservable, toSignal } from '@angular/core/rxjs-interop';
import { Router, RouterLink } from '@angular/router';
import { catchError, from, map, of, startWith, switchMap } from 'rxjs';
import { TRACE_ID_PATTERN, Trace } from '../../models/trace.model';
import { errorCode } from '../../services/http-explanation-api';
import { TraceRegistry } from '../../services/trace-registry';
import { TracesApi } from '../../services/traces-api';
import { Provenance } from '../../shared/components/provenance/provenance';
import { fmtMs } from '../under-the-hood/format';
import { HoodMode } from '../under-the-hood/hood-mode';
import { ExplainMode, OPERATION_LABELS } from '../under-the-hood/stage-catalogue';
import { Catalogue, ComponentRun, componentRun, executedEdges, unmatchedSpans } from './catalogue';
import { SystemComponent, SystemMap } from './catalogue.model';
import { EdgeState, MapCanvas } from './explorer/map-canvas';
import { NodePanel } from './explorer/node-panel';
import { QuestionJourney } from './explorer/question-journey';

type MapState = { status: 'loading' } | { status: 'ready'; map: SystemMap } | { status: 'error' };
type OverlayState =
  | { status: 'none' }
  | { status: 'loading' }
  | { status: 'not_found' }
  | { status: 'error'; message: string }
  | { status: 'ready'; trace: Trace };

/**
 * The Architecture Explorer: Explainify as a connected map you can zoom, pan and click.
 *
 * Two layers of information, never mixed up:
 *   - What exists: every node and arrow comes from the code catalogue (each arrow is backed by a
 *     line of real code).
 *   - What happened: with one of this tab's recorded requests laid over the map, a node lights only
 *     when the trace holds one of its spans, and an arrow lights only when the trace shows the call
 *     (a span of the target ran inside a span of the source).
 */
@Component({
  selector: 'app-explorer-page',
  imports: [RouterLink, Provenance, MapCanvas, NodePanel, QuestionJourney],
  templateUrl: './explorer-page.html',
  styleUrl: './explorer-page.scss',
})
export class ExplorerPage {
  private readonly catalogue = inject(Catalogue);
  private readonly api = inject(TracesApi);
  private readonly router = inject(Router);
  protected readonly registry = inject(TraceRegistry);
  private readonly hoodMode = inject(HoodMode);
  protected readonly mode = this.hoodMode.mode;
  protected readonly fmt = fmtMs;

  /** ?component=<id>: the selected part. */
  readonly component = input<string | undefined>();
  /** ?overlay=<trace id>: one of this tab's recorded requests, laid over the map. */
  readonly overlay = input<string | undefined>();

  private readonly canvas = viewChild(MapCanvas);
  /** The parts the walkthrough's current step is about. */
  protected readonly focus = signal<Set<string> | null>(null);

  protected readonly mapState = toSignal(
    from(this.catalogue.loadMap()).pipe(
      map((m): MapState => ({ status: 'ready', map: m })),
      catchError(() => of<MapState>({ status: 'error' })),
    ),
    { initialValue: { status: 'loading' } as MapState },
  );
  protected readonly sysMap = computed(() => {
    const s = this.mapState();
    return s.status === 'ready' ? s.map : null;
  });

  protected readonly overlayState = toSignal(
    toObservable(this.overlay).pipe(
      switchMap((id) => {
        if (!id) return of<OverlayState>({ status: 'none' });
        if (!TRACE_ID_PATTERN.test(id)) return of<OverlayState>({ status: 'not_found' });
        return this.api.get(id).pipe(
          map((trace): OverlayState => ({ status: 'ready', trace })),
          startWith<OverlayState>({ status: 'loading' }),
          catchError((err: unknown) =>
            of<OverlayState>(
              errorCode(err) === 'trace_not_found'
                ? { status: 'not_found' }
                : { status: 'error', message: err instanceof Error ? err.message : 'Something went wrong.' },
            ),
          ),
        );
      }),
    ),
    { initialValue: { status: 'none' } as OverlayState },
  );
  protected readonly trace = computed(() => {
    const s = this.overlayState();
    return s.status === 'ready' ? s.trace : null;
  });

  protected readonly runs = computed(() => {
    const m = this.sysMap();
    const t = this.trace();
    const out = new Map<string, ComponentRun>();
    if (m && t) for (const c of m.components) out.set(c.id, componentRun(c, t));
    return out;
  });
  protected readonly ranCount = computed(() => [...this.runs().values()].filter((r) => r.state === 'ran').length);

  /** Each arrow's state in the overlaid request: traced, both ends ran (call not recorded), or idle. */
  protected readonly edgeStates = computed(() => {
    const m = this.sysMap();
    const t = this.trace();
    if (!m || !t) return null;
    const traced = executedEdges(m, t);
    const runs = this.runs();
    const out = new Map<string, EdgeState>();
    for (const c of m.components) {
      for (const d of c.dependsOn) {
        const key = `${c.id}>${d.to}`;
        out.set(key, traced.has(key) ? 'traced'
          : runs.get(c.id)?.state === 'ran' && runs.get(d.to)?.state === 'ran' ? 'both' : 'idle');
      }
    }
    return out;
  });
  protected readonly unmatched = computed(() => {
    const m = this.sysMap();
    const t = this.trace();
    return m && t ? unmatchedSpans(m, t) : [];
  });

  protected readonly selected = computed<SystemComponent | null>(() => {
    const id = this.component();
    return this.sysMap()?.components.find((c) => c.id === id) ?? null;
  });
  protected readonly selectedRun = computed(() => {
    const c = this.selected();
    return c ? (this.runs().get(c.id) ?? null) : null;
  });
  protected readonly unknownComponent = computed(() => !!this.component() && !!this.sysMap() && !this.selected());

  protected setMode(mode: ExplainMode): void {
    this.hoodMode.set(mode);
  }

  protected onSelect(id: string | null): void {
    void this.router.navigate([], { queryParams: { component: id }, queryParamsHandling: 'merge', replaceUrl: true });
    if (id && this.wide()) this.canvas()?.focusOn(id);
  }

  /** Whether the panel floats over the map (wide screens) rather than sitting below it. */
  private wide(): boolean {
    return typeof matchMedia === 'function' && matchMedia('(min-width: 1100px)').matches;
  }

  protected onFocus(ids: Set<string>): void {
    this.focus.set(ids.size ? ids : null);
  }

  protected conceptTitle(id: string): string {
    return this.sysMap()?.concepts.find((c) => c.id === id)?.title ?? id;
  }

  protected opLabel(op: string): string {
    return OPERATION_LABELS[op] ?? op;
  }

  protected time(at: number): string {
    return new Date(at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  protected chooseOverlay(id: string): void {
    void this.router.navigate([], { queryParams: { overlay: id || null }, queryParamsHandling: 'merge' });
  }
}
