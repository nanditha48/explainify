import { Component, DestroyRef, ElementRef, afterNextRender, computed, effect, inject, input, signal, viewChild } from '@angular/core';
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
import { EdgeState, Insets, MapCanvas, NO_INSETS, Spotlight } from './explorer/map-canvas';
import { NodePanel } from './explorer/node-panel';
import { QuestionJourney } from './explorer/question-journey';
import { ViewPicker } from './explorer/view-picker';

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
  imports: [RouterLink, Provenance, MapCanvas, NodePanel, QuestionJourney, ViewPicker],
  templateUrl: './explorer-page.html',
  styleUrls: ['./explorer-page.scss', './explorer-bar.scss', './explorer-status.scss'],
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
  private readonly dock = viewChild<ElementRef<HTMLElement>>('dock');
  private readonly destroyRef = inject(DestroyRef);
  /** What the walkthrough is showing on the map, or null while it isn't in use. */
  protected readonly spot = signal<Spotlight | null>(null);
  /** A part the panel is pointing at (a hovered connection). */
  protected readonly hoverId = signal<string | null>(null);
  /** Wide screens: the panel and the walkthrough float over the map; narrow ones stack them. */
  protected readonly wide = signal(matchWide());
  private readonly dockHeight = signal(150);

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

  /** True when the overlaid trace is this tab's saved copy (the server no longer had it). */
  protected readonly savedCopy = computed(() => {
    const t = this.trace();
    return !!t && this.api.isSavedCopy(t);
  });
  protected readonly hasSavedCopy = (id: string) => this.api.hasSavedCopy(id);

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
  /** Screen space the floating panel and walkthrough cover, so the camera keeps parts clear of them. */
  protected readonly insets = computed<Insets>(() => {
    if (!this.wide()) return NO_INSETS;
    return { top: 64, right: this.selected() ? PANEL_W + 28 : 0, bottom: this.dockHeight() + 28, left: 0 };
  });

  protected readonly unknownComponent = computed(() => !!this.component() && !!this.sysMap() && !this.selected());

  protected setMode(mode: ExplainMode): void {
    this.hoodMode.set(mode);
  }

  constructor() {
    afterNextRender(() => {
      if (typeof matchMedia === 'function') {
        const mq = matchMedia(WIDE_QUERY);
        const update = () => this.wide.set(mq.matches);
        mq.addEventListener?.('change', update);
        this.destroyRef.onDestroy(() => mq.removeEventListener?.('change', update));
      }
    });
  }

  /** Keeps the camera's idea of the walkthrough dock's height current. */
  private readonly watchDock = (() => {
    if (typeof ResizeObserver !== 'function') return null;
    const ro = new ResizeObserver((entries) => {
      const h = entries[0]?.contentRect.height;
      if (h) this.dockHeight.set(Math.round(h));
    });
    let watched: HTMLElement | null = null;
    effect(() => {
      const el = this.dock()?.nativeElement ?? null;
      if (el === watched) return;
      if (watched) ro.unobserve(watched);
      if (el) ro.observe(el);
      watched = el;
    });
    this.destroyRef.onDestroy(() => ro.disconnect());
    return ro;
  })();

  protected onSelect(id: string | null): void {
    this.hoverId.set(null);
    void this.router.navigate([], { queryParams: { component: id }, queryParamsHandling: 'merge', replaceUrl: true });
    // On a narrow screen the panel sits under the map: bring it into view.
    if (id && !this.wide()) {
      setTimeout(() => document.querySelector('app-explorer-page .side')?.scrollIntoView?.({ behavior: 'smooth', block: 'start' }));
    }
  }

  protected onSpot(s: Spotlight | null): void {
    this.spot.set(s);
  }

  protected fitAll(): void {
    this.canvas()?.reset();
  }

  protected conceptTitle(id: string): string {
    return this.sysMap()?.concepts.find((c) => c.id === id)?.title ?? id;
  }

  protected opLabel(op: string): string {
    return OPERATION_LABELS[op] ?? op;
  }


  protected chooseOverlay(id: string): void {
    void this.router.navigate([], { queryParams: { overlay: id || null }, queryParamsHandling: 'merge' });
  }
}

const PANEL_W = 420;
const WIDE_QUERY = '(min-width: 900px)';

function matchWide(): boolean {
  return typeof matchMedia !== 'function' || matchMedia(WIDE_QUERY).matches;
}
