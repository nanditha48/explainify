import { Component, computed, inject, input, signal } from '@angular/core';
import { toObservable, toSignal } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, map, of, startWith, switchMap } from 'rxjs';
import { TRACE_ID_PATTERN, Trace, WorkflowGraph } from '../../models/trace.model';
import { errorCode } from '../../services/http-explanation-api';
import { TraceRegistry } from '../../services/trace-registry';
import { TracesApi } from '../../services/traces-api';
import { AttemptsPanel } from './attempts-panel';
import { ExecutionTimeline } from './execution-timeline';
import { fmtMs, fmtNumber } from './format';
import { RetrievalBranches } from './retrieval-branches';
import { ExplainMode, OPERATION_LABELS, abstainText, errorText } from './stage-catalogue';
import { OllamaTiming, byName, modelUses, ollamaTimings, summary } from './trace-view';
import { WorkflowGraphView } from './workflow-graph';

export const MODE_KEY = 'explainify.hood.mode';

type PageState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'not_found' }
  | { status: 'error'; message: string }
  | { status: 'ready'; trace: Trace };

type GraphState = { status: 'none' } | { status: 'ready'; graph: WorkflowGraph } | { status: 'error' };

/**
 * Under the Hood: what actually ran for one request, from its execution trace (GET
 * /api/traces/{id}). Everything shown is read from the trace: stages, timings, scores, retries
 * and decisions. Descriptions explain what each kind of stage does in general; they never stand
 * in for a value the trace didn't record.
 */
@Component({
  selector: 'app-under-the-hood-page',
  imports: [RouterLink, ExecutionTimeline, WorkflowGraphView, RetrievalBranches, AttemptsPanel],
  templateUrl: './under-the-hood-page.html',
  styleUrl: './under-the-hood-page.scss',
})
export class UnderTheHoodPage {
  private readonly api = inject(TracesApi);
  protected readonly registry = inject(TraceRegistry);

  /** ?trace=<id>, bound by withComponentInputBinding(). */
  readonly trace = input<string | undefined>();

  protected readonly mode = signal<ExplainMode>(readMode());
  protected readonly labels = OPERATION_LABELS;
  protected readonly fmt = fmtMs;
  protected readonly num = fmtNumber;
  protected readonly errorText = errorText;

  protected readonly state = toSignal(
    toObservable(this.trace).pipe(
      switchMap((id) => {
        if (!id) return of<PageState>({ status: 'idle' });
        if (!TRACE_ID_PATTERN.test(id)) return of<PageState>({ status: 'not_found' });
        return this.api.get(id).pipe(
          map((trace): PageState => ({ status: 'ready', trace })),
          startWith<PageState>({ status: 'loading' }),
          catchError((err: unknown) =>
            of<PageState>(
              errorCode(err) === 'trace_not_found'
                ? { status: 'not_found' }
                : { status: 'error', message: err instanceof Error ? err.message : 'Something went wrong.' },
            ),
          ),
        );
      }),
    ),
    { initialValue: { status: 'idle' } as PageState },
  );

  protected readonly loaded = computed(() => {
    const s = this.state();
    return s.status === 'ready' ? s.trace : null;
  });

  /** The workflow diagram, only for traces in which the LangGraph workflow ran. */
  protected readonly graph = toSignal(
    toObservable(computed(() => !!this.loaded()?.spans.some((s) => s.name === 'graph.run'))).pipe(
      switchMap((needed) =>
        needed
          ? this.api.answerGraph().pipe(
              map((graph): GraphState => ({ status: 'ready', graph })),
              catchError(() => of<GraphState>({ status: 'error' })),
            )
          : of<GraphState>({ status: 'none' }),
      ),
    ),
    { initialValue: { status: 'none' } as GraphState },
  );

  protected readonly summary = computed(() => {
    const t = this.loaded();
    return t ? summary(t) : null;
  });
  protected readonly retrievals = computed(() => {
    const t = this.loaded();
    return t ? byName(t, 'retrieval').sort((a, b) => a.startMs - b.startMs) : [];
  });
  protected readonly ollama = computed(() => {
    const t = this.loaded();
    return t ? ollamaTimings(t) : [];
  });
  protected readonly localModels = computed(() => {
    const t = this.loaded();
    return t ? modelUses(t) : [];
  });
  /** What the document answer turned out to be (a 200 response can still be "I don't know"). */
  protected readonly answerResult = computed(() => {
    const t = this.loaded();
    if (!t) return null;
    const abstain = t.spans.find((s) => s.name === 'answer.abstain');
    if (abstain) return { declined: true, reason: String(abstain.meta['reason'] ?? '') };
    const compose = t.spans.find((s) => s.name === 'answer.compose' && typeof s.meta['status'] === 'string');
    return compose ? { declined: false, reason: String(compose.meta['status']) } : null;
  });
  protected readonly abstainText = abstainText;

  protected readonly hasAttemptsView = computed(() => {
    const t = this.loaded();
    return !!t && t.spans.some((s) => s.name === 'llm.generate_structured' || s.name === 'answer.abstain');
  });

  protected setMode(mode: ExplainMode): void {
    this.mode.set(mode);
    try {
      localStorage.setItem(MODE_KEY, mode);
    } catch {
      // this visit only
    }
  }

  protected toggleTracing(): void {
    this.registry.setEnabled(!this.registry.enabled());
  }

  protected opLabel(op: string): string {
    return this.labels[op] ?? op;
  }

  protected time(at: number): string {
    return new Date(at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  /** Whether Ollama reported any of its timings for this call. */
  protected reported(o: OllamaTiming): boolean {
    return [o.loadMs, o.promptEvalMs, o.evalMs, o.totalMs].some((v) => v !== null);
  }

  /** The bar's full width: Ollama's total, or (if it didn't report one) the parts it reported. */
  protected ollamaBase(o: OllamaTiming): number | null {
    return o.totalMs ?? [o.loadMs, o.promptEvalMs, o.evalMs].reduce<number>((a, v) => a + (v ?? 0), 0);
  }

  protected timing(ms: number | null): string {
    return ms === null ? 'not reported' : fmtMs(ms);
  }

  protected share(part: number | null, total: number | null): number {
    return part !== null && total ? Math.max(0, Math.min(100, (part / total) * 100)) : 0;
  }
}

function readMode(): ExplainMode {
  try {
    return localStorage.getItem(MODE_KEY) === 'technical' ? 'technical' : 'beginner';
  } catch {
    return 'beginner';
  }
}
