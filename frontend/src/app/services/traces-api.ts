import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, of, shareReplay, tap, throwError } from 'rxjs';
import { TRACE_ID_PATTERN, Trace, WorkflowGraph } from '../models/trace.model';
import { API_BASE, errorCode, toUserError } from './http-explanation-api';
import { SAVED_TRACES_KEY } from './trace-registry';

const MAX_SAVED = 20;

/**
 * Read-only access to execution traces and the answer workflow's structure.
 *
 * Traces live 30 minutes on the server. So that a journey can still be replayed later in the same
 * tab, every trace this tab opened is also kept in sessionStorage: the same sanitised data the
 * server returned, for this tab only, at most 20, and cleared with the recent list. The server is
 * always asked first; the saved copy is used only when the server no longer has the trace.
 */
@Injectable({ providedIn: 'root' })
export class TracesApi {
  private readonly http = inject(HttpClient);
  private graph$: Observable<WorkflowGraph> | null = null;
  private readonly fromSaved = new WeakSet<Trace>();

  get(traceId: string): Observable<Trace> {
    return this.http.get<Trace>(`${API_BASE}/traces/${encodeURIComponent(traceId)}`).pipe(
      tap((trace) => saveCopy(trace)),
      catchError((e) => {
        const error = toUserError(e);
        if (errorCode(error) === 'trace_not_found') {
          const saved = savedCopy(traceId);
          if (saved) {
            this.fromSaved.add(saved);
            return of(saved);
          }
        }
        return throwError(() => error);
      }),
    );
  }

  /** True when this tab kept a copy of the trace (so it can still be shown after the server forgets it). */
  hasSavedCopy(traceId: string): boolean {
    return savedCopy(traceId) !== null;
  }

  /** True when `trace` is this tab's saved copy (the server no longer had it). */
  isSavedCopy(trace: Trace): boolean {
    return this.fromSaved.has(trace);
  }

  /** The compiled LangGraph workflow (nodes and edges); it doesn't change while the server runs. */
  answerGraph(): Observable<WorkflowGraph> {
    this.graph$ ??= this.http.get<WorkflowGraph>(`${API_BASE}/workflows/answer-graph`).pipe(
      catchError((e) => {
        this.graph$ = null;
        return throwError(() => toUserError(e));
      }),
      shareReplay(1),
    );
    return this.graph$;
  }
}

function readSaved(): Trace[] {
  try {
    const parsed: unknown = JSON.parse(sessionStorage.getItem(SAVED_TRACES_KEY) ?? '[]');
    return Array.isArray(parsed) ? parsed.filter(isTrace).slice(0, MAX_SAVED) : [];
  } catch {
    return [];
  }
}

function isTrace(t: unknown): t is Trace {
  const x = t as Trace;
  return !!x && typeof x.traceId === 'string' && TRACE_ID_PATTERN.test(x.traceId) && Array.isArray(x.spans)
    && typeof x.durationMs === 'number' && !!x.outcome;
}

function saveCopy(trace: Trace): void {
  if (!isTrace(trace)) return;
  try {
    const next = [trace, ...readSaved().filter((t) => t.traceId !== trace.traceId)].slice(0, MAX_SAVED);
    sessionStorage.setItem(SAVED_TRACES_KEY, JSON.stringify(next));
  } catch {
    // storage full or unavailable: the server copy is all there is
  }
}

function savedCopy(traceId: string): Trace | null {
  return readSaved().find((t) => t.traceId === traceId) ?? null;
}
