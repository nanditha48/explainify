import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, shareReplay, throwError } from 'rxjs';
import { Trace, WorkflowGraph } from '../models/trace.model';
import { API_BASE, toUserError } from './http-explanation-api';

/** Read-only access to execution traces and the answer workflow's structure. */
@Injectable({ providedIn: 'root' })
export class TracesApi {
  private readonly http = inject(HttpClient);
  private graph$: Observable<WorkflowGraph> | null = null;

  get(traceId: string): Observable<Trace> {
    return this.http
      .get<Trace>(`${API_BASE}/traces/${encodeURIComponent(traceId)}`)
      .pipe(catchError((e) => throwError(() => toUserError(e))));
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
