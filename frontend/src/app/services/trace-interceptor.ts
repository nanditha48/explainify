import { HttpErrorResponse, HttpInterceptorFn, HttpResponse } from '@angular/common/http';
import { inject } from '@angular/core';
import { tap } from 'rxjs';
import { TRACE_HEADER, TRACE_ID_HEADER } from '../models/trace.model';
import { API_BASE } from './http-explanation-api';
import { TraceRegistry } from './trace-registry';

/** The requests Under the Hood can explain: explanations, quizzes and document answers. */
const TRACEABLE: [RegExp, string][] = [
  [new RegExp(`^${API_BASE}/explain$`), 'explain'],
  [new RegExp(`^${API_BASE}/quiz$`), 'quiz'],
  [new RegExp(`^${API_BASE}/documents/\\d+/ask$`), 'ask'],
];

export function traceOperation(method: string, url: string): string | null {
  if (method !== 'POST') return null;
  return TRACEABLE.find(([pattern]) => pattern.test(url))?.[1] ?? null;
}

/**
 * Asks the backend to record an execution trace (X-Explainify-Trace: 1) for the requests above,
 * only when the learner has switched tracing on, and remembers which response came with which
 * trace. With tracing off the request passes through untouched and nothing is recorded.
 * The request body and the response are not changed.
 */
export const traceInterceptor: HttpInterceptorFn = (req, next) => {
  const registry = inject(TraceRegistry);
  const operation = traceOperation(req.method, req.url);
  if (!operation || !registry.enabled() || req.headers.has(TRACE_HEADER)) return next(req);
  // The browser's own round-trip time, for the journey (it stays in this tab).
  const sentAt = clock();
  return next(req.clone({ setHeaders: { [TRACE_HEADER]: '1' } })).pipe(
    tap({
      next: (event) => {
        if (!(event instanceof HttpResponse)) return;
        const id = event.headers.get(TRACE_ID_HEADER);
        if (id) registry.record(event.body, id, operation, true, clock() - sentAt);
      },
      error: (err: unknown) => {
        const id = err instanceof HttpErrorResponse ? err.headers?.get(TRACE_ID_HEADER) : null;
        if (id) registry.record(null, id, operation, false, clock() - sentAt);
      },
    }),
  );
};

function clock(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}
