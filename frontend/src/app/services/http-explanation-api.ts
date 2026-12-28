import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, throwError } from 'rxjs';
import { Explanation, ExplanationRequest, Quiz, QuizRequest } from '../models/explanation.model';
import { TRACE_ID_HEADER } from '../models/trace.model';
import { ExplanationApi } from './explanation-api';

/**
 * Relative URL on purpose: the browser calls its own origin (the Angular dev server on :4200),
 * and proxy.conf.json forwards /api/* to FastAPI on :8000. The backend's address, model name and
 * settings therefore never appear in frontend code.
 */
export const API_BASE = '/api';

/** Phase 2 implementation: real explanations from the FastAPI backend and the local LLM. */
@Injectable()
export class HttpExplanationApi extends ExplanationApi {
  private readonly http = inject(HttpClient);

  explain(request: ExplanationRequest): Observable<Explanation> {
    return this.http
      .post<Explanation>(`${API_BASE}/explain`, request)
      .pipe(catchError((err) => throwError(() => toUserError(err))));
  }

  quiz(request: QuizRequest): Observable<Quiz> {
    return this.http
      .post<Quiz>(`${API_BASE}/quiz`, request)
      .pipe(catchError((err) => throwError(() => toUserError(err))));
  }
}

/**
 * An Error whose message is safe to show, plus the backend's error code (e.g.
 * conversation_expired), so a page can react to a specific failure. Still an Error: everything
 * that only reads `message` is unchanged.
 */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code?: string,
    /** The backend's X-Request-ID for this request (Stage 5): finds its line in the server log. */
    readonly requestId?: string,
    /** The execution trace of the failed request (Part 2), when one was recorded. */
    readonly traceId?: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

/** Sent back on every API response (backend/app/core/observability.py). */
export const REQUEST_ID_HEADER = 'X-Request-ID';

export function errorCode(err: unknown): string | undefined {
  return err instanceof ApiError ? err.code : undefined;
}

/** The trace of a failed request, if it was traced. */
export function errorTraceId(err: unknown): string | undefined {
  return err instanceof ApiError ? err.traceId : undefined;
}

/** The backend's error body: see backend/app/main.py. */
interface ApiErrorBody {
  error?: { code?: string; message?: string };
}

/**
 * Turn any HTTP failure into an Error with a message a learner can act on.
 *   status 0   → the request never got a response (backend not running, network down)
 *   4xx / 5xx  → the backend explains what went wrong in { error: { message } }
 */
export function toUserError(err: unknown): Error {
  if (!(err instanceof HttpErrorResponse)) {
    return err instanceof Error ? err : new Error('Something went wrong.');
  }
  if (err.status === 0) {
    return new ApiError(
      'Can’t reach the Explainify backend. Make sure it is running on port 8000, then try again.',
      0,
    );
  }
  const body = (err.error as ApiErrorBody | null)?.error;
  if (body?.message) {
    return new ApiError(
      body.message,
      err.status,
      body.code,
      err.headers?.get(REQUEST_ID_HEADER) ?? undefined,
      err.headers?.get(TRACE_ID_HEADER) ?? undefined,
    );
  }
  // A 5xx without our error body: typically the dev-server proxy answering for a backend that is
  // not running (it replies 500), or a crash the backend didn't handle.
  if (err.status >= 500) {
    return new Error(
      'The Explainify backend isn’t responding. Make sure it is running on port 8000, then try again.',
    );
  }
  // A 404 without our error body means the request never reached FastAPI: usually a dev server that
  // was started before proxy.conf.json existed, so /api isn't forwarded.
  if (err.status === 404) {
    return new Error(
      'The API wasn’t found. Restart the frontend (npm start) so /api is forwarded to the backend.',
    );
  }
  return new Error(`Something went wrong (HTTP ${err.status}). Please try again.`);
}
