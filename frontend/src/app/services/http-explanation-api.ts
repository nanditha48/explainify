import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, throwError } from 'rxjs';
import { Explanation, ExplanationRequest, Quiz, QuizRequest } from '../models/explanation.model';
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
    return new Error(
      'Can’t reach the Explainify backend. Make sure it is running on port 8000, then try again.',
    );
  }
  const message = (err.error as ApiErrorBody | null)?.error?.message;
  if (message) return new Error(message);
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
