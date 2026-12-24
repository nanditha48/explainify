import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, defer, of, switchMap, tap, throwError } from 'rxjs';
import { Conversation, MemoryState, Preference, PreferenceKind } from '../models/memory.model';
import { API_BASE, errorCode, toUserError } from './http-explanation-api';
import { LearnerSession, conversationStore } from './learner-session';

/**
 * Learner memory and conversations (Phase 5, Stage 4).
 *
 * Like ExplanationApi, an abstract class used as the injection token. Pages inject it as
 * optional: without a provider (older tests, an offline demo) they behave exactly as before
 * Stage 4, with no conversations and no saved preferences.
 */
export abstract class MemoryApi {
  /** Whether this browser already has a session (no request is made). */
  abstract hasSession(): boolean;
  /** The session's memory, starting a session first if there is none (or it expired). */
  abstract memory(): Observable<MemoryState>;
  abstract setEnabled(enabled: boolean): Observable<MemoryState>;
  abstract addPreference(kind: PreferenceKind, value: string): Observable<Preference>;
  abstract updatePreference(id: number, value: string): Observable<Preference>;
  abstract deletePreference(id: number): Observable<void>;
  abstract clearPreferences(): Observable<void>;
  /** Delete the session, its preferences and its conversations, here and on the server. */
  abstract forget(): Observable<void>;
  abstract startConversation(
    kind: 'explain' | 'document',
    documentId?: number,
  ): Observable<Conversation>;
  abstract conversation(id: string): Observable<Conversation>;
  abstract deleteConversation(id: string): Observable<void>;
}

@Injectable()
export class HttpMemoryApi extends MemoryApi {
  private readonly http = inject(HttpClient);
  private readonly session = inject(LearnerSession);

  hasSession(): boolean {
    return this.session.token() !== null;
  }

  memory(): Observable<MemoryState> {
    return this.withSession(() => this.http.get<MemoryState>(`${API_BASE}/memory`));
  }

  setEnabled(enabled: boolean): Observable<MemoryState> {
    return this.withSession(() =>
      this.http.put<MemoryState>(`${API_BASE}/memory/settings`, { memoryEnabled: enabled }),
    );
  }

  addPreference(kind: PreferenceKind, value: string): Observable<Preference> {
    return this.withSession(() =>
      this.http.post<Preference>(`${API_BASE}/memory/preferences`, { kind, value }),
    );
  }

  updatePreference(id: number, value: string): Observable<Preference> {
    return this.call(this.http.put<Preference>(`${API_BASE}/memory/preferences/${id}`, { value }));
  }

  deletePreference(id: number): Observable<void> {
    return this.call(this.http.delete<void>(`${API_BASE}/memory/preferences/${id}`));
  }

  clearPreferences(): Observable<void> {
    return this.call(this.http.delete<void>(`${API_BASE}/memory/preferences`));
  }

  forget(): Observable<void> {
    const forgetLocally = () => {
      this.session.clear();
      conversationStore.clearAll();
    };
    if (!this.hasSession()) {
      forgetLocally();
      return of(undefined);
    }
    return this.http.delete<void>(`${API_BASE}/memory`).pipe(
      catchError((err) =>
        // Already gone on the server: forgetting locally finishes the job.
        errorCode(toUserError(err)) === 'session_not_found'
          ? of(undefined)
          : throwError(() => toUserError(err)),
      ),
      tap(forgetLocally),
    );
  }

  startConversation(kind: 'explain' | 'document', documentId?: number): Observable<Conversation> {
    const body = documentId ? { kind, documentId } : { kind };
    return this.withSession(() => this.http.post<Conversation>(`${API_BASE}/conversations`, body));
  }

  conversation(id: string): Observable<Conversation> {
    return this.call(this.http.get<Conversation>(`${API_BASE}/conversations/${id}`));
  }

  deleteConversation(id: string): Observable<void> {
    return this.call(this.http.delete<void>(`${API_BASE}/conversations/${id}`));
  }

  private call<T>(request: Observable<T>): Observable<T> {
    return request.pipe(catchError((err) => throwError(() => toUserError(err))));
  }

  /**
   * Run a request that needs a session: start one first if there is none, and start a fresh one
   * (once) if the server no longer knows this one (expired, or forgotten in another tab).
   */
  private withSession<T>(request: () => Observable<T>): Observable<T> {
    const create = () =>
      this.http
        .post<{ sessionToken: string }>(`${API_BASE}/memory/session`, {})
        .pipe(tap((s) => this.session.set(s.sessionToken)));
    const ensure = defer(() => (this.hasSession() ? of(null) : create()));
    return ensure.pipe(
      switchMap(() => request()),
      catchError((err) => {
        if (errorCode(toUserError(err)) !== 'session_not_found') return throwError(() => err);
        this.session.clear();
        conversationStore.clearAll(); // they belonged to the old session
        return create().pipe(switchMap(() => request()));
      }),
      catchError((err) => throwError(() => toUserError(err))),
    );
  }
}
