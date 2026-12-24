import { Injectable } from '@angular/core';

/**
 * The anonymous learner session token (Phase 5, Stage 4), kept in this browser's localStorage and
 * sent as the X-Explainify-Session header (session-interceptor.ts).
 *
 * It is NOT a login. It is a random value that lets this browser find its own saved memory;
 * anyone who copies it can use that memory, and clearing site data loses it. The server stores
 * only its hash.
 */
export const SESSION_HEADER = 'X-Explainify-Session';
export const SESSION_STORAGE_KEY = 'explainify.session';

@Injectable({ providedIn: 'root' })
export class LearnerSession {
  token(): string | null {
    try {
      return localStorage.getItem(SESSION_STORAGE_KEY);
    } catch {
      return null; // storage unavailable (private mode): no session, everything still works
    }
  }

  set(token: string): void {
    try {
      localStorage.setItem(SESSION_STORAGE_KEY, token);
    } catch {
      // not remembered across reloads; this page still works
    }
  }

  clear(): void {
    try {
      localStorage.removeItem(SESSION_STORAGE_KEY);
    } catch {
      // nothing to clear
    }
  }
}

/** Per-tab conversation ids (sessionStorage): a conversation is short-term by design. */
export const conversationStore = {
  get(key: string): string | null {
    try {
      return sessionStorage.getItem(`explainify.conversation.${key}`);
    } catch {
      return null;
    }
  },
  set(key: string, id: string | null): void {
    try {
      if (id) sessionStorage.setItem(`explainify.conversation.${key}`, id);
      else sessionStorage.removeItem(`explainify.conversation.${key}`);
    } catch {
      // not remembered across reloads
    }
  },
  clearAll(): void {
    try {
      Object.keys(sessionStorage)
        .filter((k) => k.startsWith('explainify.conversation.'))
        .forEach((k) => sessionStorage.removeItem(k));
    } catch {
      // nothing to clear
    }
  },
};
