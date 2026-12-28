import { Injectable, signal } from '@angular/core';
import { TRACE_ID_PATTERN } from '../models/trace.model';

/**
 * Which response came with which execution trace, and the setting that asks for traces at all.
 *
 * Tracing is opt-in: it is off until the learner switches it on in Under the Hood, and only then
 * does the browser send X-Explainify-Trace: 1. With it off, no request is traced and no result
 * has a trace link.
 *
 * The trace interceptor records each traced response body here. A page that shows a result asks
 * `idFor(result)` to link it to its own trace, so there is no "latest trace" guessing: a link
 * always opens the trace of the request that produced what is on screen.
 *
 * A trace id is not a secret and not a login; the server binds each trace to this browser's
 * learner session (when there is one) and forgets it after 30 minutes.
 */
export const TRACE_PREF_KEY = 'explainify.traces';
const RECENT_KEY = 'explainify.traces.recent';
const MAX_RECENT = 20;

export interface RecentTrace {
  id: string;
  operation: string;
  /** Epoch milliseconds, when the response arrived. */
  at: number;
  ok: boolean;
}

@Injectable({ providedIn: 'root' })
export class TraceRegistry {
  private readonly byResult = new WeakMap<object, string>();
  /** Whether this browser asks the server to record traces (off unless the learner switched it on). */
  readonly enabled = signal(readEnabled());
  readonly recent = signal<RecentTrace[]>(readRecent());

  record(body: unknown, id: string, operation: string, ok: boolean): void {
    if (!TRACE_ID_PATTERN.test(id)) return;
    if (body !== null && typeof body === 'object') this.byResult.set(body, id);
    const next = [{ id, operation, at: Date.now(), ok }, ...this.recent().filter((r) => r.id !== id)]
      .slice(0, MAX_RECENT);
    this.recent.set(next);
    try {
      sessionStorage.setItem(RECENT_KEY, JSON.stringify(next));
    } catch {
      // not remembered across reloads
    }
  }

  /** The trace of the request that produced `result`, if it was traced. */
  idFor(result: unknown): string | null {
    return result !== null && typeof result === 'object' ? (this.byResult.get(result) ?? null) : null;
  }

  setEnabled(on: boolean): void {
    this.enabled.set(on);
    try {
      localStorage.setItem(TRACE_PREF_KEY, on ? 'on' : 'off');
    } catch {
      // this tab only
    }
  }

  clearRecent(): void {
    this.recent.set([]);
    try {
      sessionStorage.removeItem(RECENT_KEY);
    } catch {
      // nothing to clear
    }
  }
}

function readEnabled(): boolean {
  try {
    return localStorage.getItem(TRACE_PREF_KEY) === 'on';
  } catch {
    return false;
  }
}

function readRecent(): RecentTrace[] {
  try {
    const parsed: unknown = JSON.parse(sessionStorage.getItem(RECENT_KEY) ?? '[]');
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (r): r is RecentTrace =>
          !!r &&
          typeof r.id === 'string' &&
          TRACE_ID_PATTERN.test(r.id) &&
          typeof r.operation === 'string' &&
          typeof r.at === 'number',
      )
      .slice(0, MAX_RECENT);
  } catch {
    return [];
  }
}
