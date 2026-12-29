import { Injectable, computed, signal } from '@angular/core';

/** How far a learner has got with one concept. Understood always includes explored. */
export type ConceptState = 'new' | 'explored' | 'understood';

/** Where progress is kept: this browser's localStorage only. Nothing is sent to the server. */
export const PROGRESS_KEY = 'explainify.learn.progress';

const ID = /^[a-z0-9]+(-[a-z0-9]+)*$/;
/** More than the catalogue will ever hold; anything past it is ignored, never trusted. */
const MAX_IDS = 200;

interface Stored {
  v: 1;
  explored: string[];
  understood: string[];
}

interface Progress {
  explored: ReadonlySet<string>;
  understood: ReadonlySet<string>;
}

const EMPTY: Progress = { explored: new Set(), understood: new Set() };

function ids(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter((x): x is string => typeof x === 'string' && x.length <= 64 && ID.test(x))
    .slice(0, MAX_IDS);
}

/** Reads stored progress, tolerating a missing, old, malformed or unreadable value (it starts empty). */
export function readProgress(raw: string | null): Progress {
  if (!raw) return EMPTY;
  try {
    const data = JSON.parse(raw) as Partial<Stored> | null;
    if (!data || data.v !== 1) return EMPTY;
    const understood = new Set(ids(data.understood));
    return { explored: new Set([...ids(data.explored), ...understood]), understood };
  } catch {
    return EMPTY;
  }
}

function storage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

/**
 * Which concepts this browser has explored (opened) and understood (the learner said so). It is
 * only guidance: no concept is ever locked behind another, and there is no account. When storage
 * is unavailable (private mode, blocked), progress lasts until the tab is closed.
 */
@Injectable({ providedIn: 'root' })
export class LearningProgress {
  private readonly state = signal<Progress>(this.read());

  readonly explored = computed(() => this.state().explored);
  readonly understood = computed(() => this.state().understood);
  readonly any = computed(() => this.state().explored.size > 0);

  constructor() {
    // Another tab of Explainify changed it: follow along.
    if (typeof window !== 'undefined') {
      window.addEventListener('storage', (e) => {
        if (e.key === PROGRESS_KEY || e.key === null) this.state.set(this.read());
      });
    }
  }

  stateOf(id: string): ConceptState {
    const s = this.state();
    return s.understood.has(id) ? 'understood' : s.explored.has(id) ? 'explored' : 'new';
  }

  markExplored(id: string): void {
    if (!ID.test(id) || this.state().explored.has(id)) return;
    this.update((s) => ({ ...s, explored: new Set([...s.explored, id]) }));
  }

  /** Marks a concept understood (and so explored), or takes the mark away (it stays explored). */
  setUnderstood(id: string, understood: boolean): void {
    if (!ID.test(id)) return;
    this.update((s) => {
      const u = new Set(s.understood);
      if (understood) u.add(id);
      else u.delete(id);
      return { explored: new Set([...s.explored, id]), understood: u };
    });
  }

  /** Forgets all progress in this browser. */
  clear(): void {
    this.state.set(EMPTY);
    try {
      storage()?.removeItem(PROGRESS_KEY);
    } catch {
      // Unavailable storage: the in-memory progress is cleared, which is all there is.
    }
  }

  private update(change: (s: Progress) => Progress): void {
    const next = change(this.state());
    this.state.set(next);
    const stored: Stored = { v: 1, explored: [...next.explored], understood: [...next.understood] };
    try {
      storage()?.setItem(PROGRESS_KEY, JSON.stringify(stored));
    } catch {
      // Full or blocked storage: keep the progress for this tab only.
    }
  }

  private read(): Progress {
    try {
      return readProgress(storage()?.getItem(PROGRESS_KEY) ?? null);
    } catch {
      return EMPTY;
    }
  }
}
