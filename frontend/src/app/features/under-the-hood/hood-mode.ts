import { Injectable, signal } from '@angular/core';
import { ExplainMode } from './stage-catalogue';

/** Where the Beginner/Technical choice is remembered (shared by every Under the Hood view). */
export const MODE_KEY = 'explainify.hood.mode';

/** The Beginner/Technical choice, shared by the Journey page and the "behind the scenes" panels. */
@Injectable({ providedIn: 'root' })
export class HoodMode {
  readonly mode = signal<ExplainMode>(readMode());

  set(mode: ExplainMode): void {
    this.mode.set(mode);
    try {
      localStorage.setItem(MODE_KEY, mode);
    } catch {
      // this visit only
    }
  }
}

function readMode(): ExplainMode {
  try {
    return localStorage.getItem(MODE_KEY) === 'technical' ? 'technical' : 'beginner';
  } catch {
    return 'beginner';
  }
}
