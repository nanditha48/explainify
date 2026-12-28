import { Journey, Station } from './journey';

/**
 * How a journey is replayed on screen. The ORDER and the PARALLELISM always come from the trace;
 * the pace only decides how real time is stretched onto the screen:
 *
 *   real   one linear clock: every real millisecond takes the same screen time, so long stages
 *          look long and stages that overlapped are lit together. The speed-up (or slow-down) is
 *          shown next to the controls.
 *   even   every step gets the same screen time, so very short steps are easy to follow. Inside a
 *          step, stations that ran in parallel keep their real proportions. Real durations stay
 *          in the labels.
 */

export type Pace = 'real' | 'even';

/** Real-proportion replays last about this long on screen, whatever the request took. */
export const REAL_MIN_MS = 2500;
export const REAL_MAX_MS = 9000;
/** Screen time per step in the even pace. */
export const EVEN_STEP_MS = 650;

export interface ReplayPlan {
  pace: Pace;
  /** Screen milliseconds for the whole replay. */
  durationMs: number;
  /** Real milliseconds per screen millisecond (real pace only; null for even). */
  speed: number | null;
  /** Each station's screen interval. */
  at: Map<string, { start: number; end: number }>;
  /** Each step's screen interval, in order. */
  steps: { start: number; end: number }[];
}

export function replayPlan(j: Journey, pace: Pace): ReplayPlan {
  const at = new Map<string, { start: number; end: number }>();
  const steps: { start: number; end: number }[] = [];
  const total = j.trace.durationMs;
  if (pace === 'real') {
    const durationMs = Math.min(REAL_MAX_MS, Math.max(REAL_MIN_MS, total));
    const speed = total > 0 ? total / durationMs : 1;
    const scale = (ms: number) => (total > 0 ? (ms / total) * durationMs : 0);
    for (const step of j.steps) {
      steps.push({ start: scale(step.startMs), end: scale(step.endMs) });
      for (const s of step.stations) at.set(s.id, { start: scale(s.startMs), end: scale(s.endMs) });
    }
    return { pace, durationMs, speed, at, steps };
  }
  j.steps.forEach((step, i) => {
    const start = i * EVEN_STEP_MS;
    steps.push({ start, end: start + EVEN_STEP_MS });
    const span = step.endMs - step.startMs;
    for (const s of step.stations) {
      // Within a step, parallel stations keep their real relative timing.
      const from = span > 0 ? (s.startMs - step.startMs) / span : 0;
      const to = span > 0 ? (s.endMs - step.startMs) / span : 1;
      at.set(s.id, { start: start + from * EVEN_STEP_MS, end: start + to * EVEN_STEP_MS });
    }
  });
  return { pace, durationMs: j.steps.length * EVEN_STEP_MS, speed: null, at, steps };
}

export type StationState = 'pending' | 'active' | 'done';

/** A station's state at screen time `t`, and how far through it is (0..1). */
export function stationAt(plan: ReplayPlan, station: Station, t: number): { state: StationState; progress: number } {
  const w = plan.at.get(station.id);
  if (!w || t < w.start) return { state: 'pending', progress: 0 };
  if (t >= w.end) return { state: 'done', progress: 1 };
  return { state: 'active', progress: w.end > w.start ? (t - w.start) / (w.end - w.start) : 1 };
}

/** The index of the step the replay is in at screen time `t` (-1 before the first). */
export function stepAt(plan: ReplayPlan, t: number): number {
  let current = -1;
  plan.steps.forEach((s, i) => {
    if (t >= s.start) current = i;
  });
  return current;
}

/** "4.2× faster than real time", "shown 1,000× slower than real time" or "real time". */
export function speedLabel(plan: ReplayPlan): string {
  if (plan.speed === null) return 'Even pace: real durations in the labels';
  const s = plan.speed;
  if (Math.abs(s - 1) < 0.05) return 'Real time';
  if (s > 1) return `${fmtFactor(s)}× faster than real time`;
  return `${fmtFactor(1 / s)}× slower than real time`;
}

function fmtFactor(f: number): string {
  return f >= 10 ? Math.round(f).toLocaleString() : f.toFixed(1);
}
