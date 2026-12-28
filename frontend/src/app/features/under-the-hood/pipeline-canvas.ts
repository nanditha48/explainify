import { Component, DestroyRef, computed, effect, inject, input, output, signal, untracked } from '@angular/core';
import { Provenance, ProvenanceKind } from '../../shared/components/provenance/provenance';
import { fmtMs } from './format';
import { Journey, Station, Step } from './journey';
import { KIND_GLYPH, KIND_LABEL, ordinal, stationLabel } from './journey-text';
import { Pace, ReplayPlan, replayPlan, speedLabel, stationAt, stepAt } from './replay';
import { ExplainMode, abstainText } from './stage-catalogue';

/**
 * The journey as a line of stations that light up in the order they really ran. Stations that
 * ran at the same time sit side by side on one step. The replay is a playback of the recorded
 * timings (see replay.ts); with reduced motion it doesn't move and shows the finished state.
 */
@Component({
  selector: 'app-pipeline-canvas',
  imports: [Provenance],
  templateUrl: './pipeline-canvas.html',
  styleUrl: './pipeline-canvas.scss',
})
export class PipelineCanvas {
  readonly journey = input.required<Journey>();
  readonly mode = input<ExplainMode>('beginner');
  readonly provenance = input<ProvenanceKind>('live');
  readonly provenanceDetail = input<string | null>(null);
  readonly selectedId = input<string | null>(null);
  /** Start playing when the journey is shown (ignored with reduced motion). */
  readonly autoplay = input(true);
  readonly select = output<string>();

  protected readonly pace = signal<Pace>('real');
  protected readonly t = signal(0);
  protected readonly playing = signal(false);
  /** Set while stepping by hand: steps up to this index are shown finished, later ones not reached. */
  protected readonly manualStep = signal<number | null>(null);
  protected readonly reducedMotion = prefersReducedMotion();

  protected readonly plan = computed<ReplayPlan>(() => replayPlan(this.journey(), this.pace()));
  protected readonly speed = computed(() => speedLabel(this.plan()));
  protected readonly current = computed(() => this.manualStep() ?? stepAt(this.plan(), this.t()));
  protected readonly finished = computed(
    () => this.manualStep() === null && this.t() >= this.plan().durationMs,
  );
  protected readonly label = (s: Station) => stationLabel(s, this.mode());
  protected readonly glyph = KIND_GLYPH;
  protected readonly kindLabel = KIND_LABEL;
  protected readonly fmt = fmtMs;
  protected readonly ordinal = ordinal;
  protected readonly abstainText = abstainText;

  private frame: number | null = null;
  private startedAt = 0;

  constructor() {
    inject(DestroyRef).onDestroy(() => this.stop());
    // A new journey (or pace) starts from the beginning, or shows the end state with reduced motion.
    effect(() => {
      this.journey();
      this.pace();
      untracked(() => {
        this.stop();
        this.manualStep.set(null);
        if (this.reducedMotion || !this.autoplay()) this.t.set(this.plan().durationMs);
        else this.play(0);
      });
    });
  }

  protected stateOf(s: Station) {
    const manual = this.manualStep();
    if (manual !== null) {
      const i = this.journey().steps.findIndex((st) => st.stations.includes(s));
      return { state: i <= manual ? ('done' as const) : ('pending' as const), progress: i <= manual ? 1 : 0 };
    }
    return stationAt(this.plan(), s, this.t());
  }

  protected stepState(i: number): 'pending' | 'active' | 'done' {
    const manual = this.manualStep();
    if (manual !== null) return i < manual ? 'done' : i === manual ? 'active' : 'pending';
    const w = this.plan().steps[i];
    if (!w || this.t() < w.start) return 'pending';
    return this.t() >= w.end && (i < this.plan().steps.length - 1 || this.finished()) ? 'done' : 'active';
  }

  protected durationText(s: Station): string {
    if (s.kind === 'browser') return '';
    return s.span && s.span.durationMs === 0 ? 'instant' : fmtMs(s.endMs - s.startMs);
  }

  /** The workflow decisions worth showing on the line: a retry, or the decision to decline. */
  protected notable(step: Step) {
    // Only the route into `abstain` is the decision; the route out of it carries the same reason.
    return step.decisions.filter((d) => d.retry || d.to === 'abstain');
  }

  protected toggle(): void {
    if (this.playing()) this.stop();
    else this.play(this.finished() ? 0 : this.t());
  }

  protected restart(): void {
    this.play(0);
  }

  protected stepBy(delta: number): void {
    this.stop();
    const last = this.plan().steps.length - 1;
    const next = Math.max(-1, Math.min(last, this.current() + delta));
    if (next === last) {
      this.manualStep.set(null);
      this.t.set(this.plan().durationMs);
    } else {
      this.manualStep.set(next);
    }
  }

  protected setPace(p: Pace): void {
    this.pace.set(p);
  }

  protected pick(s: Station): void {
    this.select.emit(s.id);
  }

  protected stationAria(s: Station): string {
    const st = this.stateOf(s).state;
    const parts = [this.label(s), this.durationText(s)];
    if (s.run > 1) parts.push(`${ordinal(s.run)} time`);
    if (s.tries.length > 1) parts.push(`${s.tries.length} tries`);
    if (s.tone === 'error') parts.push('failed');
    if (s.tone === 'attention') parts.push('needs attention');
    parts.push(st === 'done' ? 'finished' : st === 'active' ? 'running' : 'not reached yet in the replay');
    return parts.filter(Boolean).join(', ');
  }

  private play(from: number): void {
    this.stop();
    this.manualStep.set(null);
    if (this.reducedMotion || typeof requestAnimationFrame !== 'function') {
      this.t.set(this.plan().durationMs);
      return;
    }
    this.t.set(from);
    this.startedAt = now() - from;
    this.playing.set(true);
    const tick = () => {
      const t = Math.min(now() - this.startedAt, this.plan().durationMs);
      this.t.set(t);
      if (t >= this.plan().durationMs) {
        this.playing.set(false);
        this.frame = null;
        return;
      }
      this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }

  private stop(): void {
    if (this.frame !== null) cancelAnimationFrame(this.frame);
    this.frame = null;
    this.playing.set(false);
  }
}

function now(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function prefersReducedMotion(): boolean {
  try {
    return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}
