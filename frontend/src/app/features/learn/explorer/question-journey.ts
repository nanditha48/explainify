import { Component, DestroyRef, computed, effect, inject, input, linkedSignal, output, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { Trace } from '../../../models/trace.model';
import { Provenance } from '../../../shared/components/provenance/provenance';
import { journey } from '../../under-the-hood/journey';
import { stationLabel } from '../../under-the-hood/journey-text';
import { ExplainMode, abstainText } from '../../under-the-hood/stage-catalogue';
import { Part, SystemMap } from '../catalogue.model';
import { Parts } from '../rich-text';

export type JourneyKind = 'general' | 'document' | 'yours';

export interface PlayerStep {
  components: string[];
  say: Part[];
  when: Part[] | null;
  /** Real steps only: recorded steps no part of the map records. */
  unmapped: string[];
  /** Real steps only: this step ran more than once in the request (a retry). */
  again: boolean;
}

const STEP_MS = 2600;

/**
 * "I ask Explainify a question. What happens next?" Two illustrated walkthroughs (from the
 * reviewed tours in learning/system-map.toml, each step tied to real components and spans), and,
 * when a recorded request is laid over the map, the steps that request really took: in order,
 * side by side where they ran at the same time, with retries and declining only when they happened.
 */
@Component({
  selector: 'app-question-journey',
  imports: [Provenance, Parts, RouterLink],
  template: `
    <section class="player" aria-labelledby="h-journey">
      <div class="head">
        <h2 id="h-journey">I ask a question. What happens next?</h2>
        @if (kind() === 'yours') {
          <app-provenance kind="live" detail="your recorded request" />
        } @else {
          <app-provenance kind="illustration" detail="the real parts, a typical path" />
        }
      </div>
      <div class="kinds" role="group" aria-label="Which question">
        <button type="button" [class.active]="kind() === 'general'" [attr.aria-pressed]="kind() === 'general'" (click)="choose('general')">💬 A general question</button>
        <button type="button" [class.active]="kind() === 'document'" [attr.aria-pressed]="kind() === 'document'" (click)="choose('document')">📄 A question about a PDF</button>
        @if (trace()) {
          <button type="button" [class.active]="kind() === 'yours'" [attr.aria-pressed]="kind() === 'yours'" (click)="choose('yours')">⏺ Your recorded request</button>
        }
      </div>
      @if (question(); as q) {
        <p class="q">“{{ q }}”</p>
      }

      @let st = current();
      @if (st) {
        <ol class="dots" aria-label="Steps">
          @for (s of steps(); track $index) {
            <li>
              <button type="button" [class.done]="$index < index()" [class.now]="$index === index()" (click)="go($index)"
                      [attr.aria-label]="'Step ' + ($index + 1)" [attr.aria-current]="$index === index() ? 'step' : null"></button>
            </li>
          }
        </ol>
        <div class="caption" aria-live="polite">
          <span class="n">{{ index() + 1 }} / {{ steps().length }}</span>
          <p><app-parts [parts]="st.say" /></p>
          @if (st.again) { <p class="again">This happened more than once: a retry was recorded in your request.</p> }
          @if (st.when) { <p class="when">Only sometimes: <app-parts [parts]="st.when" /></p> }
          @if (st.unmapped.length) { <p class="when">Also recorded here, not on the map: @for (u of st.unmapped; track u) {<code>{{ u }}</code> }</p> }
        </div>
        <div class="buttons">
          <button type="button" (click)="go(index() - 1)" [disabled]="index() === 0">◀ Back</button>
          <button type="button" class="play" (click)="toggle()">{{ playing() ? '❚❚ Pause' : '▶ Play' }}</button>
          <button type="button" (click)="go(index() + 1)" [disabled]="index() >= steps().length - 1">Next ▶</button>
          @if (kind() === 'yours' && trace(); as t) {
            <a class="full" routerLink="/under-the-hood/journey" [queryParams]="{ trace: t.traceId }">Full journey with timings</a>
          }
        </div>
      } @else {
        <p class="muted">Nothing was recorded for this request.</p>
      }
    </section>
  `,
  styleUrl: './question-journey.scss',
})
export class QuestionJourney {
  readonly map = input.required<SystemMap>();
  readonly trace = input<Trace | null>(null);
  readonly mode = input<ExplainMode>('beginner');
  /** The components of the current step, for the map to spotlight. */
  readonly focus = output<Set<string>>();

  /** Starts on your request when one is laid over the map, otherwise on a general question. */
  protected readonly kind = linkedSignal<Trace | null, JourneyKind>({
    source: () => this.trace(),
    computation: (t) => (t ? 'yours' : 'general'),
  });
  protected readonly index = linkedSignal<JourneyKind, number>({ source: () => this.kind(), computation: () => 0 });
  protected readonly playing = signal(false);
  /** The map is spotlighted only once the learner uses the walkthrough. */
  private readonly engaged = signal(false);
  private timer: ReturnType<typeof setInterval> | null = null;

  protected readonly question = computed(() =>
    this.kind() === 'yours' ? null : (this.map().tours.find((t) => t.id === this.kind())?.question ?? null),
  );

  readonly steps = computed<PlayerStep[]>(() => {
    const kind = this.kind();
    if (kind !== 'yours') {
      return (this.map().tours.find((t) => t.id === kind)?.steps ?? []).map((s) => ({
        components: s.components, say: s.say, when: s.when, unmapped: [], again: false,
      }));
    }
    const t = this.trace();
    return t ? realSteps(this.map(), t, this.mode()) : [];
  });
  protected readonly current = computed(() => this.steps()[this.index()] ?? null);

  constructor() {
    effect(() => this.focus.emit(new Set(this.engaged() ? (this.current()?.components ?? []) : [])));
    inject(DestroyRef).onDestroy(() => this.stop());
  }

  protected choose(kind: JourneyKind): void {
    this.stop();
    this.engaged.set(true);
    this.kind.set(kind);
  }

  go(i: number): void {
    this.engaged.set(true);
    this.index.set(Math.max(0, Math.min(this.steps().length - 1, i)));
  }

  protected toggle(): void {
    if (this.playing()) return this.stop();
    if (this.index() >= this.steps().length - 1) this.index.set(0);
    this.playing.set(true);
    this.engaged.set(true);
    this.timer = setInterval(() => {
      if (this.index() >= this.steps().length - 1) return this.stop();
      this.index.set(this.index() + 1);
    }, STEP_MS);
  }

  private stop(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.playing.set(false);
  }
}

/**
 * The steps a recorded request really took: the M4 journey's steps (stations in start order,
 * side by side when their times overlapped), each placed on the map by its span names.
 */
export function realSteps(map: SystemMap, trace: Trace, mode: ExplainMode): PlayerStep[] {
  const owner = (name: string) => (Object.hasOwn(map.spanIndex, name) ? map.spanIndex[name] : null);
  return journey(trace).steps.map((step) => {
    const comps = new Set<string>();
    const unmapped: string[] = [];
    for (const st of step.stations) {
      const names = [st.name, ...st.inner.map((i) => i.name)];
      const own = owner(st.name);
      if (own) comps.add(own);
      else unmapped.push(st.name);
      for (const n of names.slice(1)) {
        const o = owner(n);
        if (o) comps.add(o);
      }
    }
    const labels = step.stations.map((s) => {
      let text = stationLabel(s, mode);
      if (s.name === 'answer.abstain' && typeof s.span?.meta['reason'] === 'string') {
        text += mode === 'beginner' ? ` — ${abstainText(s.span.meta['reason'])}` : ` (${s.span.meta['reason']})`;
      }
      return text;
    });
    const say: Part[] = [['t', step.stations.length > 1 ? `At the same time: ${labels.join(' · ')}` : labels[0]]];
    return { components: [...comps], say, when: null, unmapped, again: step.stations.some((s) => s.run > 1 || s.inner.filter((i) => i.name === 'llm.attempt').length > 1) };
  });
}
