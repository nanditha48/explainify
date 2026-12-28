import { Component, DestroyRef, computed, effect, inject, input, linkedSignal, output, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { Trace } from '../../../models/trace.model';
import { Provenance } from '../../../shared/components/provenance/provenance';
import { journey } from '../../under-the-hood/journey';
import { stationLabel } from '../../under-the-hood/journey-text';
import { ExplainMode, abstainText } from '../../under-the-hood/stage-catalogue';
import { Part, SystemMap } from '../catalogue.model';
import { Parts } from '../rich-text';
import { EdgeState, Spotlight } from './map-canvas';

export type JourneyKind = 'general' | 'document' | 'yours';

export interface PlayerStep {
  components: string[];
  say: Part[];
  when: Part[] | null;
  /** Real steps only: recorded steps no part of the map records. */
  unmapped: string[];
  /** Real steps only: this step ran more than once in the request (a retry). */
  again: boolean;
  /** Real steps only: several stages ran at the same time. */
  parallel: boolean;
}

const STEP_MS = 3200;

/**
 * "I ask Explainify a question. What happens next?" A compact player docked under the map. Two
 * illustrated walkthroughs (from the reviewed tours in learning/system-map.toml, each step tied to
 * real components and spans), and, when a recorded request is laid over the map, the steps that
 * request really took: in order, side by side where they ran at the same time, with retries and
 * declining only when they happened.
 *
 * While it is in use, it tells the map what to show: the current step's parts, the earlier steps'
 * parts, and the catalogue's arrows from the previous step into this one (for a recorded request,
 * only arrows the recording shows as used, or whose two ends both ran).
 */
@Component({
  selector: 'app-question-journey',
  imports: [Provenance, Parts, RouterLink],
  template: `
    <section class="dock" [class.engaged]="engaged()" aria-labelledby="h-journey">
      <div class="top">
        <h2 id="h-journey">I ask a question. What happens next?</h2>
        <div class="kinds" role="group" aria-label="Which question">
          <button type="button" [class.active]="kind() === 'general'" [attr.aria-pressed]="kind() === 'general'" (click)="choose('general')">💬 General question</button>
          <button type="button" [class.active]="kind() === 'document'" [attr.aria-pressed]="kind() === 'document'" (click)="choose('document')">📄 Question about a PDF</button>
          @if (trace()) {
            <button type="button" [class.active]="kind() === 'yours'" [attr.aria-pressed]="kind() === 'yours'" (click)="choose('yours')">⏺ Your recorded request</button>
          }
        </div>
        @if (kind() === 'yours') {
          <app-provenance kind="live" detail="your recorded request" />
        } @else {
          <app-provenance kind="illustration" detail="the real parts, a typical path" />
        }
        @if (engaged()) {
          <button type="button" class="exit" (click)="exit()" aria-label="Leave the walkthrough and show the whole map">✕</button>
        }
      </div>

      @let st = current();
      @if (st) {
        <div class="main">
          <div class="buttons">
            <button type="button" class="nav" (click)="go(index() - 1)" [disabled]="index() === 0" aria-label="Previous step">◀</button>
            <button type="button" class="play" (click)="toggle()">{{ playing() ? '❚❚ Pause' : index() > 0 && engaged() ? '▶ Resume' : '▶ Play' }}</button>
            <button type="button" class="nav" (click)="go(index() + 1)" [disabled]="index() >= steps().length - 1" aria-label="Next step">▶</button>
          </div>
          <div class="caption" aria-live="polite">
            <span class="n">Step {{ index() + 1 }} of {{ steps().length }}</span>
            @if (question(); as q) { <span class="q">“{{ q }}”</span> }
            <p class="say"><app-parts [parts]="st.say" /></p>
            <div class="chips">
              @if (st.parallel) { <span class="chip parallel">⇉ At the same time</span> }
              @if (st.again) { <span class="chip again">↻ Ran more than once: a retry was recorded</span> }
              @if (st.when) { <span class="chip when">Only sometimes: <app-parts [parts]="st.when" /></span> }
              @if (st.unmapped.length) { <span class="chip when">Also recorded, not on the map: @for (u of st.unmapped; track u) {<code>{{ u }}</code> }</span> }
            </div>
          </div>
          @if (kind() === 'yours' && trace(); as t) {
            <a class="full" routerLink="/under-the-hood/journey" [queryParams]="{ trace: t.traceId }">Full journey with timings</a>
          }
        </div>
        <ol class="dots" aria-label="Steps">
          @for (s of steps(); track $index) {
            <li>
              <button type="button" [class.done]="$index < index()" [class.now]="$index === index()" (click)="go($index)"
                      [attr.aria-label]="'Step ' + ($index + 1)" [attr.aria-current]="$index === index() ? 'step' : null"></button>
            </li>
          }
        </ol>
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
  /** The overlaid request's arrow states (null without one). */
  readonly edgeStates = input<Map<string, EdgeState> | null>(null);
  /** What the map should show for the current step; null while the walkthrough isn't in use. */
  readonly spot = output<Spotlight | null>();

  /** Starts on your request when one is laid over the map, otherwise on a general question. */
  protected readonly kind = linkedSignal<Trace | null, JourneyKind>({
    source: () => this.trace(),
    computation: (t) => (t ? 'yours' : 'general'),
  });
  protected readonly index = linkedSignal<JourneyKind, number>({ source: () => this.kind(), computation: () => 0 });
  protected readonly playing = signal(false);
  /** The map is spotlighted only once the learner uses the walkthrough. */
  protected readonly engaged = signal(false);
  private timer: ReturnType<typeof setInterval> | null = null;

  protected readonly question = computed(() =>
    this.kind() === 'yours' ? null : (this.map().tours.find((t) => t.id === this.kind())?.question ?? null),
  );

  readonly steps = computed<PlayerStep[]>(() => {
    const kind = this.kind();
    if (kind !== 'yours') {
      return (this.map().tours.find((t) => t.id === kind)?.steps ?? []).map((s) => ({
        components: s.components, say: s.say, when: s.when, unmapped: [], again: false, parallel: false,
      }));
    }
    const t = this.trace();
    return t ? realSteps(this.map(), t, this.mode()) : [];
  });
  protected readonly current = computed(() => this.steps()[this.index()] ?? null);

  /** The map's view of the current step. */
  readonly spotlight = computed<Spotlight | null>(() => {
    if (!this.engaged()) return null;
    const steps = this.steps();
    const i = this.index();
    const cur = steps[i];
    if (!cur) return null;
    const active = new Set(cur.components);
    const prev = new Set(i > 0 ? steps[i - 1].components : []);
    const trail = new Set(steps.slice(0, i).flatMap((s) => s.components));
    const states = this.kind() === 'yours' ? this.edgeStates() : null;
    const edges = new Set<string>();
    for (const c of this.map().components) {
      for (const d of c.dependsOn) {
        if (!active.has(d.to) || c.id === d.to) continue;
        if (!prev.has(c.id) && !active.has(c.id)) continue;
        const key = `${c.id}>${d.to}`;
        // For a recorded request, only arrows the recording supports.
        if (states && states.get(key) !== 'traced' && states.get(key) !== 'both') continue;
        edges.add(key);
      }
    }
    return { active, trail, edges };
  });

  constructor() {
    effect(() => this.spot.emit(this.spotlight()));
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

  /** Leave the walkthrough: the map goes back to showing everything. */
  protected exit(): void {
    this.stop();
    this.engaged.set(false);
    this.index.set(0);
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
    return {
      components: [...comps],
      say,
      when: null,
      unmapped,
      again: step.stations.some((s) => s.run > 1 || s.inner.filter((i) => i.name === 'llm.attempt').length > 1),
      parallel: step.stations.length > 1,
    };
  });
}
