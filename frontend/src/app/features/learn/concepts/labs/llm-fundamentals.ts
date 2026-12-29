import { Component, computed, signal } from '@angular/core';
import prompts from '../../recorded/prompts.json';
import { LabHead, fmt, stepper } from '../lab-kit';
import type { Lab } from '.';

/**
 * Illustrative next-token candidates. The words and probabilities are made up for teaching (a real
 * model scores ~128,000 possible tokens at every step); they are labelled as an illustration.
 */
const STEPS: { chosen: string; options: [string, number][] }[] = [
  { chosen: 'Gears', options: [['Gears', 0.62], ['Bikes', 0.21], ['Because', 0.11], ['They', 0.06]] },
  { chosen: ' let', options: [[' let', 0.48], [' help', 0.3], [' make', 0.15], [' are', 0.07]] },
  { chosen: ' your', options: [[' your', 0.71], [' you', 0.18], [' riders', 0.08], [' the', 0.03]] },
  { chosen: ' legs', options: [[' legs', 0.66], [' feet', 0.2], [' body', 0.1], [' bike', 0.04]] },
  { chosen: ' turn', options: [[' turn', 0.38], [' pedal', 0.35], [' work', 0.2], [' spin', 0.07]] },
  { chosen: ' at', options: [[' at', 0.82], [' with', 0.1], [' in', 0.06], [' to', 0.02]] },
  { chosen: ' a', options: [[' a', 0.9], [' the', 0.07], [' an', 0.02], [' one', 0.01]] },
  { chosen: ' comfortable', options: [[' comfortable', 0.44], [' steady', 0.31], [' easy', 0.19], [' good', 0.06]] },
  { chosen: ' speed', options: [[' speed', 0.57], [' pace', 0.29], [' rate', 0.1], [' rhythm', 0.04]] },
  { chosen: '.', options: [['.', 0.86], [',', 0.09], [' while', 0.04], ['!', 0.01]] },
];

@Component({
  selector: 'app-llm-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Writing one piece at a time" kind="illustration" detail="made-up probabilities" />
      <div class="stage">
        <p class="note">Question: “Why do bikes have gears?” · the answer so far:</p>
        <p class="say" aria-live="polite">
          @for (s of steps.slice(0, play.step() + 1); track $index) {
            <span class="tok" [style.--h]="($index * 37) % 360">{{ s.chosen }}</span>
          }<span class="cursor" aria-hidden="true">▍</span>
        </p>
        <p class="note">What could come next (the model scores every possible piece, then one is picked):</p>
        <ul class="rows" aria-label="Candidates for the next piece">
          @for (o of next(); track o[0]) {
            <li class="row" [class.hot]="o[0] === nextChosen()">
              <code class="txt">“{{ o[0] }}”</code>
              <span class="bar" style="flex: 2"><i [style.width.%]="o[1] * 100"></i></span>
              <span class="num">{{ (o[1] * 100).toFixed(0) }}%</span>
            </li>
          }
        </ul>
      </div>
      <div class="play">
        <button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button>
        <button type="button" (click)="play.go(play.step() - 1)" aria-label="Previous step">‹</button>
        <button type="button" (click)="play.go(play.step() + 1)" aria-label="Next step">›</button>
        <span class="num">step {{ play.step() + 1 }} of {{ steps.length }}</span>
      </div>
      <p class="note">
        That loop is the whole trick: read everything so far, score every possible next piece, pick one, add it,
        repeat. llama3.1 does this inside Ollama on your machine for every piece of every answer.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `.cursor { animation: blink 1s steps(1) infinite; } @keyframes blink { 50% { opacity: 0; } } @media (prefers-reduced-motion: reduce) { .cursor { animation: none; } }`,
})
export class LlmVisual {
  protected readonly steps = STEPS;
  protected readonly play = stepper(() => STEPS.length, 1300);
  protected readonly next = computed(() => STEPS[Math.min(this.play.step() + 1, STEPS.length - 1)].options);
  protected readonly nextChosen = computed(() => STEPS[Math.min(this.play.step() + 1, STEPS.length - 1)].chosen);
}

/** Made-up scores ("logits") for the next word, to show what temperature does. The maths is the real softmax. */
const LOGITS: [string, number][] = [
  ['speed', 4.0], ['pace', 3.4], ['rate', 2.6], ['rhythm', 1.9], ['angle', 0.6], ['banana', -1.5],
];

export function softmax(logits: number[], temperature: number): number[] {
  const scaled = logits.map((l) => l / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((s) => Math.exp(s - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

/** Which candidates top-p sampling keeps: the most likely ones until their probabilities reach p. */
export function nucleus(probs: number[], p: number): boolean[] {
  const order = probs.map((q, i) => [q, i] as const).sort((a, b) => b[0] - a[0]);
  const keep = new Array(probs.length).fill(false);
  let total = 0;
  for (const [q, i] of order) {
    keep[i] = true;
    total += q;
    if (total >= p) break;
  }
  return keep;
}

interface PromptRecord { style: string; temperature: number; topP: number }

@Component({
  selector: 'app-llm-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Turn the temperature dial" kind="illustration" detail="made-up scores, real softmax maths" />
      <p class="say">“Gears let your legs turn at a comfortable ___”</p>
      <div class="controls">
        <label>Temperature {{ temperature().toFixed(2) }}
          <input type="range" min="0.05" max="1.5" step="0.05" [value]="temperature()" (input)="temperature.set(+$any($event.target).value)" aria-label="Temperature" />
        </label>
        <label><input type="checkbox" [checked]="useTopP()" (change)="useTopP.set($any($event.target).checked)" /> Keep only the top {{ topP * 100 }}% (top-p)</label>
      </div>
      <ul class="rows" aria-label="Probability of each next word">
        @for (w of rows(); track w.word) {
          <li class="row" [class.hot]="w.word === sampled()" [style.opacity]="w.kept ? 1 : 0.4">
            <code class="txt">{{ w.word }}</code>
            <span class="bar" style="flex: 2"><i [style.width.%]="w.p * 100"></i></span>
            <span class="num">{{ (w.p * 100).toFixed(1) }}%</span>
          </li>
        }
      </ul>
      <div class="play">
        <button type="button" (click)="sample()">Pick a word</button>
        @if (sampled(); as s) { <span>Picked: <strong>{{ s }}</strong></span> }
      </div>
      <div class="stage">
        <app-lab-head title="The temperatures Explainify uses" kind="code" detail="from build_explanation_prompt()" />
        <div class="chips" role="group" aria-label="Set the temperature to one Explainify uses">
          @for (p of real; track p.style) {
            <button type="button" class="chip" [class.on]="temperature() === p.temperature" (click)="temperature.set(p.temperature)">
              {{ p.style }} · {{ p.temperature }}
            </button>
          }
        </div>
        <p class="note">
          Low temperature sharpens the scores, so the likeliest word nearly always wins: steady, repeatable text
          (the technical style uses {{ real[2].temperature }}). Higher temperature flattens them, so less likely
          words get a chance: livelier, less predictable text. Every style also uses top-p {{ topP }}.
        </p>
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class LlmExperiment {
  protected readonly real = (prompts.prompts as PromptRecord[]).map((p) => ({ style: p.style, temperature: p.temperature }));
  protected readonly topP = (prompts.prompts as PromptRecord[])[0].topP;
  protected readonly temperature = signal(0.6);
  protected readonly useTopP = signal(true);
  protected readonly sampled = signal<string | null>(null);
  protected readonly rows = computed(() => {
    const probs = softmax(LOGITS.map((l) => l[1]), this.temperature());
    const keep = this.useTopP() ? nucleus(probs, this.topP) : probs.map(() => true);
    const kept = probs.reduce((a, p, i) => a + (keep[i] ? p : 0), 0);
    return LOGITS.map(([word], i) => ({ word, p: keep[i] ? probs[i] / kept : 0, kept: keep[i] }));
  });
  protected readonly fmt = fmt;

  protected sample(): void {
    let r = Math.random();
    for (const w of this.rows()) {
      r -= w.p;
      if (r <= 0) return this.sampled.set(w.word);
    }
    this.sampled.set(this.rows()[0].word);
  }
}

export const LAB: Lab = { visual: LlmVisual, experiment: LlmExperiment };
