import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/lora.json';
import { LabHead, stepper } from '../lab-kit';
import type { Lab } from '.';

interface Module { key: string; in: number; out: number }
export const LORA = data as unknown as {
  source: string; modules: Module[]; rank: number; scale: number; layers: number; iters: number; wallHours: number; peakMemoryGb: number;
  parameters: { total_after_lora: number; trainable: number; trainable_percent: number };
  valLossByTask: { before: Record<string, number>; selected: Record<string, number> };
  valCurve: { iteration: number; loss: number }[]; selected: { iteration: number; loss: number };
  examples: { train_unique: number };
};

/** LoRA's trainable parameters: for every layer and adapted matrix, r × (in + out). */
export function loraParams(rank: number, modules: Module[], layers: number): number {
  return layers * modules.reduce((sum, m) => sum + rank * (m.in + m.out), 0);
}
/** The base model's own parameter count (the committed run's total minus its adapters). */
export const BASE = LORA.parameters.total_after_lora - LORA.parameters.trainable;
const n = (x: number) => x.toLocaleString('en-GB');

@Component({
  selector: 'app-lora-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="A frozen matrix and a small correction" kind="illustration" detail="shapes from the committed run" />
      <div class="mx" aria-hidden="true">
        <div class="col">
          <div class="w" [class.flow]="play.step() >= 1"><span>🔒 W</span><small>{{ d }} × {{ d }}</small></div>
          <p class="note">frozen: {{ n(d * d) }} numbers</p>
        </div>
        <div class="plus">+</div>
        <div class="col">
          <div class="ab" [class.flow]="play.step() >= 2">
            <div class="a"><span>A</span><small>{{ r }} × {{ d }}</small></div>
            <div class="b"><span>B</span><small>{{ d }} × {{ r }}</small></div>
          </div>
          <p class="note">trained: {{ n(r * 2 * d) }} numbers</p>
        </div>
      </div>
      <p class="say stage" aria-live="polite">{{ says[play.step()] }}</p>
      <div class="play"><button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button></div>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .mx { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: var(--space-4); }
    .col { display: grid; justify-items: center; gap: 4px; }
    .w { display: grid; place-items: center; width: 150px; height: 150px; border-radius: 10px; background: repeating-linear-gradient(0deg, var(--surface-muted) 0 9px, var(--border) 9px 10px), repeating-linear-gradient(90deg, transparent 0 9px, var(--border) 9px 10px); font-weight: 700; }
    .ab { display: flex; gap: 8px; align-items: center; }
    .a { display: grid; place-items: center; width: 150px; height: 22px; border-radius: 6px; background: hsl(var(--hue) 70% 55% / 0.35); font-size: 11px; font-weight: 700; }
    .b { display: grid; place-items: center; width: 22px; height: 150px; border-radius: 6px; background: hsl(var(--hue) 70% 55% / 0.35); font-size: 11px; font-weight: 700; writing-mode: vertical-rl; }
    small { font-size: 10px; font-weight: 400; }
    .plus { font-size: 28px; font-weight: 700; }
    .flow { box-shadow: 0 0 0 3px hsl(var(--hue) 70% 55% / 0.45); transition: box-shadow 0.4s; }
    @media (prefers-reduced-motion: reduce) { .flow { transition: none; } }
  `,
})
export class LoraVisual {
  protected readonly n = n;
  protected readonly d = LORA.modules[0].in;
  protected readonly r = LORA.rank;
  protected readonly says = [
    `One attention matrix of the model (q_proj): ${n(this.d * this.d)} numbers. LoRA never changes them.`,
    'The input goes through the frozen matrix as before…',
    `…and also through two thin matrices, A then B, scaled by α / r = ${LORA.scale}. Only A and B learn. B starts at zero, so training starts from the original model.`,
    `The two results are added. Across all 7 kinds of matrix in all ${LORA.layers} layers, that’s ${n(LORA.parameters.trainable)} trained numbers.`,
  ];
  protected readonly play = stepper(() => this.says.length, 2200);
}

@Component({
  selector: 'app-lora-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <div class="stage">
        <app-lab-head title="How big is the adapter?" kind="copy" detail="r × (in + out) per matrix, real model shapes" />
        <div class="controls">
          <label>Rank r = {{ rank() }} <input type="range" min="1" max="64" [value]="rank()" (input)="rank.set(+$any($event.target).value)" aria-label="LoRA rank" /></label>
          <button type="button" class="chip" (click)="reset()">The committed run (r {{ real }}, all 7)</button>
        </div>
        <div class="chips" role="group" aria-label="Matrices to adapt">
          @for (m of modules; track m.key) {
            <label class="chip"><input type="checkbox" [checked]="on().has(m.key)" (change)="toggle(m.key)" /> {{ m.key.split('.')[1] }} <span class="num">{{ m.in }}×{{ m.out }}</span></label>
          }
        </div>
        <p aria-live="polite"><span class="big">{{ n(count()) }}</span> trainable numbers · {{ pct() }}% of the model
          @if (isReal()) { <span class="pill good">= the committed run ({{ n(trainable) }})</span> }
        </p>
        <p class="note">Doubling the rank doubles the adapter. More rank means more room to change the model, more memory and slower training.</p>
      </div>
      <div class="stage">
        <app-lab-head title="What the run measured" kind="recorded" [detail]="'committed Stage 6 run, ' + hours + ' h, ' + examples + ' examples'" />
        <p class="note">Validation loss by task, before training and at the selected checkpoint (iteration {{ selected }} of {{ iters }}):</p>
        <ul class="rows">
          @for (t of tasks; track t.task) {
            <li class="row">
              <span class="txt"><strong>{{ t.task }}</strong></span>
              <span class="pair"><span class="bar"><i [style.width.%]="(t.before / maxLoss) * 100" style="opacity: 0.45"></i></span><span class="bar"><i [style.width.%]="(t.after / maxLoss) * 100"></i></span></span>
              <span class="num">{{ t.before }} → {{ t.after }}</span>
            </li>
          }
        </ul>
        <svg viewBox="0 0 300 80" role="img" [attr.aria-label]="'Validation loss over training, selected at iteration ' + selected">
          <polyline [attr.points]="curve()" class="line" />
          <line [attr.x1]="x(selected)" [attr.x2]="x(selected)" y1="0" y2="80" class="sel" />
        </svg>
        <p class="note">
          Lower loss means the model imitates the training answers more closely, not that its answers got more
          correct. The separate evaluation found better format, but not better correctness, so llama3.1 stays the default.
        </p>
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .pair { display: grid; gap: 3px; flex: 2; }
    .line { fill: none; stroke: hsl(var(--hue) 65% 50%); stroke-width: 2; }
    .sel { stroke: var(--ink-muted); stroke-dasharray: 3 3; }
    label.chip { display: inline-flex; align-items: center; gap: 6px; }
  `,
})
export class LoraExperiment {
  protected readonly n = n;
  protected readonly modules = LORA.modules;
  protected readonly real = LORA.rank;
  protected readonly trainable = LORA.parameters.trainable;
  protected readonly hours = LORA.wallHours;
  protected readonly examples = LORA.examples.train_unique;
  protected readonly selected = LORA.selected.iteration;
  protected readonly iters = LORA.iters;
  protected readonly rank = signal(LORA.rank);
  protected readonly on = signal(new Set(LORA.modules.map((m) => m.key)));
  protected readonly count = computed(() => loraParams(this.rank(), LORA.modules.filter((m) => this.on().has(m.key)), LORA.layers));
  protected readonly pct = computed(() => ((this.count() / (BASE + this.count())) * 100).toFixed(3));
  protected readonly isReal = computed(() => this.count() === LORA.parameters.trainable && this.rank() === LORA.rank);
  protected readonly tasks = Object.keys(LORA.valLossByTask.before).map((task) => ({ task, before: LORA.valLossByTask.before[task], after: LORA.valLossByTask.selected[task] }));
  protected readonly maxLoss = Math.max(...this.tasks.map((t) => t.before));
  private readonly lossMax = Math.max(...LORA.valCurve.map((p) => p.loss));
  private readonly lossMin = Math.min(...LORA.valCurve.map((p) => p.loss));
  protected x(it: number): number {
    return 4 + (it / LORA.valCurve[LORA.valCurve.length - 1].iteration) * 292;
  }
  protected readonly curve = computed(() =>
    LORA.valCurve.map((p) => `${this.x(p.iteration)},${6 + ((this.lossMax - p.loss) / (this.lossMax - this.lossMin || 1)) * 68}`).join(' '),
  );
  protected toggle(k: string): void {
    const s = new Set(this.on());
    if (s.has(k)) s.delete(k);
    else s.add(k);
    this.on.set(s);
  }
  protected reset(): void {
    this.rank.set(LORA.rank);
    this.on.set(new Set(LORA.modules.map((m) => m.key)));
  }
}

export const LAB: Lab = { visual: LoraVisual, experiment: LoraExperiment };
