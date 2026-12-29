import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/prompts.json';
import { LabHead } from '../lab-kit';
import type { Lab } from '.';

interface PromptRecord { style: string; system: string; user: string; temperature: number; topP: number }
interface Reply { id: string; what: string; raw: string; ok: boolean; errors: { field: string; type: string; message: string }[] }
type Field = { type: string; description: string };

const PROMPTS = data.prompts as PromptRecord[];
const FIELDS = Object.entries(data.schema.fields as Record<string, Field>);

@Component({
  selector: 'app-prompts-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="What Explainify actually sends the model" kind="code" detail="build_explanation_prompt() output" />
      <div class="chips" role="group" aria-label="Explanation style">
        @for (p of prompts; track p.style) {
          <button type="button" class="chip" [attr.aria-pressed]="p.style === style()" (click)="style.set(p.style)">{{ p.style }}</button>
        }
      </div>
      <ol class="layers" aria-label="The parts of one request">
        @for (l of layers(); track l.id) {
          <li class="layer" [class.open]="open() === l.id" [style.--d]="$index">
            <button type="button" class="layer-head" [attr.aria-expanded]="open() === l.id" (click)="open.set(open() === l.id ? null : l.id)">
              <span class="badge">{{ l.badge }}</span>
              <span class="txt"><strong>{{ l.title }}</strong><br /><span class="note">{{ l.say }}</span></span>
              <span aria-hidden="true">{{ open() === l.id ? '−' : '+' }}</span>
            </button>
            @if (open() === l.id) {
              @if (l.id === 'schema') {
                <ul class="rows">
                  @for (f of fields; track f[0]) {
                    <li class="row"><code>{{ f[0] }}</code><span class="txt note">{{ f[1].type }} · {{ f[1].description }}</span></li>
                  }
                </ul>
              } @else {
                <pre class="wrap">{{ l.body }}</pre>
              }
            }
          </li>
        }
      </ol>
      <p class="note">
        Switch the style and open “The request”: only the style instructions and the temperature change. The rules and
        the JSON shape stay the same, so every style is parsed and checked the same way.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .layers { display: grid; gap: 8px; margin: 0; padding: 0; list-style: none; }
    .layer { border: 1px solid var(--border); border-left: 4px solid hsl(calc(var(--hue) + var(--d) * 28) 60% 55%); border-radius: var(--radius-sm); background: var(--surface); }
    .layer-head { display: flex; width: 100%; align-items: center; gap: var(--space-3); padding: var(--space-2) var(--space-3); border: 0; background: none; color: inherit; font: inherit; text-align: left; cursor: pointer; min-height: 48px; }
    .layer pre { margin: 0 var(--space-3) var(--space-3); max-height: 320px; overflow: auto; }
    .layer .rows { margin: 0 var(--space-3) var(--space-3); }
    .badge { font-size: 22px; }
  `,
})
export class PromptsVisual {
  protected readonly prompts = PROMPTS;
  protected readonly fields = FIELDS;
  protected readonly style = signal('eli5');
  protected readonly open = signal<string | null>('system');
  protected readonly layers = computed(() => {
    const p = PROMPTS.find((x) => x.style === this.style())!;
    return [
      { id: 'system', badge: '📋', title: 'The rules (system prompt)', say: 'Who the model is and the rules it must follow.', body: p.system },
      { id: 'user', badge: '✉️', title: 'The request (user message)', say: 'The topic, safely fenced in tags, the style, and the fields to write.', body: p.user },
      { id: 'schema', badge: '🧱', title: 'The shape of the reply (JSON schema)', say: 'Sent as Ollama’s format, so the reply is JSON with these fields.', body: '' },
      { id: 'options', badge: '🎛️', title: 'The dials (generation options)', say: `temperature ${p.temperature}, top_p ${p.topP}`, body: `temperature: ${p.temperature}\ntop_p: ${p.topP}` },
    ];
  });
}

@Component({
  selector: 'app-prompts-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Feed replies to Explainify’s parser" kind="simulated" detail="real OllamaClient._parse() on hand-written replies" />
      <p class="say">Models don’t always follow instructions. Pick a reply and see what the real parser and validator say about it.</p>
      <div class="chips" role="group" aria-label="Scripted reply">
        @for (r of replies; track r.id) {
          <button type="button" class="chip" [attr.aria-pressed]="r.id === pick().id" (click)="pickId.set(r.id)">{{ r.ok ? '✓' : '✗' }} {{ r.id }}</button>
        }
      </div>
      <div class="grid2">
        <div class="stage">
          <p class="note">{{ pick().what }}</p>
          <pre class="wrap" aria-label="The reply">{{ pick().raw || '(empty)' }}</pre>
        </div>
        <div class="stage" aria-live="polite">
          @if (pick().ok) {
            <p><span class="pill good">Accepted</span></p>
            <p class="say">It’s valid JSON with every field the right type and size, so it becomes an <code>ExplanationDraft</code>.</p>
          } @else {
            <p><span class="pill bad">Rejected</span></p>
            <ul class="rows">
              @for (e of pick().errors; track $index) {
                <li class="row bad"><span class="txt"><code>{{ e.field }}</code> · {{ e.message }}</span><span class="num">{{ e.type }}</span></li>
              }
            </ul>
            <p class="note">A rejected reply is never shown. Explainify asks the model again (one retry by default), then reports an error.</p>
          }
        </div>
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class PromptsExperiment {
  protected readonly replies = data.replies as Reply[];
  protected readonly pickId = signal('valid');
  protected readonly pick = computed(() => this.replies.find((r) => r.id === this.pickId())!);
}

export const LAB: Lab = { visual: PromptsVisual, experiment: PromptsExperiment };
