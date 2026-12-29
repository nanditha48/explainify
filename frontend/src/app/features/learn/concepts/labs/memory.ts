import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/memory.json';
import { LabHead } from '../lab-kit';
import { INTENTS, MAX_INTENT_WORDS, detectIntent, wordCount } from '../ports/intents';
import type { Lab } from '.';

interface Turn { question: string; style: string; example: string }
interface FollowUp { text: string; intent: string; topic: string; style: string; instruction: string | null; basedOn: string[] }
interface ProfileLines { topic: string; lines: string[] }
const MEM = data as unknown as { turns: Turn[]; followUps: FollowUp[]; profile: Record<string, unknown>; profileLines: ProfileLines[] };

@Component({
  selector: 'app-memory-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="How a follow-up is understood" kind="simulated" detail="real resolve_follow_up() on a made-up conversation" />
      <ol class="turns" aria-label="The conversation so far">
        @for (t of turns; track t.question; let i = $index) {
          <li class="turn" [class.used]="f().basedOn.includes(t.question)">
            <span class="num">turn {{ i + 1 }}</span>
            <strong>{{ t.question }}</strong>
            <span class="pill">{{ t.style }}</span>
            <span class="note">example used: {{ t.example }}</span>
          </li>
        }
      </ol>
      <div class="chips" role="group" aria-label="Follow-up">
        @for (x of followUps; track x.text) {
          <button type="button" class="chip" [attr.aria-pressed]="x.text === f().text" (click)="pick.set(x.text)">“{{ x.text }}”</button>
        }
      </div>
      <div class="stage result" aria-live="polite">
        <p><span class="pill warn">{{ f().intent }}</span> → explain <strong>{{ f().topic }}</strong> in the <strong>{{ f().style }}</strong> style</p>
        @if (f().instruction; as ins) { <p class="note">Extra line for the prompt: “{{ ins }}”</p> }
      </div>
      <p class="note">
        Common phrasings like these are matched in code, instantly; only a vague reference (“why is it green?”) is
        sent to the model to rewrite, and that rewrite may only use words from the conversation.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .turns { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr)); gap: var(--space-2); margin: 0; padding: 0; list-style: none; }
    .turn { display: grid; gap: 4px; padding: var(--space-3); border: 1px solid var(--border); border-radius: var(--radius-md); background: var(--surface); transition: border-color 0.3s, box-shadow 0.3s, transform 0.3s; }
    .turn.used { border-color: hsl(var(--hue) 60% 50%); box-shadow: 0 0 0 3px hsl(var(--hue) 70% 55% / 0.2); transform: translateY(-2px); }
    @media (prefers-reduced-motion: reduce) { .turn { transition: none; } .turn.used { transform: none; } }
  `,
})
export class MemoryVisual {
  protected readonly turns = MEM.turns;
  protected readonly followUps = MEM.followUps;
  protected readonly pick = signal(MEM.followUps[0].text);
  protected readonly f = computed(() => MEM.followUps.find((x) => x.text === this.pick())!);
}

@Component({
  selector: 'app-memory-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <div class="stage">
        <app-lab-head title="Type a follow-up" kind="copy" detail="detect_intent(), checked against the Python" />
        <input type="text" aria-label="Follow-up message" maxlength="200" [value]="text()" (input)="text.set($any($event.target).value)" />
        <p aria-live="polite">
          @if (intent(); as i) {
            Recognised: <span class="pill good">{{ i }}</span>
            @if (recorded(); as r) {
              <br /><span class="note">After the conversation above, the real resolver turned the same intent (“{{ r.text }}”) into:
              explain <strong>{{ r.topic }}</strong>, style <strong>{{ r.style }}</strong>.</span>
            }
          } @else if (words() > max) {
            <span class="pill">new topic</span> <span class="note">More than {{ max }} words, so it’s never read as a fixed follow-up.</span>
          } @else {
            <span class="pill">no fixed phrasing</span>
            <span class="note">Explainify treats it as a new topic, unless it refers back with a word like “it” or “that”: then the guarded rewriter is asked (not run here).</span>
          }
        </p>
        <p class="chips">
          @for (n of names; track n) { <span class="tok" [style.opacity]="intent() === n ? 1 : 0.45">{{ n }}</span> }
        </p>
      </div>
      <div class="stage">
        <app-lab-head title="Saved preferences, added to the prompt" kind="simulated" detail="real profile_lines() on a made-up profile" />
        <select aria-label="Topic" (change)="topic.set(+$any($event.target).value)">
          @for (p of profiles; track p.topic) { <option [value]="$index">{{ p.topic }}</option> }
        </select>
        <pre class="wrap">{{ profiles[topic()].lines.join('\n') }}</pre>
        <p class="note">Only what’s relevant to the topic is included, fenced in tags, and labelled as not an instruction.</p>
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class MemoryExperiment {
  protected readonly max = MAX_INTENT_WORDS;
  protected readonly names = INTENTS.map((i) => i[0]);
  protected readonly profiles = MEM.profileLines;
  protected readonly topic = signal(0);
  protected readonly text = signal('can you make it simpler please');
  protected readonly intent = computed(() => detectIntent(this.text()));
  protected readonly words = computed(() => wordCount(this.text()));
  protected readonly recorded = computed(() => MEM.followUps.find((f) => f.intent === this.intent()) ?? null);
}

export const LAB: Lab = { visual: MemoryVisual, experiment: MemoryExperiment };
