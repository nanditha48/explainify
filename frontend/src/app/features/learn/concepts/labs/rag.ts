import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/rag.json';
import { LabHead, RecordedMetaData, stepper } from '../lab-kit';
import { passage } from './retrieval-data';
import type { Lab } from '.';

interface Claim { text: string; verdict: string }
interface Attempt { answer: string; citedSources: number[]; supported: boolean; rejectedBefore: string[]; generationSeconds: number; verification: string | null; claims: Claim[] }
interface Run { question: string; passages: string[]; attempts: Attempt[] }
const RAG = data as unknown as { meta: RecordedMetaData; promptVersion: string; maxAttempts: number; runs: Run[] };

const STAGES = [
  { icon: '❓', name: 'Question', say: 'You ask about your document.' },
  { icon: '🔎', name: 'Find passages', say: 'Keyword and meaning search, fused and reranked, pick the best few passages.' },
  { icon: '🧾', name: 'Build the prompt', say: 'The passages go in, numbered [1], [2]…, with the rule: answer only from these, and cite them.' },
  { icon: '🧠', name: 'Write a draft', say: 'llama3.1 writes an answer with citations, or says the document doesn’t say.' },
  { icon: '✅', name: 'Check each claim', say: 'Every sentence is checked against the passages it cites.' },
  { icon: '💬', name: 'Answer', say: 'Supported: you get it with its sources. If not, one more try with the problems pointed out; then an honest “not enough information”.' },
];

@Component({
  selector: 'app-rag-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="From question to grounded answer" kind="illustration" detail="the steps Explainify runs" />
      <ol class="track" aria-label="Steps">
        @for (s of stages; track s.name; let i = $index) {
          <li [class.done]="i < play.step()" [class.now]="i === play.step()">
            <button type="button" (click)="play.go(i)" [attr.aria-current]="i === play.step() ? 'step' : null">
              <span class="ic" aria-hidden="true">{{ s.icon }}</span><span>{{ s.name }}</span>
            </button>
          </li>
        }
      </ol>
      <p class="say stage" aria-live="polite"><strong>{{ stages[play.step()].name }}.</strong> {{ stages[play.step()].say }}</p>
      <div class="play">
        <button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button>
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .track { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 6px; margin: 0; padding: 0; list-style: none; position: relative; }
    .track li button { display: grid; justify-items: center; gap: 4px; width: 100%; min-height: 72px; padding: 6px 2px; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--surface); color: inherit; font: inherit; font-size: 12px; font-weight: 600; cursor: pointer; transition: background 0.3s, transform 0.3s; }
    .ic { font-size: 22px; }
    .track li.done button { background: hsl(var(--hue) 70% 55% / 0.1); }
    .track li.now button { border-color: hsl(var(--hue) 60% 50%); background: hsl(var(--hue) 70% 55% / 0.22); transform: translateY(-3px); }
    @media (max-width: 640px) { .track { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    @media (prefers-reduced-motion: reduce) { .track li button { transition: none; } .track li.now button { transform: none; } }
  `,
})
export class RagVisual {
  protected readonly stages = STAGES;
  protected readonly play = stepper(() => STAGES.length, 1800);
}

@Component({
  selector: 'app-rag-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Three real answers" kind="recorded" detail="llama3.1 through Explainify’s generate and verify steps" [meta]="meta" />
      <div class="chips" role="group" aria-label="Question">
        @for (r of runs; track r.question; let i = $index) {
          <button type="button" class="chip" [attr.aria-pressed]="i === pick()" (click)="pick.set(i)">{{ r.question }}</button>
        }
      </div>
      <div class="grid2">
        <div class="stage">
          <h4>Passages given to the model</h4>
          <ol class="rows">
            @for (p of run().passages; track p; let i = $index) {
              <li class="row" [class.hot]="cited().includes(p)"><span class="rank">[{{ i + 1 }}]</span><span class="txt">{{ text(p) }}</span></li>
            }
          </ol>
        </div>
        <div class="stage" aria-live="polite">
          @for (a of run().attempts; track $index; let n = $index) {
            <h4>Attempt {{ n + 1 }} of at most {{ maxAttempts }} · {{ a.generationSeconds }} s</h4>
            <p class="say">{{ a.answer }}</p>
            @if (a.claims.length) {
              <ul class="rows">
                @for (c of a.claims; track $index) {
                  <li class="row" [class.good]="c.verdict === 'supported'" [class.bad]="c.verdict !== 'supported'">
                    <span class="txt">{{ c.text }}</span><span class="pill" [class.good]="c.verdict === 'supported'" [class.bad]="c.verdict !== 'supported'">{{ c.verdict }}</span>
                  </li>
                }
              </ul>
              <p class="note">Overall: <strong>{{ a.verification }}</strong>@if (a.citedSources.length) { · cites @for (n of a.citedSources; track n) {[{{ n }}]}}</p>
            } @else {
              <p><span class="pill warn">Abstained</span></p>
              <p class="note">No passage answers this, so the model said so instead of guessing. Nothing to verify.</p>
            }
          }
        </div>
      </div>
      <p class="note">Recorded answers vary from run to run (the model samples); these are real ones, not edited.</p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `h4 { margin: 0 0 var(--space-2); }`,
})
export class RagExperiment {
  protected readonly meta = RAG.meta;
  protected readonly runs = RAG.runs;
  protected readonly maxAttempts = RAG.maxAttempts;
  protected readonly pick = signal(0);
  protected readonly run = computed(() => RAG.runs[this.pick()]);
  /** The passages the answers cite (citations are 1-based numbers into the passages given). */
  protected readonly cited = computed(() => this.run().attempts.flatMap((a) => a.citedSources.map((n) => this.run().passages[n - 1])));
  protected text(id: string): string {
    return passage(id).text;
  }
}

export const LAB: Lab = { visual: RagVisual, experiment: RagExperiment };
