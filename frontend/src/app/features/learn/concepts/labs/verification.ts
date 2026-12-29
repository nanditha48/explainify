import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/verification.json';
import { LabHead, RecordedMetaData, fmt, stepper } from '../lab-kit';
import { passage } from './retrieval-data';
import type { Lab } from '.';

export interface ClaimRecord { text: string; verdict: string; fabricated: string[]; entailment: number | null; contradiction: number | null }
export interface CaseRecord { id: string; question: string; answer: string; sources: string[]; status: string; claims: ClaimRecord[] }
export const VERIFY = data as unknown as { meta: RecordedMetaData; thresholds: { entailment: number; contradiction: number }; cases: CaseRecord[] };

/**
 * The verifier's decision rules (backend/app/services/answering/verifier.py, AnswerVerifier.verify,
 * _score and _status) applied to recorded scores: a fabricated number or code → unsupported;
 * else entailment ≥ threshold → supported; else contradiction ≥ threshold → contradicted; else unsupported.
 */
export function verdictOf(c: ClaimRecord, entail: number, contra: number): string {
  if (c.fabricated.length || c.entailment === null || c.contradiction === null) return 'unsupported';
  if (c.entailment >= entail) return 'supported';
  if (c.contradiction >= contra) return 'contradicted';
  return 'unsupported';
}

export function statusOf(verdicts: string[]): string {
  if (!verdicts.length) return 'unsupported';
  const bad = verdicts.filter((v) => v === 'unsupported' || v === 'contradicted');
  if (!bad.length) return 'supported';
  if (verdicts.some((v) => v === 'supported')) return 'partial';
  return bad.includes('contradicted') ? 'contradicted' : 'unsupported';
}

const tone = (v: string) => (v === 'supported' ? 'good' : v === 'partial' ? 'warn' : 'bad');

@Component({
  selector: 'app-verify-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Checking an answer, claim by claim" kind="recorded" detail="real verifier on a hand-written answer" [meta]="meta" />
      <div class="stage">
        <p class="note">Answer to “{{ c.question }}”</p>
        <p class="say">{{ c.answer }}</p>
      </div>
      <ol class="rows" aria-label="Claims">
        @for (cl of c.claims; track $index; let i = $index) {
          <li class="row" [class.good]="play.step() > i && cl.verdict === 'supported'" [class.bad]="play.step() > i && cl.verdict !== 'supported'" [class.hot]="play.step() === i">
            <span class="rank">{{ i + 1 }}</span>
            <span class="txt">{{ cl.text }}
              @if (play.step() > i) {
                <br /><span class="note">
                  @if (cl.fabricated.length) { “{{ cl.fabricated.join(', ') }}” isn’t in the source, so it’s caught before any model runs. }
                  @else { the source supports it with {{ fmt(cl.entailment, 3) }} (needs {{ t.entailment }}). }
                </span>
              }
            </span>
            @if (play.step() > i) { <span class="pill" [class]="'pill ' + tone(cl.verdict)">{{ cl.verdict }}</span> }
          </li>
        }
      </ol>
      <p class="say" aria-live="polite">
        @if (play.step() >= c.claims.length) { Result: <span [class]="'pill ' + tone(c.status)">{{ c.status }}</span>: one claim holds, one was invented. }
      </p>
      <div class="play"><button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button></div>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class VerifyVisual {
  protected readonly meta = VERIFY.meta;
  protected readonly t = VERIFY.thresholds;
  protected readonly c = VERIFY.cases.find((x) => x.id === 'invented-code')!;
  protected readonly play = stepper(() => this.c.claims.length + 1, 1800);
  protected readonly fmt = fmt;
  protected readonly tone = tone;
}

@Component({
  selector: 'app-verify-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Six answers, one strict checker" kind="recorded" detail="real NLI scores on hand-written answers" [meta]="meta" />
      <div class="chips" role="group" aria-label="Answer">
        @for (x of cases; track x.id) {
          <button type="button" class="chip" [attr.aria-pressed]="x.id === id()" (click)="id.set(x.id)">{{ x.id }}</button>
        }
      </div>
      <div class="grid2">
        <div class="stage">
          <p class="note">Source passage</p>
          @for (s of c().sources; track s) { <p class="say">{{ text(s) }}</p> }
        </div>
        <div class="stage">
          <p class="note">Answer to “{{ c().question }}”</p>
          <p class="say">{{ c().answer }}</p>
        </div>
      </div>
      <div class="controls">
        <label>Entailment needed {{ entail().toFixed(2) }}
          <input type="range" min="0.5" max="0.99" step="0.01" [value]="entail()" (input)="entail.set(+$any($event.target).value)" aria-label="Entailment threshold" />
        </label>
        <button type="button" class="chip" (click)="entail.set(t.entailment)">Explainify’s threshold ({{ t.entailment }})</button>
      </div>
      <ul class="rows" aria-live="polite" aria-label="Claims">
        @for (cl of c().claims; track $index) {
          @let v = verdict(cl);
          <li class="row" [class.good]="v === 'supported'" [class.bad]="v !== 'supported'">
            <span class="txt">{{ cl.text }}
              <br />
              @if (cl.fabricated.length) {
                <span class="note">Exact check: “{{ cl.fabricated.join(', ') }}” is not in the source.</span>
              } @else {
                <span class="meter" [attr.aria-label]="'entailment ' + fmt(cl.entailment, 3)">
                  <span class="bar"><i [style.width.%]="(cl.entailment ?? 0) * 100"></i></span>
                  <span class="mark" [style.left.%]="entail() * 100"></span>
                </span>
                <span class="num">entails {{ fmt(cl.entailment, 3) }} · contradicts {{ fmt(cl.contradiction, 3) }}</span>
              }
            </span>
            <span [class]="'pill ' + tone(v)">{{ v }}</span>
          </li>
        }
      </ul>
      <p>Answer status: <span [class]="'pill ' + tone(status())">{{ status() }}</span>
        @if (entail() !== t.entailment) { <span class="pill warn">what-if: Explainify uses {{ t.entailment }}</span> }
      </p>
      <p class="note">
        Moving the slider re-applies the verifier’s own rules to the recorded scores. Try “false-alarm”: a true answer
        scored {{ fmt(falseAlarm, 3) }}, just under {{ t.entailment }}. Explainify keeps the strict threshold anyway:
        flagging a true sentence is a smaller harm than passing an invented one.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .meter { position: relative; display: block; margin: 6px 0 2px; }
    .meter .bar { display: block; }
    .mark { position: absolute; top: -3px; width: 2px; height: 14px; background: var(--ink); }
  `,
})
export class VerifyExperiment {
  protected readonly meta = VERIFY.meta;
  protected readonly t = VERIFY.thresholds;
  protected readonly cases = VERIFY.cases;
  protected readonly fmt = fmt;
  protected readonly tone = tone;
  protected readonly falseAlarm = VERIFY.cases.find((x) => x.id === 'false-alarm')?.claims[0].entailment ?? null;
  protected readonly id = signal('supported');
  protected readonly entail = signal(VERIFY.thresholds.entailment);
  protected readonly c = computed(() => VERIFY.cases.find((x) => x.id === this.id())!);
  protected readonly status = computed(() => statusOf(this.c().claims.map((cl) => this.verdict(cl))));
  protected verdict(cl: ClaimRecord): string {
    return verdictOf(cl, this.entail(), this.t.contradiction);
  }
  protected text(id: string): string {
    return passage(id).text;
  }
}

export const LAB: Lab = { visual: VerifyVisual, experiment: VerifyExperiment };
