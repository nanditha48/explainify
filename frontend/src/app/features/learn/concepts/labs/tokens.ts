import { Component, computed, signal } from '@angular/core';
import wordpiece from '../../recorded/wordpiece.json';
import { LabHead, RecordedMetaData, stepper } from '../lab-kit';
import { STOPWORDS, tokenSteps } from '../ports/tokenize';
import type { Lab } from '.';

const STAGES = ['The text', 'Lower-case', 'Split into words and numbers', 'Drop very common words', 'Stem each word'];
const SAMPLES = [
  'Error E-271: the DHCP leases were exhausted',
  'Why do vaccines work? Vaccination trains the immune system.',
  'Running runners ran; they run daily.',
];

@Component({
  selector: 'app-tokens-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="How keyword search reads a sentence" kind="copy" detail="tokenize()" />
      <div class="chips" role="group" aria-label="Sentence">
        @for (s of samples; track s) {
          <button type="button" class="chip" [class.on]="s === text()" (click)="text.set(s)">{{ s.split(' ').slice(0, 3).join(' ') }}…</button>
        }
      </div>
      <ol class="rows" aria-label="Steps">
        @for (name of stages; track name; let i = $index) {
          <li class="row" [class.hot]="i === play.step()" [style.opacity]="i <= play.step() ? 1 : 0.35">
            <span class="rank">{{ i + 1 }}</span>
            <span class="txt">
              <strong>{{ name }}</strong><br />
              @switch (i) {
                @case (0) { <code>{{ text() }}</code> }
                @case (1) { <code>{{ text().toLowerCase() }}</code> }
                @case (2) { @for (w of steps().words; track $index) { <span class="tok">{{ w }}</span> } }
                @case (3) { @for (w of steps().words; track $index) { <span class="tok" [class.gone]="stop.has(w)">{{ w }}</span> } }
                @case (4) { @for (k of steps().kept; track $index) { <span class="tok" [title]="k.word">{{ k.stem }}</span> } }
              }
            </span>
          </li>
        }
      </ol>
      <div class="play">
        <button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button>
        <span class="dots">
          @for (n of stages; track n; let i = $index) {
            <button type="button" [class.on]="i === play.step()" (click)="play.go(i)" [attr.aria-label]="'Step ' + (i + 1)">{{ i + 1 }}</button>
          }
        </span>
      </div>
      <p class="note">
        Stems aren’t real words (“exhausted” → “exhaust”, “vaccination” → “vaccin”); they only have to match other
        stems, so the question and the document are read the same way.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class TokensVisual {
  protected readonly stages = STAGES;
  protected readonly samples = SAMPLES;
  protected readonly stop = STOPWORDS;
  protected readonly text = signal(SAMPLES[0]);
  protected readonly steps = computed(() => tokenSteps(this.text()));
  protected readonly play = stepper(() => STAGES.length, 1600);
}

interface PieceCase { text: string; pieces: string[] }

@Component({
  selector: 'app-tokens-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <div class="stage">
        <app-lab-head title="Your text, as keyword search sees it" kind="copy" detail="tokenize(), checked against the Python" />
        <textarea aria-label="Text to tokenize" maxlength="400" [value]="text()" (input)="text.set($any($event.target).value)"></textarea>
        <p class="note">{{ steps().words.length }} words · {{ steps().dropped.length }} dropped as too common · {{ steps().kept.length }} search terms</p>
        <p class="chips" aria-label="Search terms">
          @for (k of steps().kept; track $index) {
            <span class="tok" [title]="k.word + ' → ' + k.stem">{{ k.stem }}@if (k.stem !== k.word) {<small> ← {{ k.word }}</small>}</span>
          } @empty { <span class="note">No search terms: every word was a common word.</span> }
        </p>
      </div>
      <div class="stage">
        <app-lab-head title="The same sentence, as the meaning model sees it" kind="recorded" detail="WordPiece tokenizer" [meta]="meta" />
        <select aria-label="Recorded sentence" (change)="pick.set(+$any($event.target).value)">
          @for (c of cases; track $index) { <option [value]="$index">{{ c.text }}</option> }
        </select>
        <p class="chips" aria-label="Pieces">
          @for (p of cases[pick()].pieces; track $index) {
            <span class="tok" [style.--h]="p.startsWith('##') ? 30 : 205">{{ p }}</span>
          }
        </p>
        <p class="note">
          {{ cases[pick()].pieces.length }} pieces. The embedding model uses its own vocabulary of word pieces: rare
          words are split, and “##” marks a piece that continues a word. It keeps every word, even “the”, because
          small words change meaning. (llama3.1 has a third, much larger tokenizer, not shown here.)
        </p>
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class TokensExperiment {
  protected readonly text = signal('My bike is stuck and won’t come out of the dock');
  protected readonly steps = computed(() => tokenSteps(this.text()));
  protected readonly cases = wordpiece.cases as PieceCase[];
  protected readonly meta = wordpiece.meta as unknown as RecordedMetaData;
  protected readonly pick = signal(0);
}

export const LAB: Lab = { visual: TokensVisual, experiment: TokensExperiment };
