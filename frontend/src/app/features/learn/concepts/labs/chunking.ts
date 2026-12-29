import { Component, computed, input, signal } from '@angular/core';
import data from '../../recorded/chunking.json';
import { LabHead, stepper } from '../lab-kit';
import { splitWithPositions } from '../ports/split-text';
import type { Lab } from '.';

/** chunk_pages() drops pieces shorter than this (backend/app/services/chunking.py MIN_CHUNK_CHARS). */
export const MIN_CHUNK_CHARS = 20;
/** Explainify's defaults: Settings.chunk_size and Settings.chunk_overlap (backend/app/core/config.py). */
export const REAL_SIZE = 800;
export const REAL_OVERLAP = 120;

export interface Span { from: number; to: number; text: string }
export interface Segment { text: string; chunks: number[] }

/** Where each piece sits in the text, and the text cut into runs covered by the same pieces. */
export function layout(text: string, size: number, overlap: number): { text: string; spans: Span[]; segments: Segment[] } {
  const r = splitWithPositions(text, size, overlap);
  const spans = r.pieces.map((p) => {
    const from = r.text.indexOf(p.text, p.start);
    return { from, to: from + p.text.length, text: p.text };
  });
  const cuts = [...new Set([0, r.text.length, ...spans.flatMap((s) => [s.from, s.to])])].sort((a, b) => a - b);
  const segments: Segment[] = [];
  for (let i = 0; i < cuts.length - 1; i++) {
    const [a, b] = [cuts[i], cuts[i + 1]];
    segments.push({ text: r.text.slice(a, b), chunks: spans.flatMap((s, k) => (s.from <= a && s.to >= b ? [k] : [])) });
  }
  return { text: r.text, spans, segments };
}

const HUES = [205, 152, 28, 330, 262, 95, 0, 180];

@Component({
  selector: 'app-chunk-text',
  template: `
    <p class="page" aria-hidden="true">
      @for (s of segments(); track $index) {
        <span
          [class.overlap]="s.chunks.length > 1"
          [class.focus]="focus() !== null && s.chunks.includes(focus()!)"
          [class.none]="!s.chunks.length"
          [style.--h1]="hue(s.chunks[0])"
          [style.--h2]="hue(s.chunks.length > 1 ? s.chunks[1] : s.chunks[0])"
          >{{ s.text }}</span>
      }
    </p>
  `,
  styles: `
    .page { margin: 0; padding: var(--space-3); border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--surface); font-size: 13px; line-height: 1.9; white-space: pre-wrap; overflow-wrap: anywhere; }
    span { background: hsl(var(--h1) 70% 55% / 0.16); border-radius: 3px; transition: background 0.3s, box-shadow 0.3s; }
    span.overlap { background: repeating-linear-gradient(135deg, hsl(var(--h1) 70% 55% / 0.3) 0 6px, hsl(var(--h2) 70% 55% / 0.3) 6px 12px); }
    span.focus { box-shadow: 0 2px 0 hsl(var(--h1) 70% 45%); background-color: hsl(var(--h1) 70% 55% / 0.32); }
    span.none { background: none; }
    @media (prefers-reduced-motion: reduce) { span { transition: none; } }
  `,
})
export class ChunkText {
  readonly segments = input.required<Segment[]>();
  readonly focus = input<number | null>(null);
  protected hue(i: number | undefined): number {
    return HUES[(i ?? 0) % HUES.length];
  }
}

@Component({
  selector: 'app-chunking-visual',
  imports: [LabHead, ChunkText],
  template: `
    <div class="lab">
      <app-lab-head title="A window sliding along the page" kind="copy" detail="split_text(), 240 characters, 60 overlap" />
      <app-chunk-text [segments]="view.segments" [focus]="play.step()" />
      <div class="play">
        <button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button>
        <span class="dots">
          @for (s of view.spans; track $index; let i = $index) {
            <button type="button" [class.on]="i === play.step()" (click)="play.go(i)" [attr.aria-label]="'Chunk ' + (i + 1)">{{ i + 1 }}</button>
          }
        </span>
      </div>
      <p class="say" aria-live="polite">
        <strong>Chunk {{ play.step() + 1 }}</strong> ({{ view.spans[play.step()].text.length }} characters):
        it ends at a sentence end where it can, and the striped parts are repeated in the next chunk, so no sentence
        is only ever seen cut in half.
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class ChunkingVisual {
  protected readonly view = layout(data.text, 240, 60);
  protected readonly play = stepper(() => this.view.spans.length, 1800);
}

@Component({
  selector: 'app-chunking-experiment',
  imports: [LabHead, ChunkText],
  template: `
    <div class="lab">
      <app-lab-head title="Cut it yourself" kind="copy" detail="split_text() + the 20-character filter" />
      <div class="controls">
        <label>Size {{ size() }}
          <input type="range" min="60" max="900" step="10" [value]="size()" (input)="setSize(+$any($event.target).value)" aria-label="Chunk size in characters" />
        </label>
        <label>Overlap {{ overlap() }}
          <input type="range" min="0" [max]="size() - 10" step="10" [value]="overlap()" (input)="overlap.set(+$any($event.target).value)" aria-label="Overlap in characters" />
        </label>
        <button type="button" class="chip" (click)="useReal()">Explainify’s setting ({{ realSize }} / {{ realOverlap }})</button>
      </div>
      <details>
        <summary>Edit the text</summary>
        <textarea aria-label="Text to cut into chunks" maxlength="4000" [value]="text()" (input)="text.set($any($event.target).value)"></textarea>
      </details>
      <app-chunk-text [segments]="view().segments" />
      <p class="big" aria-live="polite">{{ kept().length }} chunk{{ kept().length === 1 ? '' : 's' }}</p>
      <ol class="rows" aria-label="Chunks">
        @for (s of view().spans; track $index) {
          <li class="row" [class.bad]="s.text.length < min">
            <span class="rank">{{ $index + 1 }}</span>
            <span class="txt">{{ s.text.length > 90 ? s.text.slice(0, 90) + '…' : s.text }}</span>
            <span class="num">{{ s.text.length }} ch{{ s.text.length < min ? ' · dropped' : '' }}</span>
          </li>
        }
      </ol>
      <p class="note">
        Smaller chunks match a question more precisely but carry less context; bigger ones the reverse. Explainify
        uses {{ realSize }} characters with {{ realOverlap }} overlap, and drops pieces under {{ min }} characters
        (a stray page number, say).
      </p>
    </div>
  `,
  styleUrl: '../lab.scss',
})
export class ChunkingExperiment {
  protected readonly min = MIN_CHUNK_CHARS;
  protected readonly realSize = REAL_SIZE;
  protected readonly realOverlap = REAL_OVERLAP;
  protected readonly text = signal(data.text);
  protected readonly size = signal(200);
  protected readonly overlap = signal(40);
  protected readonly view = computed(() => layout(this.text(), this.size(), Math.min(this.overlap(), this.size() - 1)));
  protected readonly kept = computed(() => this.view().spans.filter((s) => s.text.length >= MIN_CHUNK_CHARS));

  protected setSize(n: number): void {
    this.size.set(n);
    if (this.overlap() >= n) this.overlap.set(n - 10);
  }

  protected useReal(): void {
    this.size.set(REAL_SIZE);
    this.overlap.set(REAL_OVERLAP);
  }
}

export const LAB: Lab = { visual: ChunkingVisual, experiment: ChunkingExperiment };
