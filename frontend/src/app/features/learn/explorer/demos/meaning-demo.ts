import { Component, computed, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

/** Hand-placed points: an illustration of "similar meaning sits nearby", not real embeddings. */
const POINTS = [
  { text: 'Antibiotics kill bacteria', x: 70, y: 60, topic: 'germs' },
  { text: 'Germs can resist medicine', x: 95, y: 82, topic: 'germs' },
  { text: 'Viruses are not bacteria', x: 120, y: 45, topic: 'germs' },
  { text: 'Interest grows over time', x: 250, y: 150, topic: 'money' },
  { text: 'Saving money adds up', x: 275, y: 125, topic: 'money' },
  { text: 'The sky looks blue', x: 230, y: 40, topic: 'sky' },
  { text: 'Sunlight scatters in air', x: 260, y: 62, topic: 'sky' },
];
const QUESTIONS = [
  { text: 'Why do drugs stop working on germs?', x: 92, y: 66 },
  { text: 'How does compound interest work?', x: 262, y: 140 },
  { text: 'Why is the sky blue?', x: 246, y: 50 },
];

@Component({
  selector: 'app-meaning-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Finding similar meaning</p><app-provenance kind="illustration" /></div>
      <select aria-label="A question" (change)="q.set(+$any($event.target).value)">
        @for (x of questions; track $index) {
          <option [value]="$index">{{ x.text }}</option>
        }
      </select>
      <svg viewBox="0 0 340 190" class="space" role="img" [attr.aria-label]="'The question lands closest to: ' + nearest().join(', ')">
        @for (p of nearestPoints(); track p.text) {
          <line [attr.x1]="question().x" [attr.y1]="question().y" [attr.x2]="p.x" [attr.y2]="p.y" class="link" />
        }
        @for (p of points; track p.text) {
          <circle [attr.cx]="p.x" [attr.cy]="p.y" r="5" [class.near]="nearest().includes(p.text)" />
          <text [attr.x]="p.x + 8" [attr.y]="p.y + 4" class="lbl">{{ p.text }}</text>
        }
        <circle [attr.cx]="question().x" [attr.cy]="question().y" r="7" class="q" />
      </svg>
      <p class="note">
        A small helper model turns every piece of text into a list of numbers (for Explainify, 384 numbers, from
        <code>all-MiniLM-L6-v2</code>). Texts that mean similar things get similar numbers, so they sit near each
        other, even with different words. This picture flattens that idea onto a page by hand; it is not real output.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class MeaningDemo {
  protected readonly points = POINTS;
  protected readonly questions = QUESTIONS;
  protected readonly q = signal(0);
  protected readonly question = computed(() => QUESTIONS[this.q()]);
  protected readonly nearestPoints = computed(() => {
    const q = this.question();
    return [...POINTS].sort((a, b) => Math.hypot(a.x - q.x, a.y - q.y) - Math.hypot(b.x - q.x, b.y - q.y)).slice(0, 2);
  });
  protected readonly nearest = computed(() => this.nearestPoints().map((p) => p.text));
}
