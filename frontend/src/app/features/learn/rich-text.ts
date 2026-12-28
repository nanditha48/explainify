import { Component, input } from '@angular/core';
import { Block, Part } from './catalogue.model';

/** Inline text parts: plain, `code` and **bold**. Rendered as text nodes only, never as HTML. */
@Component({
  selector: 'app-parts',
  template: `@for (p of parts(); track $index) {@switch (p[0]) {@case ('c') {<code>{{ p[1] }}</code>}@case ('b') {<strong>{{ p[1] }}</strong>}@default {<ng-container>{{ p[1] }}</ng-container>}}}`,
  styles: `
    :host { display: contents; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92em; padding: 0 3px; border-radius: 4px; background: var(--surface-muted); overflow-wrap: anywhere; }
  `,
})
export class Parts {
  readonly parts = input.required<Part[]>();
}

/** Paragraphs and bullet lists compiled from the learning manifests. */
@Component({
  selector: 'app-rich-text',
  imports: [Parts],
  template: `
    @for (b of blocks(); track $index) {
      @if (b.type === 'p') {
        <p><app-parts [parts]="b.parts" /></p>
      } @else {
        <ul>
          @for (item of b.items; track $index) {
            <li><app-parts [parts]="item" /></li>
          }
        </ul>
      }
    }
  `,
  styles: `
    :host { display: block; }
    p { margin: 0 0 var(--space-3); max-width: 68ch; }
    ul { margin: 0 0 var(--space-3); padding-left: 1.2em; max-width: 68ch; }
    li + li { margin-top: 4px; }
    p:last-child, ul:last-child { margin-bottom: 0; }
  `,
})
export class RichText {
  readonly blocks = input.required<Block[]>();
}
