import { Component, input, model } from '@angular/core';
import { EXPLANATION_STYLES } from '../../../models/explanation-styles';
import { ExplanationStyle } from '../../../models/explanation.model';

let nextId = 0;

/**
 * Lets the learner pick an explanation style.
 *
 * Built on native radio inputs inside a <fieldset>, so keyboard (arrow keys) and screen-reader
 * behaviour come for free; CSS only changes how the radios look.
 *
 * `model()` creates a two-way binding: the parent writes `[(value)]="style"`.
 */
@Component({
  selector: 'app-style-picker',
  templateUrl: './style-picker.html',
  styleUrl: './style-picker.scss',
  host: { '[class.compact]': "variant() === 'compact'" },
})
export class StylePicker {
  readonly value = model.required<ExplanationStyle>();
  readonly variant = input<'cards' | 'compact'>('cards');
  readonly legend = input('Choose a style');

  protected readonly styles = EXPLANATION_STYLES;
  /** Each instance needs a unique radio-group name, or two pickers on one page would interfere. */
  protected readonly groupName = `style-picker-${nextId++}`;
}
