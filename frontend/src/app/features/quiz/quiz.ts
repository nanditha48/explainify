import { Component, computed, input, linkedSignal } from '@angular/core';
import { QuizQuestion } from '../../models/explanation.model';

/**
 * A mini multiple-choice quiz. Each question locks once answered and then shows whether the
 * learner was right, plus the rationale.
 *
 * State: `answers[i]` is the option index chosen for question i, or null if unanswered.
 * It is a `linkedSignal`, so it resets automatically whenever a new set of questions arrives
 * (e.g. the learner switches style) while still being writable when they click an option.
 */
@Component({
  selector: 'app-quiz',
  templateUrl: './quiz.html',
  styleUrl: './quiz.scss',
})
export class Quiz {
  readonly questions = input.required<QuizQuestion[]>();

  protected readonly answers = linkedSignal<QuizQuestion[], (number | null)[]>({
    source: this.questions,
    computation: (questions) => questions.map(() => null),
  });

  protected readonly answeredCount = computed(
    () => this.answers().filter((a) => a !== null).length,
  );
  protected readonly score = computed(
    () => this.answers().filter((a, i) => a === this.questions()[i]?.correctIndex).length,
  );
  protected readonly finished = computed(
    () => this.questions().length > 0 && this.answeredCount() === this.questions().length,
  );

  protected readonly letters = ['A', 'B', 'C', 'D', 'E', 'F'];

  choose(questionIndex: number, optionIndex: number): void {
    if (this.answers()[questionIndex] !== null) return; // already answered: locked
    this.answers.update((current) =>
      current.map((a, i) => (i === questionIndex ? optionIndex : a)),
    );
  }

  reset(): void {
    this.answers.set(this.questions().map(() => null));
  }

  protected optionState(
    q: QuizQuestion,
    qi: number,
    oi: number,
  ): 'idle' | 'correct' | 'wrong' | 'muted' {
    const chosen = this.answers()[qi];
    if (chosen === null) return 'idle';
    if (oi === q.correctIndex) return 'correct';
    if (oi === chosen) return 'wrong';
    return 'muted';
  }
}
