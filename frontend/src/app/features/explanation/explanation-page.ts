import { Component, computed, inject, input, signal } from '@angular/core';
import { toObservable, toSignal } from '@angular/core/rxjs-interop';
import { Router, RouterLink } from '@angular/router';
import { catchError, map, of, startWith, switchMap } from 'rxjs';
import {
  DEFAULT_STYLE,
  deeperStyle,
  isExplanationStyle,
  simplerStyle,
  styleLabel,
} from '../../models/explanation-styles';
import { Explanation, ExplanationStyle } from '../../models/explanation.model';
import { validateTopic } from '../../models/topic-validation';
import { ExplanationApi } from '../../services/explanation-api';
import { AiNotice } from '../../shared/components/ai-notice/ai-notice';
import { SampleNotice } from '../../shared/components/sample-notice/sample-notice';
import { StateMessage } from '../../shared/components/state-message/state-message';
import { StylePicker } from '../../shared/components/style-picker/style-picker';
import { Quiz } from '../quiz/quiz';
import { ExplanationState, QuizState } from './explanation-state';

/**
 * Results page. Data flow:
 *
 *   URL ?topic&style ──► input() signals ──► request (computed) ──► toObservable
 *        ──► switchMap(api.explain) ──► ExplanationState ──► toSignal ──► template
 *
 * `switchMap` cancels the previous in-flight request when the topic or style changes, so a slow
 * old response can never overwrite a newer one (a classic race-condition bug). With HttpClient,
 * "cancel" really aborts the browser request.
 *
 * The quiz is a second, dependent pipeline: once the explanation succeeds, its text is sent to
 * /api/quiz. The learner can read the explanation while the quiz is still being written.
 */
@Component({
  selector: 'app-explanation-page',
  imports: [RouterLink, StylePicker, Quiz, SampleNotice, AiNotice, StateMessage],
  templateUrl: './explanation-page.html',
  styleUrl: './explanation-page.scss',
})
export class ExplanationPage {
  private readonly api = inject(ExplanationApi);
  private readonly router = inject(Router);

  /** Bound from query params by withComponentInputBinding(). Undefined when absent from the URL. */
  readonly topic = input<string | undefined>();
  readonly style = input<string | undefined>();

  /** Bumped by "Try again" to re-run the same request. */
  private readonly retryCount = signal(0);
  private readonly quizRetryCount = signal(0);

  /** The URL's style, falling back to the default if it's missing or not a real style. */
  protected readonly currentStyle = computed<ExplanationStyle>(() => {
    const s = this.style();
    return isExplanationStyle(s) ? s : DEFAULT_STYLE;
  });

  protected readonly simpler = computed(() => simplerStyle(this.currentStyle()));
  protected readonly deeper = computed(() => deeperStyle(this.currentStyle()));
  protected readonly styleLabel = styleLabel;

  private readonly request = computed(() => ({
    topic: (this.topic() ?? '').trim(),
    style: this.currentStyle(),
    attempt: this.retryCount(),
  }));

  protected readonly state = toSignal(
    toObservable(this.request).pipe(
      switchMap(({ topic, style }) => {
        if (!topic) return of<ExplanationState>({ status: 'empty' });
        const invalid = validateTopic(topic);
        if (invalid) return of<ExplanationState>({ status: 'invalid', message: invalid });

        return this.api.explain({ topic, style }).pipe(
          map((data): ExplanationState => ({ status: 'success', data })),
          startWith<ExplanationState>({ status: 'loading' }),
          catchError((err: unknown) =>
            of<ExplanationState>({ status: 'error', message: errorMessage(err) }),
          ),
        );
      }),
    ),
    { initialValue: { status: 'loading' } as ExplanationState },
  );

  /** Non-null only once there is an explanation to build a quiz from. */
  private readonly quizRequest = computed(() => {
    const s = this.state();
    return s.status === 'success' ? { data: s.data, attempt: this.quizRetryCount() } : null;
  });

  protected readonly quizState = toSignal(
    toObservable(this.quizRequest).pipe(
      switchMap((req) => {
        if (!req) return of<QuizState>({ status: 'idle' });
        const { topic } = req.data;
        return this.api.quiz({ topic, explanation: quizSourceText(req.data) }).pipe(
          map((quiz): QuizState =>
            quiz.questions.length > 0
              ? { status: 'success', questions: quiz.questions }
              : { status: 'error', message: 'No quiz questions came back. Try again.' },
          ),
          startWith<QuizState>({ status: 'loading' }),
          catchError((err: unknown) =>
            of<QuizState>({ status: 'error', message: errorMessage(err) }),
          ),
        );
      }),
    ),
    { initialValue: { status: 'idle' } as QuizState },
  );

  /** Changing style updates the URL; the URL change flows back in through the inputs. */
  protected changeStyle(style: ExplanationStyle): void {
    this.router.navigate([], { queryParams: { style }, queryParamsHandling: 'merge' });
  }

  protected explainFollowUp(question: string): void {
    this.router.navigate([], { queryParams: { topic: question }, queryParamsHandling: 'merge' });
  }

  protected retry(): void {
    this.retryCount.update((n) => n + 1);
  }

  protected retryQuiz(): void {
    this.quizRetryCount.update((n) => n + 1);
  }
}

function errorMessage(err: unknown): string {
  return err instanceof Error && err.message ? err.message : 'Something went wrong.';
}

/** The text the quiz is grounded in: exactly what the learner was shown. */
function quizSourceText(e: Explanation): string {
  return [e.summary, ...e.explanation, `Key takeaways: ${e.keyTakeaways.join(' ')}`].join('\n\n');
}
