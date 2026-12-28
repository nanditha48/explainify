import { Explanation, QuizQuestion } from '../../models/explanation.model';

/**
 * Every state the results page can be in, as a discriminated union. The `status` field tells
 * TypeScript which other fields exist, so the template can't read `data` while loading or forget
 * to handle the error case.
 */
export type ExplanationState =
  | { status: 'empty' }
  | { status: 'invalid'; message: string }
  | { status: 'loading' }
  | { status: 'success'; data: Explanation }
  /** traceId: the failed request's execution trace, when it was traced (Under the Hood). */
  | { status: 'error'; message: string; traceId?: string };

/** The quiz card's own state. It is fetched only after the explanation has arrived. */
export type QuizState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'success'; questions: QuizQuestion[]; traceId?: string | null }
  | { status: 'error'; message: string; traceId?: string };
