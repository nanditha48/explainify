import { Observable, defer, delay, of, throwError } from 'rxjs';
import { Explanation, ExplanationRequest, Quiz, QuizRequest } from '../models/explanation.model';
import { ExplanationApi } from './explanation-api';
import { DEFAULT_STYLE } from '../models/explanation-styles';
import {
  FEATURED_SAMPLE_TOPIC,
  featuredSample,
  placeholderSample,
  sampleQuiz,
} from './sample-data/sample-explanations';

/** Typing this exact topic makes the sample API fail, so the error state can be tested by hand. */
export const SIMULATED_ERROR_TOPIC = 'simulate error';

/** Roughly how long a small local model takes to start replying, so loading states are visible. */
export const SAMPLE_LATENCY_MS = 900;

/**
 * Phase 1 stand-in for the real backend, kept for offline demos (swap it in via app.config.ts). It returns SAMPLE data (labelled `source: 'sample'`) after
 * a short artificial delay, and can simulate a failure. No network calls, no AI.
 *
 * There is no @Injectable() here: app.config.ts builds it with `useFactory`, which lets tests pass
 * a latency of 0 through the constructor.
 */
export class SampleExplanationApi extends ExplanationApi {
  constructor(private readonly latencyMs: number = SAMPLE_LATENCY_MS) {
    super();
  }

  explain({ topic, style = DEFAULT_STYLE }: ExplanationRequest): Observable<Explanation> {
    // `defer` runs the factory once per subscription, so every call behaves like a fresh request.
    return defer(() => {
      const normalised = topic.trim().toLowerCase();

      if (normalised === SIMULATED_ERROR_TOPIC) {
        return throwError(
          () => new Error('Simulated failure: the explanation service is unavailable.'),
        );
      }

      const result =
        normalised === FEATURED_SAMPLE_TOPIC.toLowerCase()
          ? featuredSample(style)
          : placeholderSample(topic.trim(), style);
      return of(result);
    }).pipe(delay(this.latencyMs));
  }

  quiz({ topic }: QuizRequest): Observable<Quiz> {
    return defer(() => of(sampleQuiz(topic.trim()))).pipe(delay(this.latencyMs));
  }
}
