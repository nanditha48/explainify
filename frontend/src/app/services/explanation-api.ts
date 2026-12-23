import { Observable } from 'rxjs';
import { Explanation, ExplanationRequest, Quiz, QuizRequest } from '../models/explanation.model';

/**
 * The abstraction every component depends on, instead of a concrete data source.
 *
 * Angular lets an abstract class double as a dependency-injection token, so components write
 * `inject(ExplanationApi)` and app.config.ts decides which implementation they receive:
 *   - HttpExplanationApi: calls FastAPI, which calls the local LLM through Ollama (Phase 2, active)
 *   - SampleExplanationApi: hand-written data, no network (Phase 1; kept for offline demos/tests)
 * Components never change when the source does: this is the Dependency Inversion Principle.
 *
 * Implementations must fail with an `Error` whose `message` is safe to show to the learner.
 */
export abstract class ExplanationApi {
  abstract explain(request: ExplanationRequest): Observable<Explanation>;
  abstract quiz(request: QuizRequest): Observable<Quiz>;
}
