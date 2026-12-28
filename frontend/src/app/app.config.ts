import { provideHttpClient, withInterceptors } from '@angular/common/http';
import { ApplicationConfig, provideBrowserGlobalErrorListeners } from '@angular/core';
import { provideRouter, withComponentInputBinding, withInMemoryScrolling } from '@angular/router';

import { routes } from './app.routes';
import { ExplanationApi } from './services/explanation-api';
import { HttpExplanationApi } from './services/http-explanation-api';
import { HttpMemoryApi, MemoryApi } from './services/memory-api';
import { sessionInterceptor } from './services/session-interceptor';
import { traceInterceptor } from './services/trace-interceptor';

export const appConfig: ApplicationConfig = {
  providers: [
    provideBrowserGlobalErrorListeners(),
    provideRouter(
      routes,
      // Query params like ?topic=…&style=… are bound straight to component `input()`s.
      withComponentInputBinding(),
      withInMemoryScrolling({ scrollPositionRestoration: 'top' }),
    ),

    // HttpClient on its default XHR backend. (withFetch() would use fetch(), which can't report
    // upload progress, and the PDF upload shows a progress bar.)
    // Phase 5, Stage 4: the interceptor adds the anonymous learner session header to /api calls.
    // Part 2: the trace interceptor asks for execution traces of explanations, quizzes and document
    // answers (unless switched off on Under the Hood) and links each response to its trace.
    provideHttpClient(withInterceptors([sessionInterceptor, traceInterceptor])),

    // THE swap point: every component asks for ExplanationApi and gets the backend-backed one.
    // For an offline demo with Phase 1 sample data, use instead:
    //   { provide: ExplanationApi, useFactory: () => new SampleExplanationApi() }
    { provide: ExplanationApi, useClass: HttpExplanationApi },

    // Phase 5, Stage 4: conversations and learner memory. Leave it out and every page works as it
    // did before Stage 4 (pages inject it as optional).
    { provide: MemoryApi, useClass: HttpMemoryApi },
  ],
};
