import { HttpInterceptorFn } from '@angular/common/http';
import { inject } from '@angular/core';
import { API_BASE } from './http-explanation-api';
import { LearnerSession, SESSION_HEADER } from './learner-session';

/**
 * Adds the learner session header to Explainify API calls, and only to them: the token never
 * goes to any other origin. No token, no header: requests are exactly what they were before.
 */
export const sessionInterceptor: HttpInterceptorFn = (req, next) => {
  const token = inject(LearnerSession).token();
  if (!token || !req.url.startsWith(`${API_BASE}/`) || req.headers.has(SESSION_HEADER)) {
    return next(req);
  }
  return next(req.clone({ setHeaders: { [SESSION_HEADER]: token } }));
};
