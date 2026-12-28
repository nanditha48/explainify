import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { firstValueFrom } from 'rxjs';
import { ASK_SUPPORTED, QUIZ } from '../features/under-the-hood/testing/trace-fixtures';
import { SAVED_TRACES_KEY, TraceRegistry } from './trace-registry';
import { TracesApi } from './traces-api';

describe('TracesApi saved copies', () => {
  let http: HttpTestingController;
  let api: TracesApi;

  beforeEach(() => {
    sessionStorage.clear();
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
    http = TestBed.inject(HttpTestingController);
    api = TestBed.inject(TracesApi);
  });
  afterEach(() => http.verify());

  const notFound = { error: { code: 'trace_not_found', message: 'gone' } };
  const saved = () => JSON.parse(sessionStorage.getItem(SAVED_TRACES_KEY) ?? '[]') as { traceId: string }[];

  async function fetchOk(trace: typeof QUIZ) {
    const p = firstValueFrom(api.get(trace.traceId));
    http.expectOne(`/api/traces/${trace.traceId}`).flush(trace);
    return p;
  }

  it('keeps a copy of each trace it opened, newest first', async () => {
    await fetchOk(QUIZ);
    await fetchOk(ASK_SUPPORTED);
    expect(saved().map((t) => t.traceId)).toEqual([ASK_SUPPORTED.traceId, QUIZ.traceId]);
  });

  it('always asks the server first, and uses the copy only when the server no longer has it', async () => {
    await fetchOk(QUIZ);
    const p = firstValueFrom(api.get(QUIZ.traceId));
    http.expectOne(`/api/traces/${QUIZ.traceId}`).flush(notFound, { status: 404, statusText: 'Not Found' });
    const trace = await p;
    expect(trace.traceId).toBe(QUIZ.traceId);
    expect(api.isSavedCopy(trace)).toBe(true);
  });

  it('does not use the copy for other errors', async () => {
    await fetchOk(QUIZ);
    const p = firstValueFrom(api.get(QUIZ.traceId));
    http.expectOne(`/api/traces/${QUIZ.traceId}`).flush({ error: { code: 'internal', message: 'x' } }, { status: 500, statusText: 'Error' });
    await expect(p).rejects.toBeTruthy();
  });

  it('fails when there is no copy', async () => {
    const p = firstValueFrom(api.get(QUIZ.traceId));
    http.expectOne(`/api/traces/${QUIZ.traceId}`).flush(notFound, { status: 404, statusText: 'Not Found' });
    await expect(p).rejects.toBeTruthy();
  });

  it('a server copy is not marked as saved', async () => {
    expect(api.isSavedCopy(await fetchOk(QUIZ))).toBe(false);
  });

  it('clearing the recent list also clears the copies', async () => {
    await fetchOk(QUIZ);
    TestBed.inject(TraceRegistry).clearRecent();
    expect(sessionStorage.getItem(SAVED_TRACES_KEY)).toBeNull();
  });

  it('ignores a malformed saved list', async () => {
    sessionStorage.setItem(SAVED_TRACES_KEY, '{"not":"a list"}');
    const p = firstValueFrom(api.get(QUIZ.traceId));
    http.expectOne(`/api/traces/${QUIZ.traceId}`).flush(notFound, { status: 404, statusText: 'Not Found' });
    await expect(p).rejects.toBeTruthy();
  });
});
