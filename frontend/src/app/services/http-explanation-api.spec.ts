import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { firstValueFrom } from 'rxjs';
import { Explanation, Quiz } from '../models/explanation.model';
import { ApiError, HttpExplanationApi } from './http-explanation-api';

describe('HttpExplanationApi', () => {
  let api: HttpExplanationApi;
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting(), HttpExplanationApi],
    });
    api = TestBed.inject(HttpExplanationApi);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify()); // no unexpected requests

  it('POSTs topic and style to /api/explain and returns the body', async () => {
    const result = firstValueFrom(api.explain({ topic: 'Black holes', style: 'eli5' }));
    const req = http.expectOne('/api/explain');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ topic: 'Black holes', style: 'eli5' });

    const body = { topic: 'Black holes', title: 'Space vacuum cleaners' } as Explanation;
    req.flush(body);
    expect(await result).toEqual(body);
  });

  it('POSTs the explanation text to /api/quiz', async () => {
    const result = firstValueFrom(api.quiz({ topic: 'Black holes', explanation: 'Text…' }));
    const req = http.expectOne('/api/quiz');
    expect(req.request.body).toEqual({ topic: 'Black holes', explanation: 'Text…' });
    req.flush({ topic: 'Black holes', questions: [] } satisfies Quiz);
    expect((await result).questions).toEqual([]);
  });

  it('surfaces the backend error message', async () => {
    const result = firstValueFrom(api.explain({ topic: 'Black holes', style: 'simple' }));
    http.expectOne('/api/explain').flush(
      {
        error: { code: 'llm_timeout', message: 'The local model took longer than 120 seconds.' },
      },
      { status: 504, statusText: 'Gateway Timeout' },
    );
    await expect(result).rejects.toThrow('The local model took longer than 120 seconds.');
  });

  it('keeps the request id of a failed request, for finding it in the server log', async () => {
    const result = firstValueFrom(api.explain({ topic: 'Black holes', style: 'simple' }));
    http.expectOne('/api/explain').flush(
      { error: { code: 'llm_unavailable', message: 'Ollama is not running.' } },
      { status: 503, statusText: 'Service Unavailable', headers: { 'X-Request-ID': 'a1b2c3d4e5f60718' } },
    );
    const err = await result.catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).requestId).toBe('a1b2c3d4e5f60718');
    expect((err as ApiError).message).toBe('Ollama is not running.');
  });

  it('explains when the backend cannot be reached at all', async () => {
    const result = firstValueFrom(api.explain({ topic: 'Black holes', style: 'simple' }));
    http.expectOne('/api/explain').error(new ProgressEvent('error'), { status: 0 });
    await expect(result).rejects.toThrow(/Can’t reach the Explainify backend/);
  });

  it('handles the dev proxy answering 500 because the backend is down', async () => {
    const result = firstValueFrom(api.explain({ topic: 'Black holes', style: 'simple' }));
    http.expectOne('/api/explain').flush('', { status: 500, statusText: 'Internal Server Error' });
    await expect(result).rejects.toThrow(/running on port 8000/);
  });

  it('explains a 404 from a dev server without the /api proxy', async () => {
    const result = firstValueFrom(api.explain({ topic: 'Black holes', style: 'simple' }));
    http.expectOne('/api/explain').flush('Cannot POST', { status: 404, statusText: 'Not Found' });
    await expect(result).rejects.toThrow(/Restart the frontend/);
  });

  it('handles a proxy error with no JSON body', async () => {
    const result = firstValueFrom(api.explain({ topic: 'Black holes', style: 'simple' }));
    http.expectOne('/api/explain').flush('Bad gateway', { status: 502, statusText: 'Bad Gateway' });
    await expect(result).rejects.toThrow(/isn’t responding/);
  });
});
