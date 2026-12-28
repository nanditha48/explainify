import { HttpClient, provideHttpClient, withInterceptors } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { Component, input } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { firstValueFrom } from 'rxjs';
import { TRACE_HEADER, TRACE_ID_HEADER } from '../models/trace.model';
import { TraceLink } from '../shared/components/trace-link/trace-link';
import { ApiError, HttpExplanationApi, errorTraceId } from './http-explanation-api';
import { traceInterceptor, traceOperation } from './trace-interceptor';
import { TRACE_PREF_KEY, TraceRegistry } from './trace-registry';

const ID = '0123456789abcdef0123456789abcdef';

describe('trace interceptor', () => {
  let http: HttpTestingController;
  let client: HttpClient;
  let store: Map<string, string>;

  beforeEach(() => {
    store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
    });
    sessionStorage.clear();
  });
  afterEach(() => {
    http?.verify();
    vi.unstubAllGlobals();
  });

  /** Tracing is opt-in: `traced` stands for the learner having switched it on. */
  function setup({ traced = true } = {}) {
    if (traced) store.set(TRACE_PREF_KEY, 'on');
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(withInterceptors([traceInterceptor])),
        provideHttpClientTesting(),
        HttpExplanationApi,
      ],
    });
    http = TestBed.inject(HttpTestingController);
    client = TestBed.inject(HttpClient);
    return TestBed.inject(TraceRegistry);
  }

  it('traces only explanations, quizzes and document answers', () => {
    expect(traceOperation('POST', '/api/explain')).toBe('explain');
    expect(traceOperation('POST', '/api/quiz')).toBe('quiz');
    expect(traceOperation('POST', '/api/documents/12/ask')).toBe('ask');
    expect(traceOperation('GET', '/api/explain')).toBeNull();
    expect(traceOperation('POST', '/api/documents/12/search')).toBeNull();
    expect(traceOperation('POST', '/api/memory/session')).toBeNull();
    expect(traceOperation('POST', 'https://elsewhere.example/api/explain')).toBeNull();
  });

  it('asks for a trace and links the response body to its id', async () => {
    const registry = setup();
    const body = { title: 'x' };
    const result = firstValueFrom(client.post('/api/explain', { topic: 'Gravity' }));
    const req = http.expectOne('/api/explain');
    expect(req.request.headers.get(TRACE_HEADER)).toBe('1');
    expect(req.request.body).toEqual({ topic: 'Gravity' }); // unchanged
    req.flush(body, { headers: { [TRACE_ID_HEADER]: ID } });
    const received = await result;
    expect(registry.idFor(received)).toBe(ID);
    expect(registry.recent()[0]).toMatchObject({ id: ID, operation: 'explain', ok: true });
    expect(JSON.stringify(registry.recent())).not.toContain('Gravity');
  });

  it('keeps the browser-measured round trip in this tab only', async () => {
    const registry = setup();
    const now = vi.spyOn(performance, 'now').mockReturnValueOnce(1000).mockReturnValueOnce(1750);
    const result = firstValueFrom(client.post('/api/explain', { topic: 'Gravity' }));
    http.expectOne('/api/explain').flush({ title: 'x' }, { headers: { [TRACE_ID_HEADER]: ID } });
    await result;
    now.mockRestore();
    expect(registry.browserMs(ID)).toBe(750);
    http.expectNone(() => true); // never sent anywhere
  });

  it('does not ask for traces of other requests', () => {
    setup();
    client.get('/api/documents').subscribe();
    client.post('/api/documents/3/search', { question: 'q' }).subscribe();
    for (const url of ['/api/documents', '/api/documents/3/search']) {
      expect(http.expectOne(url).request.headers.has(TRACE_HEADER)).toBe(false);
    }
  });

  it('is off by default: no header, nothing recorded, nothing to link', async () => {
    const registry = setup({ traced: false });
    expect(registry.enabled()).toBe(false);
    const results: Promise<unknown>[] = [];
    for (const url of ['/api/explain', '/api/quiz', '/api/documents/4/ask']) {
      results.push(firstValueFrom(client.post(url, {})));
      const req = http.expectOne(url);
      expect(req.request.headers.has(TRACE_HEADER)).toBe(false);
      // Even a stray trace id on the response is not picked up while tracing is off.
      req.flush({}, { headers: { [TRACE_ID_HEADER]: ID } });
    }
    for (const r of results) expect(registry.idFor(await r)).toBeNull();
    expect(registry.recent()).toEqual([]);
    expect(store.has(TRACE_PREF_KEY)).toBe(false); // off without anything being written
  });

  it('a failed request while tracing is off carries no trace id', async () => {
    setup({ traced: false });
    const api = TestBed.inject(HttpExplanationApi);
    const result = firstValueFrom(api.explain({ topic: 'Gravity', style: 'simple' })).catch((e: unknown) => e);
    const req = http.expectOne('/api/explain');
    expect(req.request.headers.has(TRACE_HEADER)).toBe(false);
    req.flush(
      { error: { code: 'llm_unavailable', message: 'Ollama is not running.' } },
      { status: 503, statusText: 'Unavailable' },
    );
    expect(errorTraceId(await result)).toBeFalsy();
    expect(TestBed.inject(TraceRegistry).recent()).toEqual([]);
  });

  it('only an explicit "on" enables tracing', () => {
    for (const stored of ['off', 'true', '1', '']) {
      store.set(TRACE_PREF_KEY, stored);
      expect(new TraceRegistry().enabled()).toBe(false);
    }
    store.set(TRACE_PREF_KEY, 'on');
    expect(new TraceRegistry().enabled()).toBe(true);
  });

  it('switching tracing on and off takes effect on the next request', () => {
    const registry = setup({ traced: false });
    registry.setEnabled(true);
    expect(store.get(TRACE_PREF_KEY)).toBe('on');
    client.post('/api/quiz', {}).subscribe();
    expect(http.expectOne('/api/quiz').request.headers.get(TRACE_HEADER)).toBe('1');
    registry.setEnabled(false);
    expect(store.get(TRACE_PREF_KEY)).toBe('off');
    client.post('/api/quiz', {}).subscribe();
    expect(http.expectOne('/api/quiz').request.headers.has(TRACE_HEADER)).toBe(false);
  });

  it('ignores a trace id that is not one', async () => {
    const registry = setup();
    const result = firstValueFrom(client.post('/api/explain', {}));
    http.expectOne('/api/explain').flush({}, { headers: { [TRACE_ID_HEADER]: '<script>' } });
    expect(registry.idFor(await result)).toBeNull();
    expect(registry.recent()).toEqual([]);
  });

  it('keeps the trace id of a failed request on the error', async () => {
    setup();
    const api = TestBed.inject(HttpExplanationApi);
    const result = firstValueFrom(api.explain({ topic: 'Gravity', style: 'simple' })).catch((e: unknown) => e);
    http
      .expectOne('/api/explain')
      .flush(
        { error: { code: 'llm_unavailable', message: 'Ollama is not running.' } },
        { status: 503, statusText: 'Unavailable', headers: { [TRACE_ID_HEADER]: ID } },
      );
    const err = await result;
    expect(err).toBeInstanceOf(ApiError);
    expect(errorTraceId(err)).toBe(ID);
    expect(TestBed.inject(TraceRegistry).recent()[0]).toMatchObject({ id: ID, ok: false });
  });
});

@Component({
  imports: [TraceLink],
  template: `<app-trace-link [result]="result()" [traceId]="traceId()" />`,
})
class Host {
  readonly result = input<unknown>(null);
  readonly traceId = input<string | null>(null);
}

describe('TraceLink', () => {
  async function render(result: unknown, traceId: string | null = null, traced = false) {
    TestBed.configureTestingModule({ imports: [Host], providers: [provideRouter([])] });
    if (traced) TestBed.inject(TraceRegistry).record(result, ID, 'ask', true);
    const fixture = TestBed.createComponent(Host);
    fixture.componentRef.setInput('result', result);
    fixture.componentRef.setInput('traceId', traceId);
    await fixture.whenStable();
    return fixture.nativeElement as HTMLElement;
  }

  it('links a traced result to its own trace', async () => {
    const el = await render({}, null, true);
    const a = el.querySelector('a')!;
    expect(a.textContent).toContain('See how this was made');
    expect(a.getAttribute('href')).toBe(`/under-the-hood?trace=${ID}`);
  });

  it('shows nothing for a result that was not traced', async () => {
    const el = await render({});
    expect(el.querySelector('a')).toBeNull();
  });

  it('links a failed request by its trace id', async () => {
    const el = await render(null, ID);
    expect(el.querySelector('a')?.getAttribute('href')).toContain(ID);
  });
});

describe('Under the Hood links follow the tracing switch', () => {
  let store: Map<string, string>;
  beforeEach(() => {
    store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
    });
    sessionStorage.clear();
  });
  afterEach(() => vi.unstubAllGlobals());

  /** One explanation request through the real API client and interceptor, then its link. */
  async function explainAndRender(tracingOn: boolean) {
    if (tracingOn) store.set(TRACE_PREF_KEY, 'on');
    TestBed.configureTestingModule({
      imports: [Host],
      providers: [
        provideRouter([]),
        provideHttpClient(withInterceptors([traceInterceptor])),
        provideHttpClientTesting(),
        HttpExplanationApi,
      ],
    });
    const http = TestBed.inject(HttpTestingController);
    const result = firstValueFrom(TestBed.inject(HttpExplanationApi).explain({ topic: 'Gravity', style: 'simple' }));
    const req = http.expectOne('/api/explain');
    const asked = req.request.headers.get(TRACE_HEADER);
    // The backend only returns a trace id when it was asked for one (backend/tests/test_trace_api.py).
    req.flush({ title: 'Gravity' }, { headers: asked === '1' ? { [TRACE_ID_HEADER]: ID } : {} });
    const fixture = TestBed.createComponent(Host);
    fixture.componentRef.setInput('result', await result);
    await fixture.whenStable();
    http.verify();
    return { asked, el: fixture.nativeElement as HTMLElement };
  }

  it('with tracing on, the request asks for a trace and the result links to it', async () => {
    const { asked, el } = await explainAndRender(true);
    expect(asked).toBe('1');
    expect(el.querySelector('a')?.getAttribute('href')).toBe(`/under-the-hood?trace=${ID}`);
  });

  it('with tracing off (the default), no trace is asked for and no link is shown', async () => {
    const { asked, el } = await explainAndRender(false);
    expect(asked).toBeNull();
    expect(el.querySelector('a')).toBeNull();
  });
});
