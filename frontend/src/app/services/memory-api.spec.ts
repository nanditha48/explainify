import { HttpClient, provideHttpClient, withInterceptors } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { firstValueFrom } from 'rxjs';
import { MemoryState } from '../models/memory.model';
import { ApiError } from './http-explanation-api';
import { SESSION_HEADER, SESSION_STORAGE_KEY, conversationStore } from './learner-session';
import { HttpMemoryApi } from './memory-api';
import { sessionInterceptor } from './session-interceptor';

const MEMORY: MemoryState = {
  memoryEnabled: false,
  createdAt: '2026-12-24T10:00:00Z',
  preferences: [],
  retention: { conversationHours: 24, sessionDays: 90 },
};

describe('HttpMemoryApi and the session interceptor', () => {
  let api: HttpMemoryApi;
  let http: HttpTestingController;

  beforeEach(() => {
    // An in-memory localStorage, as in documents-page.spec.ts (the test environment's isn't usable).
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
      clear: () => store.clear(),
    });
    sessionStorage.clear();
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(withInterceptors([sessionInterceptor])),
        provideHttpClientTesting(),
        HttpMemoryApi,
      ],
    });
    api = TestBed.inject(HttpMemoryApi);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    http.verify();
    vi.unstubAllGlobals();
  });

  it('starts a session when there is none, then sends its token as a header', async () => {
    expect(api.hasSession()).toBe(false);
    const result = firstValueFrom(api.memory());
    const create = http.expectOne('/api/memory/session');
    expect(create.request.method).toBe('POST');
    expect(create.request.headers.has(SESSION_HEADER)).toBe(false);
    create.flush({ sessionToken: 'tok-1', memoryEnabled: false, createdAt: '' });

    const get = http.expectOne('/api/memory');
    expect(get.request.headers.get(SESSION_HEADER)).toBe('tok-1');
    get.flush(MEMORY);
    expect(await result).toEqual(MEMORY);
    expect(localStorage.getItem(SESSION_STORAGE_KEY)).toBe('tok-1');
  });

  it('replaces a session the server no longer knows, once', async () => {
    localStorage.setItem(SESSION_STORAGE_KEY, 'old');
    conversationStore.set('explain', 'conv-old');
    const result = firstValueFrom(api.memory());
    http
      .expectOne('/api/memory')
      .flush(
        { error: { code: 'session_not_found', message: 'expired' } },
        { status: 404, statusText: 'Not Found' },
      );
    http
      .expectOne('/api/memory/session')
      .flush({ sessionToken: 'new', memoryEnabled: false, createdAt: '' });
    const retry = http.expectOne('/api/memory');
    expect(retry.request.headers.get(SESSION_HEADER)).toBe('new');
    retry.flush(MEMORY);
    await result;
    expect(conversationStore.get('explain')).toBeNull(); // it belonged to the old session
  });

  it('reports backend errors with their code', async () => {
    localStorage.setItem(SESSION_STORAGE_KEY, 'tok');
    const result = firstValueFrom(api.addPreference('studying', 'me@example.com'));
    http
      .expectOne('/api/memory/preferences')
      .flush(
        { error: { code: 'invalid_preference', message: 'That looks like an email address.' } },
        { status: 422, statusText: 'Unprocessable' },
      );
    const err = await result.catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe('invalid_preference');
    expect(err.message).toContain('email');
  });

  it('forget deletes on the server and here', async () => {
    localStorage.setItem(SESSION_STORAGE_KEY, 'tok');
    conversationStore.set('doc.3', 'conv-3');
    const done = firstValueFrom(api.forget());
    const req = http.expectOne('/api/memory');
    expect(req.request.method).toBe('DELETE');
    req.flush(null, { status: 204, statusText: 'No Content' });
    await done;
    expect(localStorage.getItem(SESSION_STORAGE_KEY)).toBeNull();
    expect(conversationStore.get('doc.3')).toBeNull();
  });

  it('the header goes only to the Explainify API, and only when there is a session', () => {
    const client = TestBed.inject(HttpClient);
    client.get('/api/health').subscribe();
    expect(http.expectOne('/api/health').request.headers.has(SESSION_HEADER)).toBe(false);
    localStorage.setItem(SESSION_STORAGE_KEY, 'tok');
    client.get('https://example.org/api/x').subscribe();
    client.get('/apiary').subscribe();
    expect(http.expectOne('https://example.org/api/x').request.headers.has(SESSION_HEADER)).toBe(
      false,
    );
    expect(http.expectOne('/apiary').request.headers.has(SESSION_HEADER)).toBe(false);
  });
});
