import { HttpEventType, provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { firstValueFrom, toArray } from 'rxjs';
import { DocumentInfo, UploadEvent } from '../models/document.model';
import { DocumentsApi } from './documents-api';

const DOC = { id: 7, filename: 'notes.pdf', status: 'processing' } as DocumentInfo;

describe('DocumentsApi', () => {
  let api: DocumentsApi;
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    api = TestBed.inject(DocumentsApi);
    http = TestBed.inject(HttpTestingController);
  });
  afterEach(() => http.verify());

  it('uploads the file as multipart form data and reports progress, then the document', async () => {
    const file = new File(['%PDF-1.7'], 'notes.pdf', { type: 'application/pdf' });
    const events = firstValueFrom(api.upload(file).pipe(toArray()));

    const req = http.expectOne('/api/documents/upload');
    expect(req.request.method).toBe('POST');
    expect(req.request.reportProgress).toBe(true);
    expect((req.request.body as FormData).get('file')).toBeInstanceOf(File);

    req.event({ type: HttpEventType.UploadProgress, loaded: 50, total: 200 });
    req.event({ type: HttpEventType.UploadProgress, loaded: 200, total: 200 });
    req.flush(DOC, { status: 202, statusText: 'Accepted' });

    expect(await events).toEqual<UploadEvent[]>([
      { type: 'progress', percent: 25 },
      { type: 'progress', percent: 100 },
      { type: 'done', document: DOC },
    ]);
  });

  it('surfaces upload validation errors from the backend', async () => {
    const result = firstValueFrom(api.upload(new File(['x'], 'a.pdf')));
    http
      .expectOne('/api/documents/upload')
      .flush(
        { error: { code: 'invalid_pdf', message: 'This PDF is password-protected.' } },
        { status: 422, statusText: 'Unprocessable' },
      );
    await expect(result).rejects.toThrow('This PDF is password-protected.');
  });

  it('lists, asks and deletes', async () => {
    const list = firstValueFrom(api.list());
    http.expectOne('/api/documents').flush([DOC]);
    expect(await list).toEqual([DOC]);

    const ask = firstValueFrom(api.ask(7, 'What is it about?'));
    const req = http.expectOne('/api/documents/7/ask');
    expect(req.request.body).toEqual({ question: 'What is it about?' });
    req.flush({ answer: 'A guide.' });
    expect((await ask).answer).toBe('A guide.');

    const del = firstValueFrom(api.delete(7), { defaultValue: undefined });
    const delReq = http.expectOne('/api/documents/7');
    expect(delReq.request.method).toBe('DELETE');
    delReq.flush(null, { status: 204, statusText: 'No Content' });
    await del;
  });

  it('sends the retrieval mode only when one is chosen, and searches all modes', async () => {
    const ask = firstValueFrom(api.ask(7, 'What is E-271?', { mode: 'bm25' }));
    const req = http.expectOne('/api/documents/7/ask');
    expect(req.request.body).toEqual({ question: 'What is E-271?', retrievalMode: 'bm25' });
    req.flush({ answer: 'DNS.' });
    await ask;

    const search = firstValueFrom(api.search(7, 'What is E-271?'));
    const sreq = http.expectOne('/api/documents/7/search');
    expect(sreq.request.method).toBe('POST');
    expect(sreq.request.body).toEqual({ question: 'What is E-271?' });
    sreq.flush({ results: [] });
    expect((await search).results).toEqual([]);

    const some = firstValueFrom(api.search(7, 'q?', ['dense', 'bm25']));
    const some_req = http.expectOne('/api/documents/7/search');
    expect(some_req.request.body).toEqual({ question: 'q?', modes: ['dense', 'bm25'] });
    some_req.flush(
      { error: { code: 'document_not_ready', message: 'This document is still being processed.' } },
      { status: 409, statusText: 'Conflict' },
    );
    await expect(some).rejects.toThrow('still being processed');
  });

  it('sends history and diagnostics only when given', async () => {
    const history = [{ question: 'What is E-271?', answer: 'A DNS error [1].' }];
    const ask = firstValueFrom(api.ask(7, 'How do I fix it?', { history, diagnostics: true }));
    const req = http.expectOne('/api/documents/7/ask');
    expect(req.request.body).toEqual({ question: 'How do I fix it?', history, diagnostics: true });
    req.flush({ answer: 'Set dns.fallback [1].' });
    await ask;

    const plain = firstValueFrom(api.ask(7, 'Hi there?', { history: [], diagnostics: false }));
    const plainReq = http.expectOne('/api/documents/7/ask');
    expect(plainReq.request.body).toEqual({ question: 'Hi there?' });
    plainReq.flush({ answer: 'x' });
    await plain;
  });

  it('explains when the database is down', async () => {
    const list = firstValueFrom(api.list());
    http.expectOne('/api/documents').flush(
      {
        error: {
          code: 'database_unavailable',
          message: 'Can’t reach the document database. Start it with “docker compose up -d”.',
        },
      },
      { status: 503, statusText: 'Service Unavailable' },
    );
    await expect(list).rejects.toThrow(/docker compose up/);
  });
});
