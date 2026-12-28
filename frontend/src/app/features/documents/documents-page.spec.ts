import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { Subject, of } from 'rxjs';
import {
  AskResponse,
  DocumentInfo,
  RetrievalMode,
  SearchResponse,
  UploadEvent,
} from '../../models/document.model';
import { AskOptions, DocumentsApi } from '../../services/documents-api';
import { ApiError } from '../../services/http-explanation-api';
import { TraceRegistry } from '../../services/trace-registry';
import { DocumentsPage, LAB_STORAGE_KEY } from './documents-page';

const doc = (over: Partial<DocumentInfo> = {}): DocumentInfo => ({
  id: 1,
  filename: 'guide.pdf',
  status: 'ready',
  error: null,
  title: 'Science Guide',
  sizeBytes: 12_000,
  pageCount: 12,
  pagesWithText: 12,
  chunkCount: 12,
  embeddingModel: 'm',
  uploadedAt: '2026-12-23T10:00:00Z',
  processedAt: null,
  ...over,
});

const ANSWER: AskResponse = {
  question: 'Why do germs survive?',
  answer: 'Resistant survivors multiply [1].',
  supported: true,
  generalKnowledge: 'Viruses are not affected by antibiotics.',
  documentId: 1,
  documentName: 'guide.pdf',
  pages: [9],
  sources: [
    {
      sourceNumber: 1,
      chunkId: 9,
      chunkIndex: 8,
      pageNumber: 9,
      excerpt: 'Antibiotic resistance…',
      similarity: 0.46,
      cited: true,
      scores: { dense: 0.46, bm25: 7.1, fusion: 0.0325, rerank: 6.2 },
    },
  ],
  model: 'llama3.1',
  retrieval: {
    mode: 'hybrid_with_reranking',
    requestedMode: 'hybrid_with_reranking',
    fallback: null,
    retrieved: 4,
    relevant: 3,
    droppedDuplicates: 1,
    droppedForBudget: 0,
    timingsMs: { total: 61.4 },
  },
};

const hit = (chunkId: number, rank: number, relevant = true) => ({
  rank,
  chunkId,
  chunkIndex: chunkId - 1,
  pageNumber: chunkId,
  excerpt: `Passage ${chunkId}`,
  relevant,
  scores: { dense: 0.41, bm25: 6.5, fusion: 0.0323, rerank: 5.5 },
  ranks: { dense: 2, bm25: 1, fusion: 1, rerank: rank },
});

const SEARCH: SearchResponse = {
  question: 'Why do germs survive?',
  documentId: 1,
  documentName: 'guide.pdf',
  results: [
    {
      mode: 'dense',
      requestedMode: 'dense',
      fallback: null,
      latencyMs: 4.2,
      timingsMs: {},
      hits: [hit(9, 1), hit(2, 2, false)],
    },
    {
      mode: 'bm25',
      requestedMode: 'bm25',
      fallback: null,
      latencyMs: 0.2,
      timingsMs: {},
      hits: [],
    },
    {
      mode: 'hybrid',
      requestedMode: 'hybrid',
      fallback: null,
      latencyMs: 4.4,
      timingsMs: {},
      hits: [hit(9, 1)],
    },
    {
      mode: 'hybrid',
      requestedMode: 'hybrid_with_reranking',
      fallback: 'The reranking model couldn’t be loaded. Showing hybrid results without reranking.',
      latencyMs: 5.0,
      timingsMs: {},
      hits: [hit(9, 1)],
    },
  ],
};

/** A controllable fake: each call returns a Subject the test resolves when it wants. */
class FakeDocumentsApi {
  listResult: Subject<DocumentInfo[]> = new Subject();
  uploadResult = new Subject<UploadEvent>();
  askResult = new Subject<AskResponse>();
  searchResult = new Subject<SearchResponse>();
  asked: [number, string][] = [];
  askedModes: (RetrievalMode | undefined)[] = [];
  searched: [number, string][] = [];
  uploads: File[] = [];
  list = () => (this.listResult = new Subject<DocumentInfo[]>());
  upload = (f: File) => (this.uploads.push(f), (this.uploadResult = new Subject<UploadEvent>()));
  askedOptions: AskOptions[] = [];
  ask = (id: number, q: string, options: AskOptions = {}) => (
    this.asked.push([id, q]),
    this.askedModes.push(options.mode),
    this.askedOptions.push(options),
    (this.askResult = new Subject())
  );
  search = (id: number, q: string) => (
    this.searched.push([id, q]),
    (this.searchResult = new Subject())
  );
  delete = () => of(undefined);
}

describe('DocumentsPage', () => {
  // An in-memory localStorage, so tests don't depend on the test environment's storage.
  beforeEach(() => {
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
      clear: () => store.clear(),
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  async function setup(selectedDoc?: string) {
    const api = new FakeDocumentsApi();
    TestBed.configureTestingModule({
      imports: [DocumentsPage],
      providers: [provideRouter([]), { provide: DocumentsApi, useValue: api }],
    });
    const fixture = TestBed.createComponent(DocumentsPage);
    fixture.componentRef.setInput('doc', selectedDoc);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    const stable = () => fixture.whenStable();
    return { fixture, api, el, stable };
  }

  it('shows loading, then the empty state', async () => {
    const { api, el, stable } = await setup();
    expect(el.textContent).toContain('Loading your documents');
    api.listResult.next([]);
    await stable();
    expect(el.textContent).toContain('No documents yet');
    expect(el.textContent).toContain('Pick a document');
  });

  it('shows a list error with retry', async () => {
    const { api, el, stable } = await setup();
    api.listResult.error(new Error('Can’t reach the document database.'));
    await stable();
    expect(el.querySelector('[role=alert]')?.textContent).toContain('document database');
    const first = api.listResult;
    (el.querySelector('.library .inline-error button') as HTMLButtonElement).click();
    expect(api.listResult).not.toBe(first); // a new list request was made
  });

  it('rejects non-PDF files before uploading', async () => {
    const { fixture, api, el, stable } = await setup();
    api.listResult.next([]);
    fixture.componentInstance.startUpload(new File(['hi'], 'notes.txt', { type: 'text/plain' }));
    await stable();
    expect(api.uploads).toEqual([]);
    expect(el.querySelector('[role=alert]')?.textContent).toContain('Only PDF files');
  });

  it('shows upload progress, then selects the new document', async () => {
    const { fixture, api, el, stable } = await setup();
    const navigate = vi.spyOn(TestBed.inject(Router), 'navigate').mockResolvedValue(true);
    api.listResult.next([]);
    fixture.componentInstance.startUpload(
      new File(['%PDF'], 'guide.pdf', { type: 'application/pdf' }),
    );
    api.uploadResult.next({ type: 'progress', percent: 40 });
    await stable();
    expect(el.querySelector('[role=progressbar]')?.getAttribute('aria-valuenow')).toBe('40');

    fixture.componentInstance.startUpload(new File(['%PDF'], 'again.pdf')); // ignored while busy
    expect(api.uploads.length).toBe(1);

    api.uploadResult.next({ type: 'done', document: doc({ status: 'processing' }) });
    await stable();
    expect(el.querySelector('.doc-list')?.textContent).toContain('processing');
    expect(navigate).toHaveBeenCalledWith([], { queryParams: { doc: 1 } });
  });

  it('shows processing and failed states for the selected document', async () => {
    const { api, el, stable } = await setup('1');
    api.listResult.next([
      doc({ status: 'failed', error: 'No extractable text. OCR isn’t supported.' }),
    ]);
    await stable();
    expect(el.querySelector('.workspace')?.textContent).toContain('couldn’t be processed');
    expect(el.querySelector('.workspace')?.textContent).toContain('OCR');
  });

  it('asks a question, blocks duplicates, and shows the answer with pages and sources', async () => {
    const { fixture, api, el, stable } = await setup('1');
    api.listResult.next([doc()]);
    await stable();

    const textarea = el.querySelector('textarea')!;
    textarea.value = 'Why do germs survive?';
    textarea.dispatchEvent(new Event('input'));
    el.querySelector('form')!.dispatchEvent(new Event('submit'));
    await stable();
    expect(api.asked).toEqual([[1, 'Why do germs survive?']]);
    expect(el.textContent).toContain('Searching the document');
    expect((el.querySelector('form button') as HTMLButtonElement).disabled).toBe(true);

    textarea.value = 'Another one?';
    textarea.dispatchEvent(new Event('input'));
    el.querySelector('form')!.dispatchEvent(new Event('submit'));
    expect(api.asked.length).toBe(1); // still answering: no duplicate request

    api.askResult.next(ANSWER);
    await stable();
    const card = el.querySelector('app-answer-card')!;
    expect(card.textContent).toContain('From your document · page 9');
    expect(card.textContent).toContain('Resistant survivors multiply');
    expect(card.textContent).toContain('Beyond the document');
    expect(card.textContent).toContain('[1] Page 9');
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('shows an error for a failed question and retries it', async () => {
    const { api, el, stable } = await setup('1');
    api.listResult.next([doc()]);
    await stable();
    const textarea = el.querySelector('textarea')!;
    textarea.value = 'What is inflation?';
    textarea.dispatchEvent(new Event('input'));
    el.querySelector('form')!.dispatchEvent(new Event('submit'));
    api.askResult.error(new Error('The local model took too long.'));
    await stable();
    expect(el.querySelector('.thread [role=alert]')?.textContent).toContain('took too long');

    (el.querySelector('.thread [role=alert] button') as HTMLButtonElement).click();
    await stable();
    expect(api.asked).toEqual([
      [1, 'What is inflation?'],
      [1, 'What is inflation?'],
    ]);
  });

  it('offers "What happened behind the scenes?" under an answer; asking again repeats the same question', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    await askOne(env);
    env.api.askResult.next({ ...ANSWER });
    await env.stable();
    const toggle = [...env.el.querySelectorAll('app-behind-the-scenes button')].find((b) =>
      b.textContent?.includes('What happened behind the scenes?'),
    ) as HTMLButtonElement;
    toggle.click();
    await env.stable();
    expect(env.el.querySelector('app-behind-the-scenes')?.textContent).toContain('Recording is off');
    const again = [...env.el.querySelectorAll('app-behind-the-scenes button')].find((b) =>
      b.textContent?.includes('Switch recording on and ask again'),
    ) as HTMLButtonElement;
    again.click();
    await env.stable();
    expect(TestBed.inject(TraceRegistry).enabled()).toBe(true);
    expect(env.api.asked).toEqual([
      [1, 'Why do germs survive?'],
      [1, 'Why do germs survive?'],
    ]);
  });

  it('links a traced answer, and a failed question, to their own traces', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    await askOne(env);
    const answer = { ...ANSWER };
    TestBed.inject(TraceRegistry).record(answer, 'a'.repeat(32), 'ask', true);
    env.api.askResult.next(answer);
    await env.stable();
    const link = env.el.querySelector<HTMLAnchorElement>('app-answer-card app-trace-link a');
    expect(link?.getAttribute('href')).toBe(`/under-the-hood?trace=${'a'.repeat(32)}`);

    await askOne(env, 'And viruses?');
    env.api.askResult.error(new ApiError('The local model took too long.', 504, 'llm_timeout', 'r', 'b'.repeat(32)));
    await env.stable();
    const failed = env.el.querySelector<HTMLAnchorElement>('.thread [role=alert] app-trace-link a');
    expect(failed?.textContent).toContain('See what went wrong');
    expect(failed?.getAttribute('href')).toContain('b'.repeat(32));
  });

  it('validates the question', async () => {
    const { api, el, stable } = await setup('1');
    api.listResult.next([doc()]);
    await stable();
    el.querySelector('form')!.dispatchEvent(new Event('submit'));
    await stable();
    expect(api.asked).toEqual([]);
    expect(el.querySelector('.workspace [role=alert]')?.textContent).toContain('Type a question');
  });

  // --- Retrieval lab (Phase 4) -------------------------------------------------------------------

  async function askOne(
    env: Awaited<ReturnType<typeof setup>>,
    question = 'Why do germs survive?',
  ) {
    const textarea = env.el.querySelector('textarea')!;
    textarea.value = question;
    textarea.dispatchEvent(new Event('input'));
    env.el.querySelector('form')!.dispatchEvent(new Event('submit'));
    await env.stable();
  }

  it('keeps retrieval diagnostics hidden by default', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    await askOne(env);
    env.api.askResult.next(ANSWER);
    await env.stable();
    expect(env.api.askedModes).toEqual([undefined]); // the server's default mode
    expect(env.el.querySelector('details.lab')?.hasAttribute('open')).toBe(false);
    expect(env.el.querySelector('.lab-compare')).toBeNull();
    expect(env.el.querySelector('app-retrieval-comparison')).toBeNull();
    expect(env.el.textContent).not.toContain('Retrieved with');
    expect(env.el.querySelector('app-answer-card')?.textContent).toContain('46% match');
  });

  it('lets the lab choose a retrieval mode and shows how passages were retrieved', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    const lab = env.el.querySelector('details.lab') as HTMLDetailsElement;
    lab.open = true;
    lab.dispatchEvent(new Event('toggle'));
    const select = lab.querySelector('select')!;
    select.value = 'bm25';
    select.dispatchEvent(new Event('change'));
    await env.stable();
    expect(localStorage.getItem(LAB_STORAGE_KEY)).toBe('1');

    await askOne(env);
    expect(env.api.askedModes).toEqual(['bm25']);
    const bm25Answer: AskResponse = {
      ...ANSWER,
      sources: [{ ...ANSWER.sources[0], similarity: null }],
      retrieval: {
        ...ANSWER.retrieval!,
        mode: 'bm25',
        requestedMode: 'bm25',
        droppedDuplicates: 0,
      },
    };
    env.api.askResult.next(bm25Answer);
    await env.stable();
    const card = env.el.querySelector('app-answer-card')!.textContent!;
    expect(card).toContain('Retrieved with BM25 (keywords)');
    expect(card).toContain('3 of 4 passages relevant');
    expect(card).not.toContain('% match'); // BM25 computes no cosine similarity
  });

  it('remembers the open lab and compares all retrieval methods for an answer', async () => {
    localStorage.setItem(LAB_STORAGE_KEY, '1');
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    await askOne(env);
    env.api.askResult.next(ANSWER);
    await env.stable();
    expect(env.el.textContent).toContain('1 duplicate removed');

    const button = [...env.el.querySelectorAll('button')].find((b) =>
      b.textContent?.includes('Compare retrieval methods'),
    )!;
    button.click();
    await env.stable();
    expect(env.api.searched).toEqual([[1, 'Why do germs survive?']]);
    expect(env.el.textContent).toContain('Running all four retrieval methods');

    env.api.searchResult.next(SEARCH);
    await env.stable();
    const panel = env.el.querySelector('app-retrieval-comparison')!;
    const columns = panel.querySelectorAll('.col');
    expect(columns.length).toBe(4);
    expect(columns[0].textContent).toContain('Dense (meaning)');
    expect(columns[0].textContent).toContain('cos 0.410');
    expect(columns[0].querySelector('li.cited')?.textContent).toContain('page 9'); // cited chunk 9
    expect(columns[0].querySelector('li.weak')?.textContent).toContain('below threshold');
    expect(columns[1].textContent).toContain('no passage shares a word');
    expect(columns[2].textContent).toContain('RRF 0.0323 (dense #2, BM25 #1)');
    expect(columns[3].textContent).toContain('Hybrid + reranking → Hybrid');
    expect(columns[3].textContent).toContain('without reranking');
  });

  it('shows a comparison error with a retry', async () => {
    localStorage.setItem(LAB_STORAGE_KEY, '1');
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    await askOne(env);
    env.api.askResult.next(ANSWER);
    await env.stable();
    const compare = () =>
      [...env.el.querySelectorAll('button')].find(
        (b) => b.textContent?.includes('omparison') || b.textContent?.includes('Compare'),
      )!;
    compare().click();
    env.api.searchResult.error(new Error('The backend isn’t responding.'));
    await env.stable();
    expect(env.el.querySelector('.thread [role=alert]')?.textContent).toContain('isn’t responding');
    expect(compare().textContent).toContain('Try the comparison again');
    compare().click();
    expect(env.api.searched.length).toBe(2);
  });

  // --- Phase 5: follow-ups and verification --------------------------------------------------

  it('sends earlier answered turns as history so follow-ups can be rewritten', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    await askOne(env, 'Why do germs survive?');
    expect(env.api.askedOptions[0].history).toEqual([]);
    expect(env.api.askedOptions[0].diagnostics).toBe(false); // lab closed: no trace requested
    env.api.askResult.next(ANSWER);
    await env.stable();

    await askOne(env, 'How fast does that happen?');
    expect(env.api.askedOptions[1].history).toEqual([
      { question: 'Why do germs survive?', answer: 'Resistant survivors multiply [1].' },
    ]);
    env.api.askResult.next({
      ...ANSWER,
      question: 'How fast does that happen?',
      rewrittenQuestion: 'How fast do resistant survivors multiply?',
    });
    await env.stable();
    const cards = env.el.querySelectorAll('app-answer-card');
    expect(cards[1].textContent).toContain(
      'Answering: “How fast do resistant survivors multiply?”',
    );
  });

  it('explains partial, unverified and not-in-document answers', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    const verification = {
      status: 'partial' as const,
      reason: null,
      missingTerms: [],
      retries: 1,
      claimsChecked: 2,
      claimsSupported: 1,
      claimsRemoved: 1,
    };
    await askOne(env);
    env.api.askResult.next({ ...ANSWER, verification });
    await env.stable();
    await askOne(env, 'Is it checked?');
    env.api.askResult.next({ ...ANSWER, verification: { ...verification, status: 'unverified' } });
    await env.stable();
    await askOne(env, 'How do I reset my iPhone?');
    env.api.askResult.next({
      ...ANSWER,
      supported: false,
      answer: 'The document does not provide enough information to answer this question.',
      verification: {
        ...verification,
        status: 'abstained',
        reason: 'not_in_document',
        missingTerms: ['iPhone'],
      },
    });
    await env.stable();
    const cards = [...env.el.querySelectorAll('app-answer-card')].map((c) => c.textContent!);
    expect(cards[0]).toContain('Only part of the answer could be checked');
    expect(cards[1]).toContain('couldn’t be double-checked');
    expect(cards[2]).toContain('Your document doesn’t mention “iPhone”');
    expect(cards[2]).not.toContain('Verification:'); // developer details stay in the lab
  });

  it('requests the trace and shows verification details when the lab is open', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    const lab = env.el.querySelector('details.lab') as HTMLDetailsElement;
    lab.open = true;
    lab.dispatchEvent(new Event('toggle'));
    await env.stable();
    await askOne(env);
    expect(env.api.askedOptions[0].diagnostics).toBe(true);
    env.api.askResult.next({
      ...ANSWER,
      verification: {
        status: 'supported',
        reason: null,
        missingTerms: [],
        retries: 1,
        claimsChecked: 2,
        claimsSupported: 2,
        claimsRemoved: 0,
      },
    });
    await env.stable();
    const card = env.el.querySelector('app-answer-card')!.textContent!;
    expect(card).toContain('Verification: supported');
    expect(card).toContain('2 of 2 statements supported');
    expect(card).toContain('1 retry');
  });

  it('says why a follow-up rewrite was rejected in the lab', async () => {
    const env = await setup('1');
    env.api.listResult.next([doc()]);
    await env.stable();
    const lab = env.el.querySelector('details.lab') as HTMLDetailsElement;
    lab.open = true;
    lab.dispatchEvent(new Event('toggle'));
    await env.stable();
    await askOne(env);
    env.api.askResult.next({
      ...ANSWER,
      verification: {
        status: 'supported',
        reason: null,
        missingTerms: [],
        retries: 0,
        claimsChecked: 1,
        claimsSupported: 1,
        claimsRemoved: 0,
      },
      trace: {
        originalQuestion: 'What about E-521?',
        rewrite: {
          decision: 'rejected',
          rewritten: null,
          rejectedFor: 'dropped_terms',
          newTerms: [],
          droppedTerms: ['E-521'],
        },
        attempts: [],
        timingsMs: {},
        orchestrator: 'graph',
        steps: [
          { node: 'prepare', ms: 1 },
          { node: 'generate', ms: 900 },
          { node: 'verify', ms: 80 },
          { node: 'generate', ms: 850 },
          { node: 'verify', ms: 70 },
          { node: 'respond', ms: 1 },
        ],
      },
    });
    await env.stable();
    const card = env.el.querySelector('app-answer-card')!.textContent!;
    expect(card).toContain('rewrite rejected (would lose “E-521”)');
    expect(card).toContain('Workflow: prepare → generate → verify → generate → verify → respond');
  });
});
