import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Trace } from '../../models/trace.model';
import {
  ANSWER_GRAPH,
  ASK_ABSTAIN,
  ASK_EMBEDDING_ERROR,
  ASK_RERANK_FALLBACK,
  ASK_RETRY,
  ASK_RETRY_THEN_ABSTAIN,
  ASK_SUPPORTED,
  EXPLAIN_LLM_DOWN,
  EXPLAIN_RETRY,
  QUIZ,
  SEARCH,
} from './testing/trace-fixtures';
import { fmtMs } from './format';
import { MODE_KEY, UnderTheHoodPage } from './under-the-hood-page';
import { TRACE_PREF_KEY, TraceRegistry } from '../../services/trace-registry';

describe('UnderTheHoodPage', () => {
  let http: HttpTestingController;

  // In-memory storage, so tests don't depend on the test environment's.
  beforeEach(() => {
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
      clear: () => store.clear(),
    });
    sessionStorage.clear();
  });
  afterEach(() => {
    http?.verify();
    vi.unstubAllGlobals();
  });

  async function open(traceId?: string) {
    TestBed.configureTestingModule({
      imports: [UnderTheHoodPage],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    const fixture = TestBed.createComponent(UnderTheHoodPage);
    fixture.componentRef.setInput('trace', traceId);
    await fixture.whenStable();
    return { fixture, el: fixture.nativeElement as HTMLElement };
  }

  async function show(trace: Trace, { graph = true } = {}) {
    const page = await open(trace.traceId);
    http.expectOne(`/api/traces/${trace.traceId}`).flush(trace);
    await page.fixture.whenStable();
    if (graph) http.expectOne('/api/workflows/answer-graph').flush(ANSWER_GRAPH);
    else http.expectNone('/api/workflows/answer-graph');
    await page.fixture.whenStable();
    page.fixture.detectChanges();
    return page;
  }

  const text = (el: HTMLElement) => el.textContent?.replace(/\s+/g, ' ') ?? '';
  const button = (el: HTMLElement, label: string) =>
    [...el.querySelectorAll('button')].find((b) => b.textContent?.trim() === label)!;
  const ranNodes = (el: HTMLElement) =>
    [...el.querySelectorAll('g.node.ran')].map((g) => g.getAttribute('aria-label'));

  it('without a trace, lists this tab’s recent traces and the recording switch', async () => {
    sessionStorage.setItem(
      'explainify.traces.recent',
      JSON.stringify([{ id: ASK_SUPPORTED.traceId, operation: 'ask', at: Date.now(), ok: true }]),
    );
    const { el } = await open();
    expect(text(el)).toContain('Document answer');
    const link = el.querySelector<HTMLAnchorElement>('.recent a')!;
    expect(link.getAttribute('href')).toContain(`trace=${ASK_SUPPORTED.traceId}`);
    expect(el.querySelector<HTMLInputElement>('.switch input')!.checked).toBe(false);
    http.expectNone(() => true);
  });

  it('starts with recording off and records only after the learner switches it on', async () => {
    const { fixture, el } = await open();
    const toggle = el.querySelector<HTMLInputElement>('.switch input')!;
    expect(toggle.checked).toBe(false);
    expect(TestBed.inject(TraceRegistry).enabled()).toBe(false);
    expect(text(el)).toContain('Recording is off, so nothing is traced');
    expect(text(el)).toContain('Off by default');

    toggle.click();
    await fixture.whenStable();
    expect(TestBed.inject(TraceRegistry).enabled()).toBe(true);
    expect(localStorage.getItem(TRACE_PREF_KEY)).toBe('on');
    expect(text(el)).not.toContain('Recording is off');

    toggle.click();
    await fixture.whenStable();
    expect(TestBed.inject(TraceRegistry).enabled()).toBe(false);
    expect(localStorage.getItem(TRACE_PREF_KEY)).toBe('off');
    http.expectNone(() => true);
  });

  it('does not call the API for an id that cannot be a trace id', async () => {
    const { el } = await open('../../etc/passwd');
    expect(text(el)).toContain('This trace isn’t available');
    http.expectNone(() => true);
  });

  it('explains expired or foreign traces', async () => {
    const { fixture, el } = await open('a'.repeat(32));
    http
      .expectOne(`/api/traces/${'a'.repeat(32)}`)
      .flush({ error: { code: 'trace_not_found', message: 'gone' } }, { status: 404, statusText: 'Not Found' });
    await fixture.whenStable();
    expect(text(el)).toContain('Traces last 30 minutes');
  });

  it('draws the workflow with exactly the steps that ran highlighted', async () => {
    const { el } = await show(ASK_SUPPORTED);
    expect(ranNodes(el).sort()).toEqual(
      ['Prepare: ran', 'Follow-up?: ran', 'Search: ran', 'Pick passages: ran', 'Coverage: ran',
        'Write answer: ran', 'Check answer: ran', 'Reply: ran'].sort(),
    );
    // Every node of the compiled graph is drawn, run or not.
    expect(el.querySelectorAll('g.node').length).toBe(ANSWER_GRAPH.nodes.length - 2);
    const idle = [...el.querySelectorAll('g.node:not(.ran)')].map((g) => g.getAttribute('aria-label'));
    expect(idle).toEqual(expect.arrayContaining(['Don’t know: did not run', 'Rewrite: did not run', 'Memory: did not run']));
  });

  it('shows a retry as a node that ran twice and a second attempt that was written again', async () => {
    const { el } = await show(ASK_RETRY);
    expect(ranNodes(el)).toEqual(expect.arrayContaining(['Write answer: ran 2 times', 'Check answer: ran 2 times']));
    expect(text(el.querySelector('.summary')!)).toMatch(/Answer\s*Answered \(supported\)/);
    const attempts = [...el.querySelectorAll('app-attempts-panel article.attempt')];
    expect(attempts.length).toBe(2);
    expect(text(attempts[0] as HTMLElement)).toContain('not backed by the passages');
    expect(text(attempts[0] as HTMLElement)).toContain('Not good enough, so the answer was written again.');
    expect(text(attempts[1] as HTMLElement)).toContain('Attempt 2 — written again');
    expect(text(attempts[1] as HTMLElement)).toContain('which 1 sentence(s) failed the check before');
    expect(text(attempts[1] as HTMLElement)).toContain('Good enough: on to the reply.');
    // The real threshold, from the trace.
    expect(text(attempts[0] as HTMLElement)).toContain('needs ≥ 0.88');
  });

  it('explains an abstention after a failed retry', async () => {
    const { el } = await show(ASK_RETRY_THEN_ABSTAIN);
    const panel = text(el.querySelector('app-attempts-panel')!);
    expect(panel).toContain('Explainify decided not to answer.');
    expect(panel).toContain('couldn’t be backed by the passages, even after a second try');
    expect(panel).toContain('The AI had written 2 answer(s) before this decision.');
    // The HTTP request succeeded, but the answer was declined: the summary says both.
    expect(text(el.querySelector('.summary')!)).toMatch(/Request\s*Succeeded/);
    expect(text(el.querySelector('.summary')!)).toMatch(/Answer\s*Declined to answer/);
    expect(el.querySelectorAll('article.attempt.failed').length).toBe(1);
  });

  it('explains an abstention that never called the model, and shows no model section', async () => {
    const { el } = await show(ASK_ABSTAIN);
    const panel = text(el.querySelector('app-attempts-panel')!);
    expect(panel).toContain('The AI model was never asked');
    expect(el.querySelectorAll('app-attempts-panel article.attempt').length).toBe(0);
    expect(text(el)).not.toContain('Models: loading vs. working');
    expect(text(el)).toMatch(/AI model calls\s*0/);
  });

  it('shows dense and BM25 retrieval as parallel lanes with the measured overlap', async () => {
    const { el } = await show(ASK_SUPPORTED);
    const lanes = [...el.querySelectorAll('app-retrieval-branches .lane-name')].map((n) => n.textContent?.trim());
    expect(lanes).toEqual(['Question → numbers', 'Search by meaning', 'Search by keywords', 'Combine both', 'Re-read carefully']);
    expect(text(el.querySelector('app-retrieval-branches')!)).toContain('two ways at the same time');
    expect(text(el.querySelector('app-retrieval-branches')!)).toMatch(/running at the same time for [\d.]+ ms/);
    // The recorded scores, never passages.
    const dense = ASK_SUPPORTED.spans.find((s) => s.name === 'retrieval.dense')!;
    expect(text(el)).toContain(`chunk ${(dense.meta['chunk_ids'] as number[])[0]}`);
  });

  it('says when the reranker fell back', async () => {
    const { el } = await show(ASK_RERANK_FALLBACK);
    expect(text(el)).toContain('re-reading model wasn’t available');
    expect(el.querySelector('.lane.error .lane-name')?.textContent?.trim()).toBe('Re-read carefully');
  });

  it('shows where a failed request stopped', async () => {
    const { el } = await show(ASK_EMBEDDING_ERROR);
    expect(text(el)).toContain('Failed · The model that turns text into numbers wasn’t available.');
    expect(el.querySelector('g.node.failed')?.getAttribute('aria-label')).toBe('Search: failed here');
    expect(text(el)).toContain('(stopped: retrieve failed)');
  });

  it('has no workflow or retrieval for an explanation, and shows its LLM retry', async () => {
    const { el } = await show(EXPLAIN_RETRY, { graph: false });
    expect(el.querySelector('app-workflow-graph')).toBeNull();
    expect(el.querySelector('app-retrieval-branches')).toBeNull();
    const retries = text(el.querySelector('.llm-retries')!);
    expect(retries).toContain('Try 1: The AI’s reply didn’t have the required shape.');
    expect(retries).toContain('Try 2: usable reply');
  });

  it('shows Ollama’s own load / prompt / generation timings', async () => {
    const { el } = await show(QUIZ, { graph: false });
    const inference = QUIZ.spans.find((s) => s.name === 'llm.inference')!;
    const models = text(el.querySelector('[aria-labelledby="h-models"]')!);
    expect(models).toContain('Loading the model');
    expect(models).toContain('Writing the reply');
    expect(models).toContain(`Writing the reply: ${fmtMs(inference.meta['eval_ms'] as number)}`);
    // The fake Ollama reports no load or total time: shown as not reported, never as 0.
    expect(inference.meta['load_ms']).toBeNull();
    expect(models).toContain('Loading the model: not reported');
  });

  it('shows an LLM outage without inventing timings', async () => {
    const { el } = await show(EXPLAIN_LLM_DOWN, { graph: false });
    expect(text(el)).toContain('This call failed before Ollama reported its timings.');
    expect(text(el)).toContain('Failed · The local AI (Ollama) couldn’t be reached.');
  });

  it('draws one retrieval panel per mode of a search', async () => {
    const { el } = await show(SEARCH, { graph: false });
    expect(el.querySelectorAll('app-retrieval-branches').length).toBe(2);
    expect(el.querySelector('app-attempts-panel')).toBeNull();
  });

  it('switches between beginner and technical explanations, and remembers the choice', async () => {
    const { fixture, el } = await show(ASK_SUPPORTED);
    expect(text(el.querySelector('app-execution-timeline')!)).toContain('Searching the document');
    button(el, 'Technical').click();
    fixture.detectChanges();
    const timeline = text(el.querySelector('app-execution-timeline')!);
    expect(timeline).toContain('graph.retrieve');
    expect(localStorage.getItem(MODE_KEY)).toBe('technical');
    expect(text(el)).toContain('dense (pgvector cosine)');
  });

  it('expands a stage to show what it recorded, and its code reference in technical mode', async () => {
    const { fixture, el } = await show(ASK_SUPPORTED);
    button(el, 'Technical').click();
    fixture.detectChanges();
    button(el, 'Expand all').click();
    fixture.detectChanges();
    const name = [...el.querySelectorAll<HTMLButtonElement>('app-execution-timeline .name')].find((b) =>
      b.textContent?.includes('llm.inference'),
    )!;
    name.click();
    fixture.detectChanges();
    const details = text(el.querySelector('app-execution-timeline .details')!);
    expect(details).toContain('prompt_tokens');
    expect(details).toContain('app.services.llm_service');
  });

  it('collapses and expands sub-stages', async () => {
    const { fixture, el } = await show(ASK_SUPPORTED);
    const rows = () => el.querySelectorAll('app-execution-timeline li').length;
    const before = rows();
    button(el, 'Collapse all').click();
    fixture.detectChanges();
    expect(rows()).toBe(1);
    button(el, 'Expand all').click();
    fixture.detectChanges();
    const routes = ASK_SUPPORTED.spans.filter((s) => s.name === 'graph.route').length;
    expect(rows()).toBe(ASK_SUPPORTED.spans.length - routes);
    expect(rows()).toBeGreaterThan(before);
  });

  it('renders nothing that is not in the trace: no question, answer or passage text', async () => {
    for (const trace of [ASK_SUPPORTED, ASK_RETRY]) {
      TestBed.resetTestingModule();
      const { el } = await show(trace);
      const page = text(el).toLowerCase();
      for (const word of ['bacteria', 'antibiotic', 'invisible', 'mutation']) expect(page).not.toContain(word);
    }
  });

  it('replays the request’s own journey, with only the stages that ran', async () => {
    const { el } = await show(ASK_RETRY);
    const card = el.querySelector('section[aria-labelledby="h-journey"]')!;
    expect(card).not.toBeNull();
    const stations = card.querySelectorAll('.station');
    // One station per real execution, including the second generation and check.
    expect(card.querySelectorAll('.tag.again')).toHaveLength(2);
    expect(stations.length).toBeGreaterThan(0);
    expect(text(card as HTMLElement)).not.toContain('Don’t know');
    expect(card.querySelector('app-provenance')?.textContent).toContain('Ran for you');
    expect(text(card as HTMLElement)).toContain('from this request’s trace');
  });

  it('replays a saved copy from this tab when the server no longer has the trace', async () => {
    sessionStorage.setItem('explainify.traces.saved', JSON.stringify([QUIZ]));
    const { fixture, el } = await open(QUIZ.traceId);
    http
      .expectOne(`/api/traces/${QUIZ.traceId}`)
      .flush({ error: { code: 'trace_not_found', message: 'gone' } }, { status: 404, statusText: 'Not Found' });
    await fixture.whenStable();
    http.expectNone('/api/workflows/answer-graph');
    const card = el.querySelector('section[aria-labelledby="h-journey"]') as HTMLElement;
    expect(card).not.toBeNull();
    expect(text(card)).toContain('saved copy in this tab');
  });

  it('recent traces open their journey', async () => {
    sessionStorage.setItem(
      'explainify.traces.recent',
      JSON.stringify([{ id: QUIZ.traceId, operation: 'quiz', at: Date.now(), ok: true }]),
    );
    const { el } = await open();
    expect(el.querySelector<HTMLAnchorElement>('.recent a')!.getAttribute('href')).toBe(
      `/under-the-hood/journey?trace=${QUIZ.traceId}`,
    );
  });
});
