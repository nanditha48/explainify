import { provideRouter } from '@angular/router';
import { TestBed } from '@angular/core/testing';
import { Trace } from '../../models/trace.model';
import { journey } from './journey';
import { JourneyView } from './journey-view';
import { PipelineCanvas } from './pipeline-canvas';
import { ExplainMode } from './stage-catalogue';
import { ASK_ABSTAIN, ASK_RETRY, ASK_RETRY_THEN_ABSTAIN, ASK_SUPPORTED, EXPLAIN_RETRY, QUIZ } from './testing/trace-fixtures';

async function renderCanvas(trace: Trace, mode: ExplainMode = 'beginner', browserMs: number | null = null) {
  TestBed.configureTestingModule({ imports: [PipelineCanvas] });
  const fixture = TestBed.createComponent(PipelineCanvas);
  fixture.componentRef.setInput('journey', journey(trace, browserMs === null ? null : { totalMs: browserMs }));
  fixture.componentRef.setInput('mode', mode);
  fixture.componentRef.setInput('autoplay', false);
  await fixture.whenStable();
  return { fixture, el: fixture.nativeElement as HTMLElement };
}

const stationNames = (el: HTMLElement) =>
  [...el.querySelectorAll('.station .name')].map((n) => n.textContent!.trim());

describe('PipelineCanvas', () => {
  it('draws one station per stage that ran, and nothing else', async () => {
    const { el } = await renderCanvas(EXPLAIN_RETRY, 'technical');
    expect(stationNames(el)).toEqual(journey(EXPLAIN_RETRY).stations.map((s) => s.name));
    expect(el.textContent).not.toMatch(/retrieval|rerank|verify/i);
  });

  it('puts stages that overlapped side by side, marked as running at the same time', async () => {
    const { el } = await renderCanvas(ASK_SUPPORTED, 'technical');
    const parallel = [...el.querySelectorAll('.step.parallel')];
    expect(parallel).toHaveLength(1);
    expect([...parallel[0].querySelectorAll('.name')].map((n) => n.textContent!.trim())).toEqual([
      'retrieval.dense',
      'retrieval.bm25',
    ]);
    expect(parallel[0].textContent).toContain('concurrent');
  });

  it('shows a retry as a second generation, with the decision that caused it', async () => {
    const { el } = await renderCanvas(ASK_RETRY);
    // Generation and verification both ran a second time.
    const again = [...el.querySelectorAll('.tag.again')].map((t) => t.closest('.station')!.getAttribute('aria-label'));
    expect(again).toHaveLength(2);
    expect(again.every((a) => a!.includes('2nd time'))).toBe(true);
    expect(el.querySelector('.decision.retry')?.textContent).toContain('written again');
    const clean = await (async () => {
      TestBed.resetTestingModule();
      return renderCanvas(ASK_SUPPORTED);
    })();
    expect(clean.el.querySelector('.decision.retry')).toBeNull();
    expect(clean.el.querySelector('.tag.again')).toBeNull();
  });

  it('marks unusable model replies as extra tries only when they happened', async () => {
    const { el } = await renderCanvas(EXPLAIN_RETRY);
    expect(el.querySelector('.tag.tries')?.textContent).toContain('2 tries');
    TestBed.resetTestingModule();
    const quiz = await renderCanvas(QUIZ);
    expect(quiz.el.querySelector('.tag.tries')).toBeNull();
  });

  it('labels the decision to decline when the workflow abstained', async () => {
    const { el } = await renderCanvas(ASK_ABSTAIN);
    expect(el.textContent).toContain('Decided not to answer');
  });

  it('says it once: the route out of the abstain step is not a second decision', async () => {
    // As in a live run with memory on, a station (memory.turn.save) follows the abstain step, so the
    // abstain → next route lands on a step too. Derived from the fixture: the fake models' export
    // has no conversation memory.
    const withSave = (t: Trace): Trace => {
      const last = t.spans.reduce((a, b) => (b.endMs > a.endMs ? b : a));
      const root = t.spans.find((x) => x.parentId === null)!;
      const save = { ...last, id: 'save0000', parentId: root.id, name: 'memory.turn.save',
        startMs: last.endMs + 0.1, endMs: last.endMs + 0.5, durationMs: 0.4, meta: {}, codeRef: null };
      return { ...t, spans: [...t.spans, save] };
    };
    for (const trace of [withSave(ASK_ABSTAIN), withSave(ASK_RETRY_THEN_ABSTAIN)]) {
      TestBed.resetTestingModule();
      const { el } = await renderCanvas(trace);
      const lines = [...el.querySelectorAll('p.decision')].map((p) => p.textContent!.trim());
      expect(lines.filter((l) => l.startsWith('Decided not to answer'))).toHaveLength(1);
    }
  });

  it('uses plain words in Beginner mode and span names in Technical mode', async () => {
    const { fixture, el } = await renderCanvas(QUIZ, 'beginner');
    expect(stationNames(el)).not.toContain('llm.generate_structured');
    fixture.componentRef.setInput('mode', 'technical');
    await fixture.whenStable();
    expect(stationNames(el)).toContain('llm.generate_structured');
  });

  it('adds the browser’s own stations, and the time outside the server, when measured', async () => {
    const { el } = await renderCanvas(QUIZ, 'beginner', QUIZ.durationMs + 120);
    expect(stationNames(el)[0]).toBe('Your browser sends the request');
    expect(stationNames(el).at(-1)).toBe('The answer arrives');
    expect(el.querySelector('.outside')?.textContent).toContain('120 ms');
  });

  it('without playing, shows the finished journey and lets you step through it', async () => {
    const { fixture, el } = await renderCanvas(QUIZ);
    expect(el.querySelectorAll('.station.done')).toHaveLength(journey(QUIZ).stations.length);
    const prev = el.querySelector<HTMLButtonElement>('[aria-label="Previous step"]')!;
    prev.click();
    await fixture.whenStable();
    const last = journey(QUIZ).steps.at(-1)!.stations.length;
    expect(el.querySelectorAll('.station.pending')).toHaveLength(last);
    el.querySelector<HTMLButtonElement>('[aria-label="Next step"]')!.click();
    await fixture.whenStable();
    expect(el.querySelectorAll('.station.done')).toHaveLength(journey(QUIZ).stations.length);
  });

  it('says it is a recording of this request', async () => {
    const { el } = await renderCanvas(QUIZ);
    expect(el.querySelector('app-provenance')?.textContent).toContain('Ran for you');
  });
});

describe('JourneyView', () => {
  async function renderView(trace: Trace, mode: ExplainMode) {
    TestBed.configureTestingModule({ imports: [JourneyView], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(JourneyView);
    fixture.componentRef.setInput('journey', journey(trace));
    fixture.componentRef.setInput('mode', mode);
    fixture.componentRef.setInput('autoplay', false);
    await fixture.whenStable();
    return { fixture, el: fixture.nativeElement as HTMLElement };
  }
  const pick = async (fixture: { whenStable(): Promise<unknown> }, el: HTMLElement, name: string) => {
    [...el.querySelectorAll<HTMLButtonElement>('.station')].find((b) => b.textContent?.includes(name))!.click();
    await fixture.whenStable();
  };

  it('opens a station’s details with values from its own spans', async () => {
    const { fixture, el } = await renderView(EXPLAIN_RETRY, 'beginner');
    expect(el.querySelector('app-station-panel')?.textContent).toContain('Select a stage');
    await pick(fixture, el, 'tries');
    const panel = el.querySelector('app-station-panel')!.textContent!;
    expect(panel).toContain('asked 2 times');
    expect(panel).toContain('1 reply was unusable');
  });

  it('in Technical mode lists the recorded meta and the code reference', async () => {
    const { fixture, el } = await renderView(ASK_SUPPORTED, 'technical');
    await pick(fixture, el, 'retrieval.rerank');
    const rerank = ASK_SUPPORTED.spans.find((s) => s.name === 'retrieval.rerank')!;
    const panel = el.querySelector('app-station-panel')!;
    expect(panel.textContent).toContain(rerank.codeRef!);
    const keys = [...panel.querySelectorAll('.meta th')].map((t) => t.textContent!.trim());
    expect(keys).toEqual(Object.keys(rerank.meta));
  });

  // Milestone 5: a station links to the catalogued code its span names, and only to that.
  const settle = async (fixture: { whenStable(): Promise<unknown> }) => {
    for (let i = 0; i < 4; i++) {
      await new Promise((r) => setTimeout(r));
      await fixture.whenStable();
    }
  };

  it('links a station to the walkthrough of the code its trace span names', async () => {
    const { fixture, el } = await renderView(ASK_SUPPORTED, 'beginner');
    await settle(fixture);
    await pick(fixture, el, 'Re-read');
    const link = el.querySelector<HTMLAnchorElement>('app-station-panel .code-link a');
    expect(link?.getAttribute('href')).toBe('/under-the-hood/code/rerank.score');
  });

  it('says there is no walkthrough yet when the span’s code isn’t catalogued', async () => {
    const { fixture, el } = await renderView(ASK_SUPPORTED, 'technical');
    await settle(fixture);
    await pick(fixture, el, 'request.validation');
    const panel = el.querySelector('app-station-panel')!;
    expect(panel.querySelector('.code-link a')).toBeNull();
    expect(panel.textContent).toContain('No code walkthrough for this stage yet.');
  });
});
