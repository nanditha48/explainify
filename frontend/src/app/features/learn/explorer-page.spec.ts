import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { Trace } from '../../models/trace.model';
import { TRACE_PREF_KEY, TraceRegistry } from '../../services/trace-registry';
import { ASK_SUPPORTED, EXPLAIN_RETRY } from '../under-the-hood/testing/trace-fixtures';
import { componentRun, executedEdges } from './catalogue';
import { SystemMap } from './catalogue.model';
import { loadSystemMap } from './content';
import { ExplorerPage } from './explorer-page';

describe('ExplorerPage', () => {
  let http: HttpTestingController;
  let map: SystemMap;

  beforeAll(async () => {
    map = await loadSystemMap();
  });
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

  async function settle(fixture: ComponentFixture<unknown>) {
    for (let i = 0; i < 4; i++) {
      await new Promise((r) => setTimeout(r));
      await fixture.whenStable();
    }
  }

  async function open(inputs: { component?: string; overlay?: string } = {}, before?: () => void) {
    TestBed.configureTestingModule({
      imports: [ExplorerPage],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    before?.();
    const fixture = TestBed.createComponent(ExplorerPage);
    fixture.componentRef.setInput('component', inputs.component);
    fixture.componentRef.setInput('overlay', inputs.overlay);
    await settle(fixture);
    return { fixture, el: fixture.nativeElement as HTMLElement };
  }

  async function overlay(trace: Trace, component?: string) {
    const page = await open({ overlay: trace.traceId, component });
    http.expectOne(`/api/traces/${trace.traceId}`).flush(trace);
    await settle(page.fixture);
    return page;
  }

  const stateOf = (el: HTMLElement, id: string) =>
    el.querySelector<SVGGElement>(`g.node[data-component="${id}"]`)!.dataset['state'];
  const nodes = (el: HTMLElement) => [...el.querySelectorAll<SVGGElement>('g.node[data-component]')];
  const edges = (el: HTMLElement) => [...el.querySelectorAll<SVGPathElement>('path.edge[data-edge]')];

  it('draws every component as a node and every code-backed link as an edge, with no run state and no trace request', async () => {
    const { el } = await open();
    expect(nodes(el).map((c) => c.dataset['component']).sort()).toEqual(map.components.map((c) => c.id).sort());
    const expectedEdges = map.components.flatMap((c) => c.dependsOn.map((d) => `${c.id}>${d.to}`)).sort();
    expect(edges(el).map((e) => e.dataset['edge']).sort()).toEqual(expectedEdges);
    expect(nodes(el).every((c) => !c.dataset['state'])).toBe(true);
    expect(edges(el).every((e) => !e.dataset['state'])).toBe(true);
    expect(el.querySelector('.flow')).toBeNull();
    http.expectNone(() => true);
    expect(el.querySelector('.map-note app-provenance')!.textContent).toContain('In the code');
  });

  it('says recording is off, rather than showing a run, when this tab has no requests', async () => {
    const { fixture, el } = await open();
    const radios = [...el.querySelectorAll<HTMLButtonElement>('app-view-picker [role="radio"]')];
    expect(radios.map((r) => r.getAttribute('aria-checked'))).toEqual(['true', 'false']);
    expect(el.querySelector('app-view-picker')!.textContent).toContain('Every part that exists');
    radios[1].click();
    await settle(fixture);
    expect(el.querySelector('app-view-picker')!.textContent).toContain('Recording is off');
    expect(el.querySelector('[role="listbox"], select')).toBeNull();
    http.expectNone(() => true);
  });

  it('does not dim or spotlight anything until the learner uses the walkthrough', async () => {
    const { fixture, el } = await open();
    expect(el.querySelectorAll('g.node.dim, g.node.focus').length).toBe(0);
    el.querySelector<HTMLButtonElement>('.dots li:nth-child(5) button')!.click();
    await settle(fixture);
    const tour = map.tours.find((t) => t.id === 'general')!;
    const lit = [...el.querySelectorAll<SVGGElement>('g.node.focus')].map((n) => n.dataset['component']).sort();
    expect(lit).toEqual([...tour.steps[4].components].sort());
    // Earlier steps stay half-lit; everything else is dimmed.
    const trail = new Set(tour.steps.slice(0, 4).flatMap((s) => s.components).filter((id) => !lit.includes(id)));
    const half = [...el.querySelectorAll<SVGGElement>('g.node.trail')].map((n) => n.dataset['component']).sort();
    expect(half).toEqual([...trail].sort());
    expect(el.querySelectorAll('g.node.dim').length).toBe(map.components.length - lit.length - trail.size);
  });

  it('lights exactly the components whose spans are in the overlaid trace', async () => {
    const { el } = await overlay(ASK_SUPPORTED);
    const names = new Set(ASK_SUPPORTED.spans.map((s) => s.name));
    for (const node of nodes(el)) {
      const c = map.components.find((x) => x.id === node.dataset['component'])!;
      const expected = !c.spanNames.length ? 'not_traced' : c.spanNames.some((n) => names.has(n)) ? 'ran' : 'not_run';
      expect(node.dataset['state'], c.id).toBe(expected);
      expect(node.classList.contains('state-ran')).toBe(expected === 'ran');
    }
    expect(stateOf(el, 'reranker')).toBe('ran');
    expect(stateOf(el, 'explanation-service')).toBe('not_run');
    expect(stateOf(el, 'pgvector')).toBe('not_traced');
    expect(el.querySelector('.status app-provenance')!.textContent).toContain('Ran for you');
    expect(el.querySelector('.unmatched')).toBeNull();
    expect(el.querySelector('.legend')!.textContent).toContain('Both ran, call not recorded');
  });

  it('marks an edge as a recorded call only when the trace nests the target inside the source', async () => {
    const { el } = await overlay(ASK_SUPPORTED);
    const traced = executedEdges(map, ASK_SUPPORTED);
    const runs = new Map(map.components.map((c) => [c.id, componentRun(c, ASK_SUPPORTED).state]));
    for (const e of edges(el)) {
      const key = e.dataset['edge']!;
      const [a, b] = key.split('>');
      const expected = traced.has(key) ? 'traced' : runs.get(a) === 'ran' && runs.get(b) === 'ran' ? 'both' : 'idle';
      expect(e.dataset['state'], key).toBe(expected);
    }
    expect(el.querySelector('[data-edge="retrieval-service>reranker"]')!.getAttribute('data-state')).toBe('traced');
    expect(el.querySelector('[data-edge="hybrid-rrf>bm25"]')!.getAttribute('data-state')).toBe('both');
    expect(el.querySelector('[data-edge="fastapi>learner-preferences"]')!.getAttribute('data-state')).toBe('idle');
    expect(el.querySelectorAll('.flow').length).toBe(traced.size);
  });

  it('lights different components for a different request', async () => {
    const { el } = await overlay(EXPLAIN_RETRY);
    expect(stateOf(el, 'explanation-service')).toBe('ran');
    expect(stateOf(el, 'dense-retrieval')).toBe('not_run');
    expect(stateOf(el, 'rag-answering')).toBe('not_run');
    expect(stateOf(el, 'verification')).toBe('not_run');
  });

  it('lists spans no component records instead of placing them on the map', async () => {
    const trace: Trace = {
      ...EXPLAIN_RETRY,
      spans: [...EXPLAIN_RETRY.spans, { ...EXPLAIN_RETRY.spans[1], id: 'x1', name: 'future.step', codeRef: null }],
    };
    const { el } = await overlay(trace);
    const box = el.querySelector('.unmatched')!;
    expect(box.textContent).toContain('future.step');
    const ran = nodes(el).filter((c) => c.dataset['state'] === 'ran').map((c) => c.dataset['component']);
    const original = new Set(EXPLAIN_RETRY.spans.map((s) => s.name));
    const expected = map.components.filter((c) => c.spanNames.some((n) => original.has(n))).map((c) => c.id);
    expect(ran.sort()).toEqual(expected.sort());
  });

  it('says when the overlaid trace is no longer available, and lights nothing', async () => {
    const page = await open({ overlay: 'f'.repeat(32) });
    http
      .expectOne(`/api/traces/${'f'.repeat(32)}`)
      .flush({ error: { code: 'trace_not_found', message: 'gone' } }, { status: 404, statusText: 'Not Found' });
    await settle(page.fixture);
    expect(page.el.querySelector('.status [role="alert"]')!.textContent).toContain('isn’t available');
    expect(nodes(page.el).every((c) => !c.dataset['state'])).toBe(true);
  });

  it('never asks for a trace whose id is malformed', async () => {
    const { el } = await open({ overlay: '../../etc/passwd' });
    http.expectNone(() => true);
    expect(el.querySelector('.status [role="alert"]')!.textContent).toContain('isn’t available');
  });

  it('offers this tab’s recorded requests to lay over the map', async () => {
    const { fixture, el } = await open({}, () => {
      TestBed.inject(TraceRegistry).record({}, ASK_SUPPORTED.traceId, 'ask', true);
    });
    expect(el.querySelector('app-explorer-page select, select')).toBeNull();
    el.querySelectorAll<HTMLButtonElement>('app-view-picker [role="radio"]')[1].click();
    await settle(fixture);
    const options = [...el.querySelectorAll<HTMLElement>('app-view-picker [role="option"]')];
    expect(options.map((o) => o.id)).toEqual([`vp-${ASK_SUPPORTED.traceId}`]);
    expect(options[0].textContent).toContain('Ready to show.');
    // Choosing it lays that recording over the map, through the URL like any other link.
    const router = TestBed.inject(Router);
    const nav = vi.spyOn(router, 'navigate').mockResolvedValue(true);
    options[0].click();
    expect(nav).toHaveBeenCalledWith([], { queryParams: { overlay: ASK_SUPPORTED.traceId }, queryParamsHandling: 'merge' });
    http.expectNone(() => true);
  });

  it('opens a selected component in the side panel and highlights its connections', async () => {
    const { el } = await open({ component: 'hybrid-rrf' });
    const panel = el.querySelector('app-node-panel')!;
    const c = map.components.find((x) => x.id === 'hybrid-rrf')!;
    expect(panel.querySelector('h2')!.textContent).toContain(c.learn.friendly);
    expect(panel.querySelector('.tech')!.textContent).toContain(c.name);
    expect(el.querySelector('g.node[data-component="hybrid-rrf"]')!.classList.contains('selected')).toBe(true);
    const neighbours = new Set<string>();
    for (const x of map.components) for (const d of x.dependsOn) {
      if (x.id === 'hybrid-rrf') neighbours.add(d.to);
      if (d.to === 'hybrid-rrf') neighbours.add(x.id);
    }
    for (const n of nodes(el)) {
      const id = n.dataset['component']!;
      if (id === 'hybrid-rrf') continue;
      expect(n.classList.contains('related'), id).toBe(neighbours.has(id));
      expect(n.classList.contains('dim'), id).toBe(!neighbours.has(id));
    }
    for (const e of edges(el)) {
      const [a, b] = e.dataset['edge']!.split('>');
      expect(e.classList.contains('related'), e.dataset['edge']).toBe(a === 'hybrid-rrf' || b === 'hybrid-rrf');
    }
    // Selection is not a run state.
    expect(stateOf(el, 'bm25')).toBeUndefined();
    expect(panel.querySelector('.run')).toBeNull();
  });

  it('says how a selected component took part in the overlaid request', async () => {
    const { el } = await overlay(ASK_SUPPORTED, 'reranker');
    const run = el.querySelector('app-node-panel .run')!;
    expect(run.textContent).toContain('This part ran in your request');
    expect(run.textContent).toContain('Ran for you');
    // Beginners get a count of recorded steps, never a summed time (nested steps would be counted twice).
    const steps = componentRun(map.components.find((c) => c.id === 'reranker')!, ASK_SUPPORTED)
      .spans.reduce((n, s) => n + s.count, 0);
    expect(run.textContent).toContain(`${steps} recorded step`);
    expect(run.textContent).not.toMatch(/\d+(\.\d+)?\s?(ms|s)\b/);
  });

  it('says a selected untraced component can’t be shown as run or not', async () => {
    const { el } = await overlay(ASK_SUPPORTED, 'pgvector');
    expect(el.querySelector('app-node-panel .run')!.textContent).toContain('doesn’t record its steps');
  });

  it('says a selected component didn’t run when none of its spans is in the trace', async () => {
    const { el } = await overlay(ASK_SUPPORTED, 'explanation-service');
    expect(el.querySelector('app-node-panel .run')!.textContent).toContain('didn’t run in your request');
  });

  it('keeps the map, the panel and the walkthrough together in one workspace', async () => {
    const { el } = await open({ component: 'reranker' });
    const ws = el.querySelector('.workspace')!;
    expect(ws.classList.contains('with-panel')).toBe(true);
    expect(ws.querySelector('app-map-canvas')).not.toBeNull();
    expect(ws.querySelector('app-node-panel')).not.toBeNull();
    expect(ws.querySelector('.dock app-question-journey')).not.toBeNull();
    // The panel's levels use progressive disclosure, code last.
    expect([...ws.querySelectorAll('app-node-panel .levels button')].map((b) => b.textContent!.replace(/\d/, '').trim()))
      .toEqual(['What is it?', 'See it', 'How it works in Explainify', 'Explore the code']);
    // Secondary material is tucked away, closed by default.
    expect(el.querySelector<HTMLDetailsElement>('details.more')!.open).toBe(false);
  });

  it('shows a short how-to on the map only while nothing is selected or playing', async () => {
    const { fixture, el } = await open();
    expect(el.querySelector('.status .intro')!.textContent).toContain('Click a part to explore it');
    el.querySelector<HTMLButtonElement>('.dots li:nth-child(2) button')!.click();
    await settle(fixture);
    expect(el.querySelector('.status .intro')).toBeNull();
  });

  it('reports an unknown component instead of guessing', async () => {
    const { el } = await open({ component: 'flux-capacitor' });
    expect(el.textContent).toContain('There’s no part called “flux-capacitor”');
    expect(el.querySelector('app-node-panel')).toBeNull();
  });

  it('the recording picker returns to the architecture, clearing the overlay', async () => {
    const page = await overlay(ASK_SUPPORTED);
    const radios = [...page.el.querySelectorAll<HTMLButtonElement>('app-view-picker [role="radio"]')];
    expect(radios.map((r) => r.getAttribute('aria-checked'))).toEqual(['false', 'true']);
    const nav = vi.spyOn(TestBed.inject(Router), 'navigate').mockResolvedValue(true);
    radios[0].click();
    expect(nav).toHaveBeenCalledWith([], { queryParams: { overlay: null }, queryParamsHandling: 'merge' });
  });

  it('says whether the overlay came from the server or this tab’s saved copy', async () => {
    const { el } = await overlay(ASK_SUPPORTED);
    expect(el.querySelector('.status')!.textContent).toContain('from this request’s trace');
    expect(el.querySelector('.status')!.textContent).not.toContain('saved copy');
  });

  it('swaps friendly and technical names on the nodes with the explanation level', async () => {
    const { fixture, el } = await open();
    const label = () => el.querySelector('g.node[data-component="ollama"] .friendly')!.textContent!.trim();
    const c = map.components.find((x) => x.id === 'ollama')!;
    expect(label()).toBe(c.learn.friendly);
    [...el.querySelectorAll<HTMLButtonElement>('.mode button')].find((b) => b.textContent!.includes('Technical'))!.click();
    await settle(fixture);
    expect(label()).toBe(c.name);
  });

  it('lists all five learning paths with every concept, none planned for later, and links to the overview', async () => {
    const { el } = await open();
    const paths = el.querySelector('.paths')!;
    expect(map.paths.length).toBe(5);
    for (const p of map.paths) {
      expect(p.planned).toEqual([]);
      for (const k of p.concepts) expect(paths.querySelector(`a[href="/under-the-hood/concepts/${k}"]`)).not.toBeNull();
    }
    expect(paths.textContent).not.toContain('later milestone');
    expect(el.querySelector('a[href="/under-the-hood/concepts"]')).not.toBeNull();
  });

  it('keeps the recording preference as it is', async () => {
    await open();
    expect(localStorage.getItem(TRACE_PREF_KEY)).toBeNull();
    expect(TestBed.inject(TraceRegistry).enabled()).toBe(false);
  });
});
