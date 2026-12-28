import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Trace } from '../../../models/trace.model';
import { journey } from '../../under-the-hood/journey';
import {
  ANSWER_GRAPH, ASK_ABSTAIN, ASK_RETRY, ASK_SUPPORTED, EXPLAIN_RETRY,
} from '../../under-the-hood/testing/trace-fixtures';
import { componentRun } from '../catalogue';
import { SystemMap } from '../catalogue.model';
import { loadSystemMap } from '../content';
import { ICONS } from './icons';
import { NODE_H, NODE_W, POSITIONS, WORLD, placeAll } from './layout';
import { MapCanvas } from './map-canvas';
import { DEMOS, NodePanel } from './node-panel';
import { QuestionJourney, realSteps } from './question-journey';

let map: SystemMap;
beforeAll(async () => {
  map = await loadSystemMap();
});

async function settle(fixture: ComponentFixture<unknown>) {
  for (let i = 0; i < 6; i++) {
    await new Promise((r) => setTimeout(r));
    await fixture.whenStable();
  }
}

const textOf = (parts: [string, string][]) => parts.map((p) => p[1]).join('');

describe('map layout and icons', () => {
  it('places every component inside the world without overlaps', () => {
    for (const c of map.components) expect(POSITIONS[c.id], c.id).toBeDefined();
    const pos = placeAll(map.components.map((c) => c.id));
    const all = [...pos.entries()];
    for (const [id, p] of all) {
      expect(p.x - NODE_W / 2, id).toBeGreaterThanOrEqual(0);
      expect(p.x + NODE_W / 2, id).toBeLessThanOrEqual(WORLD.width);
      expect(p.y - NODE_H / 2, id).toBeGreaterThanOrEqual(0);
      expect(p.y + NODE_H / 2, id).toBeLessThanOrEqual(WORLD.height);
    }
    for (let i = 0; i < all.length; i++) {
      for (let j = i + 1; j < all.length; j++) {
        const [a, p] = all[i];
        const [b, q] = all[j];
        const apart = Math.abs(p.x - q.x) >= NODE_W || Math.abs(p.y - q.y) >= NODE_H;
        expect(apart, `${a} overlaps ${b}`).toBe(true);
      }
    }
  });

  it('places a component the layout doesn’t know yet instead of dropping it', () => {
    const pos = placeAll(['ollama', 'something-new']);
    expect(pos.get('something-new')).toBeDefined();
  });

  it('has an icon for every component’s icon keyword', () => {
    for (const c of map.components) expect(ICONS[c.learn.icon], c.id).toBeDefined();
  });

  it('only offers demonstrations for parts that exist', () => {
    const ids = new Set(map.components.map((c) => c.id));
    for (const id of Object.keys(DEMOS)) expect(ids.has(id), id).toBe(true);
  });
});

describe('MapCanvas', () => {
  function make(inputs: Partial<{ selectedId: string | null; mode: 'beginner' | 'technical' }> = {}) {
    TestBed.configureTestingModule({ imports: [MapCanvas] });
    const fixture = TestBed.createComponent(MapCanvas);
    fixture.componentRef.setInput('map', map);
    fixture.componentRef.setInput('selectedId', inputs.selectedId ?? null);
    fixture.componentRef.setInput('mode', inputs.mode ?? 'beginner');
    fixture.componentRef.setInput('runs', new Map());
    fixture.componentRef.setInput('edgeStates', null);
    fixture.componentRef.setInput('focus', null);
    fixture.detectChanges();
    const el = fixture.nativeElement as HTMLElement;
    const picked: (string | null)[] = [];
    fixture.componentInstance.select.subscribe((id) => picked.push(id));
    return { fixture, el, picked, canvas: fixture.componentInstance };
  }
  const viewBox = (el: HTMLElement) => el.querySelector('svg.world')!.getAttribute('viewBox')!.split(' ').map(Number);

  it('labels each node with its friendly name first, and the technical name in technical mode', () => {
    const { fixture, el } = make();
    const node = el.querySelector('g.node[data-component="ollama"]')!;
    const c = map.components.find((x) => x.id === 'ollama')!;
    expect(node.querySelector('.friendly')!.textContent!.trim()).toBe(c.learn.friendly);
    expect(node.querySelector('.tech')!.textContent!.trim()).toBe(c.name);
    expect(node.getAttribute('aria-label')).toBe(`${c.learn.friendly} (${c.name})`);
    fixture.componentRef.setInput('mode', 'technical');
    fixture.detectChanges();
    expect(node.querySelector('.friendly')!.textContent!.trim()).toBe(c.name);
  });

  it('marks parts not used to answer questions as experiments', () => {
    const { el } = make();
    for (const c of map.components) {
      const node = el.querySelector(`g.node[data-component="${c.id}"]`)!;
      expect(node.classList.contains('experiment'), c.id).toBe(!c.inProduction);
    }
  });

  it('selects a node by click and by keyboard, and deselects it on a second click or Escape', () => {
    const { fixture, el, picked } = make();
    const node = el.querySelector<SVGGElement>('g.node[data-component="reranker"]')!;
    node.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    node.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(picked).toEqual(['reranker', 'reranker']);
    fixture.componentRef.setInput('selectedId', 'reranker');
    fixture.detectChanges();
    expect(node.getAttribute('aria-pressed')).toBe('true');
    node.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    el.querySelector('.canvas')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(picked.slice(2)).toEqual([null, null]);
  });

  it('zooms in and out with the buttons and the keyboard, and resets to the whole map', () => {
    const { fixture, el } = make();
    const full = viewBox(el);
    el.querySelector<HTMLButtonElement>('button[aria-label="Zoom in"]')!.click();
    fixture.detectChanges();
    const zoomed = viewBox(el);
    expect(zoomed[2]).toBeCloseTo(full[2] * 0.8, 0);
    el.querySelector('.canvas')!.dispatchEvent(new KeyboardEvent('keydown', { key: '+', bubbles: true }));
    fixture.detectChanges();
    expect(viewBox(el)[2]).toBeLessThan(zoomed[2]);
    el.querySelector<HTMLButtonElement>('button[aria-label="Zoom out"]')!.click();
    fixture.detectChanges();
    el.querySelector<HTMLButtonElement>('button[aria-label="Reset the view"]')!.click();
    fixture.detectChanges();
    expect(viewBox(el)).toEqual(full);
  });

  it('pans with the arrow keys and never zooms in past a readable limit', () => {
    const { fixture, el } = make();
    const before = viewBox(el);
    el.querySelector('.canvas')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    fixture.detectChanges();
    const after = viewBox(el);
    expect(after[0]).toBeGreaterThan(before[0]);
    expect(after[1]).toBe(before[1]);
    for (let i = 0; i < 40; i++) el.querySelector<HTMLButtonElement>('button[aria-label="Zoom in"]')!.click();
    fixture.detectChanges();
    expect(viewBox(el)[2]).toBeGreaterThanOrEqual(400);
  });

  it('brings a chosen part into view', () => {
    const { fixture, el, canvas } = make();
    canvas.focusOn('verification');
    fixture.detectChanges();
    const [x, y, w, h] = viewBox(el);
    const p = POSITIONS['verification'];
    expect(p.x).toBeGreaterThan(x);
    expect(p.x).toBeLessThan(x + w);
    expect(p.y).toBeGreaterThan(y);
    expect(p.y).toBeLessThan(y + h);
  });

  it('spotlights the walkthrough’s parts and dims the rest, only while given a focus', () => {
    const { fixture, el } = make();
    fixture.componentRef.setInput('focus', new Set(['ollama', 'prompts']));
    fixture.detectChanges();
    const focused = [...el.querySelectorAll<SVGGElement>('g.node.focus')].map((n) => n.dataset['component']).sort();
    expect(focused).toEqual(['ollama', 'prompts']);
    expect(el.querySelectorAll('g.node.dim').length).toBe(map.components.length - 2);
    const edge = el.querySelector('[data-edge="explanation-service>ollama"]');
    expect(edge?.classList.contains('dim')).toBe(true);
    fixture.componentRef.setInput('focus', null);
    fixture.detectChanges();
    expect(el.querySelectorAll('g.node.dim, g.node.focus').length).toBe(0);
  });

  it('shows only the run states it is given, never inventing one', () => {
    const { fixture, el } = make();
    const runs = new Map(map.components.map((c) => [c.id, componentRun(c, EXPLAIN_RETRY)]));
    fixture.componentRef.setInput('runs', runs);
    fixture.detectChanges();
    for (const c of map.components) {
      const node = el.querySelector<SVGGElement>(`g.node[data-component="${c.id}"]`)!;
      expect(node.dataset['state'], c.id).toBe(runs.get(c.id)!.state);
      expect(!!node.querySelector('.badge'), c.id).toBe(runs.get(c.id)!.state === 'ran');
    }
  });
});

describe('QuestionJourney', () => {
  function make(trace: Trace | null = null) {
    TestBed.configureTestingModule({ imports: [QuestionJourney], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(QuestionJourney);
    fixture.componentRef.setInput('map', map);
    fixture.componentRef.setInput('trace', trace);
    const focus: Set<string>[] = [];
    fixture.componentInstance.focus.subscribe((f) => focus.push(f));
    fixture.detectChanges();
    return { fixture, el: fixture.nativeElement as HTMLElement, focus };
  }

  it('walks through the general tour as an illustration, without retrieval or verification', () => {
    const { el } = make();
    const tour = map.tours.find((t) => t.id === 'general')!;
    expect(el.querySelectorAll('.dots button').length).toBe(tour.steps.length);
    expect(el.querySelector('app-provenance')!.textContent).toContain('Illustration');
    const parts = new Set(tour.steps.flatMap((s) => s.components));
    for (const id of ['retrieval-service', 'dense-retrieval', 'bm25', 'reranker', 'verification', 'rag-answering']) {
      expect(parts.has(id), id).toBe(false);
    }
  });

  it('the document tour searches in parallel and checks the answer', () => {
    const tour = map.tours.find((t) => t.id === 'document')!;
    const parts = new Set(tour.steps.flatMap((s) => s.components));
    for (const id of ['retrieval-service', 'reranker', 'verification', 'ollama']) expect(parts.has(id), id).toBe(true);
    expect(tour.steps.some((s) => s.components.includes('dense-retrieval') && s.components.includes('bm25'))).toBe(true);
  });

  it('spotlights nothing until used, then the current step’s parts', async () => {
    const { fixture, el, focus } = make();
    await settle(fixture);
    expect(focus.at(-1)!.size).toBe(0);
    el.querySelector<HTMLButtonElement>('.dots li:nth-child(4) button')!.click();
    await settle(fixture);
    const tour = map.tours.find((t) => t.id === 'general')!;
    expect([...focus.at(-1)!].sort()).toEqual([...tour.steps[3].components].sort());
    expect(el.querySelector('.caption')!.textContent).toContain(textOf(tour.steps[3].say as [string, string][]));
  });

  it('offers your recorded request, with its provenance and a link to the full journey', async () => {
    const { fixture, el } = make(ASK_SUPPORTED);
    await settle(fixture);
    expect(el.querySelector('app-provenance')!.textContent).toContain('Ran for you');
    expect(el.querySelectorAll('.dots button').length).toBe(journey(ASK_SUPPORTED).steps.length);
    expect(el.querySelector('a.full')!.getAttribute('href')).toBe(`/under-the-hood/journey?trace=${ASK_SUPPORTED.traceId}`);
  });
});

describe('realSteps (the path a recorded request really took)', () => {
  const ranIds = (t: Trace) => new Set(map.components.filter((c) => componentRun(c, t).state === 'ran').map((c) => c.id));

  for (const [name, trace] of [['ASK_SUPPORTED', ASK_SUPPORTED], ['ASK_RETRY', ASK_RETRY], ['ASK_ABSTAIN', ASK_ABSTAIN], ['EXPLAIN_RETRY', EXPLAIN_RETRY]] as const) {
    it(`${name}: one step per journey step, each placed on parts that really ran`, () => {
      const steps = realSteps(map, trace, 'technical');
      const j = journey(trace);
      expect(steps.length).toBe(j.steps.length);
      const ran = ranIds(trace);
      steps.forEach((s, i) => {
        for (const id of s.components) expect(ran.has(id), `${name} step ${i}: ${id}`).toBe(true);
        // Every station of the step is placed (or listed as unmapped): nothing is dropped.
        for (const st of j.steps[i].stations) {
          const owner = Object.hasOwn(map.spanIndex, st.name) ? map.spanIndex[st.name] : null;
          if (owner) expect(s.components, st.name).toContain(owner);
          else expect(s.unmapped, st.name).toContain(st.name);
        }
      });
    });
  }

  it('shows parallel searches as one step', () => {
    const steps = realSteps(map, ASK_SUPPORTED, 'technical');
    const parallel = steps.filter((s) => textOf(s.say as [string, string][]).startsWith('At the same time:'));
    expect(parallel.length).toBeGreaterThan(0);
    expect(parallel.some((s) => s.components.includes('dense-retrieval') && s.components.includes('bm25'))).toBe(true);
  });

  it('marks a retry only when the request retried', () => {
    expect(realSteps(map, ASK_SUPPORTED, 'technical').some((s) => s.again)).toBe(false);
    expect(realSteps(map, ASK_RETRY, 'technical').some((s) => s.again)).toBe(true);
    expect(realSteps(map, EXPLAIN_RETRY, 'technical').some((s) => s.again)).toBe(true);
  });

  it('shows declining with its recorded reason, and no answer writing when none happened', () => {
    const steps = realSteps(map, ASK_ABSTAIN, 'technical');
    const said = steps.map((s) => textOf(s.say as [string, string][])).join('\n');
    expect(said).toContain('not_in_document');
    expect(ASK_ABSTAIN.spans.some((s) => s.name === 'answer.generate')).toBe(false);
    expect(ASK_ABSTAIN.spans.some((s) => s.name === 'answer.verify')).toBe(false);
    // The model was never asked to write an answer.
    expect(ASK_ABSTAIN.spans.some((s) => s.name.startsWith('llm.'))).toBe(false);
    expect(steps.some((s) => s.components.includes('ollama'))).toBe(false);
  });

  it('a general question never visits retrieval or verification', () => {
    const visited = new Set(realSteps(map, EXPLAIN_RETRY, 'beginner').flatMap((s) => s.components));
    for (const id of ['retrieval-service', 'dense-retrieval', 'bm25', 'hybrid-rrf', 'reranker', 'verification', 'rag-answering']) {
      expect(visited.has(id), id).toBe(false);
    }
  });

  it('lists recorded steps the map doesn’t know, rather than placing them', () => {
    const trace: Trace = {
      ...EXPLAIN_RETRY,
      spans: [...EXPLAIN_RETRY.spans, { ...EXPLAIN_RETRY.spans[1], id: 'x1', name: 'future.step', codeRef: null }],
    };
    const steps = realSteps(map, trace, 'technical');
    expect(steps.some((s) => s.unmapped.includes('future.step'))).toBe(true);
  });
});

describe('NodePanel', () => {
  let http: HttpTestingController;
  afterEach(() => http?.verify());

  function make(id: string, mode: 'beginner' | 'technical' = 'beginner') {
    TestBed.configureTestingModule({
      imports: [NodePanel],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    const fixture = TestBed.createComponent(NodePanel);
    fixture.componentRef.setInput('component', map.components.find((c) => c.id === id)!);
    fixture.componentRef.setInput('map', map);
    fixture.componentRef.setInput('mode', mode);
    fixture.componentRef.setInput('run', null);
    fixture.componentRef.setInput('edgeStates', null);
    fixture.detectChanges();
    const el = fixture.nativeElement as HTMLElement;
    const level = async (label: string) => {
      [...el.querySelectorAll<HTMLButtonElement>('.levels button')].find((b) => b.textContent!.includes(label))!.click();
      await settle(fixture);
    };
    return { fixture, el, level };
  }

  it('starts with what the part is, why it exists, what goes in and out, and its connections', () => {
    const { el } = make('reranker');
    const c = map.components.find((x) => x.id === 'reranker')!;
    expect(el.querySelector('h2')!.textContent).toBe(c.learn.friendly);
    expect(el.querySelector('.lead')!.textContent).toContain(textOf(c.learn.what as [string, string][]));
    expect(el.textContent).toContain('Why it exists:');
    expect(el.querySelector('.io-box.in')!.textContent).toContain(textOf(c.learn.takes as [string, string][]));
    expect(el.querySelector('.io-box.out')!.textContent).toContain(textOf(c.learn.gives as [string, string][]));
    expect(el.textContent).toContain('Gets work from');
  });

  it('shows a labelled illustration under “See it”', async () => {
    const { el, level } = make('hybrid-rrf');
    await level('See it');
    expect(el.querySelector('app-fusion-demo')).not.toBeNull();
    expect(el.querySelector('app-fusion-demo app-provenance')!.textContent).toMatch(/Illustration|In the code/);
    expect(el.querySelector('a[href="/under-the-hood/concepts/hybrid-rrf"]')).not.toBeNull();
  });

  it('the workflow demo draws the real compiled graph from the API', async () => {
    const { fixture, el, level } = make('langgraph');
    await level('See it');
    http.expectOne('/api/workflows/answer-graph').flush(ANSWER_GRAPH);
    await settle(fixture);
    const demo = el.querySelector('app-graph-demo')!;
    expect(demo.textContent).toContain('In the code');
    expect(demo.textContent).not.toContain('__start__');
  });

  it('lists every link with the code that proves it under “How it’s built”', async () => {
    const { el, level } = make('retrieval-service', 'technical');
    await level('How it’s built');
    const c = map.components.find((x) => x.id === 'retrieval-service')!;
    for (const d of c.dependsOn) {
      expect(el.querySelector(`a[href="/under-the-hood/code/${d.evidence.entry}"]`), d.to).not.toBeNull();
      expect(el.textContent).toContain(`${d.evidence.file}:${d.evidence.line}`);
    }
    for (const s of c.spanNames) expect(el.querySelector('.spans')!.textContent).toContain(s);
  });

  it('keeps the code collapsed until opened, then shows the exact committed lines', async () => {
    const { fixture, el, level } = make('reranker');
    await level('The code');
    const c = map.components.find((x) => x.id === 'reranker')!;
    const details = [...el.querySelectorAll<HTMLDetailsElement>('details.entry')];
    expect(details.length).toBe(c.codeEntries.length);
    expect(details.every((d) => !d.open)).toBe(true);
    expect(el.querySelector('app-code-panel')).toBeNull();
    details[0].open = true;
    details[0].dispatchEvent(new Event('toggle'));
    for (let i = 0; i < 20 && !el.querySelector('app-code-panel table'); i++) await settle(fixture);
    const rows = el.querySelectorAll('app-code-panel tr');
    expect(rows.length).toBe(c.codeEntries[0].endLine - c.codeEntries[0].startLine + 1);
  });

  it('says plainly when a part isn’t used to answer questions', () => {
    const exp = map.components.find((c) => !c.inProduction)!;
    const { el } = make(exp.id);
    expect(el.textContent).toContain('Not used to answer your questions');
  });
});
