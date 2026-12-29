import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Type } from '@angular/core';
import { provideRouter } from '@angular/router';
import chunkingData from '../recorded/chunking.json';
import { Catalogue } from '../catalogue';
import { ConceptContent, SystemMap } from '../catalogue.model';
import { ConceptPage } from '../concept-page';
import { CODE_ENTRIES, CONCEPTS } from '../content';
import { ConceptsPage } from './concepts-page';
import { ZoomPan } from './lab-kit';
import { LABS } from './labs';
import { ChunkingExperiment, REAL_OVERLAP, REAL_SIZE } from './labs/chunking';
import { fuse } from './labs/hybrid-rrf';
import { GRAPH, GraphSvg, Scenario, walk } from './labs/langgraph';
import { LORA, loraParams } from './labs/fine-tuning';
import { nucleus, softmax } from './labs/llm-fundamentals';
import { RETRIEVAL } from './labs/retrieval-data';
import { VERIFY, statusOf, verdictOf } from './labs/verification';
import { splitText } from './ports/split-text';

const SPEC_CONCEPTS: Record<number, string[]> = {
  1: ['llm-fundamentals', 'tokens', 'prompts-structured-output'],
  2: ['chunking-ingestion', 'embeddings', 'bm25-dense', 'hybrid-rrf', 'reranking', 'rag'],
  3: ['claim-verification', 'evaluation-observability'],
  4: ['langgraph', 'memory', 'mcp'],
  5: ['fine-tuning'],
};
const ALL = Object.values(SPEC_CONCEPTS).flat();

async function settle(fixture: ComponentFixture<unknown>) {
  const el = fixture.nativeElement as HTMLElement;
  for (let i = 0; i < 120; i++) {
    await new Promise((r) => setTimeout(r, 5));
    await fixture.whenStable();
    if (i >= 3 && !el.querySelector('[aria-busy="true"], [role="status"]')) return;
  }
}

function setup() {
  const store = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, String(v)),
    removeItem: (k: string) => void store.delete(k),
    clear: () => store.clear(),
  });
  sessionStorage.clear();
}

function reduceMotion(on: boolean) {
  vi.stubGlobal('matchMedia', (q: string) => ({ matches: on && q.includes('reduce'), media: q, addEventListener() {}, removeEventListener() {} }));
}

async function mount<T>(type: Type<T>, inputs: Record<string, unknown> = {}) {
  TestBed.configureTestingModule({ imports: [type], providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()] });
  const fixture = TestBed.createComponent(type);
  for (const [k, v] of Object.entries(inputs)) fixture.componentRef.setInput(k, v);
  await settle(fixture);
  return { fixture, el: fixture.nativeElement as HTMLElement };
}

async function lab(id: string, part: 'visual' | 'experiment') {
  return mount((await LABS[id]())[part]);
}

function input(el: HTMLElement, selector: string, value: string, event = 'input') {
  const i = el.querySelector(selector) as HTMLInputElement;
  i.value = value;
  i.dispatchEvent(new Event(event));
}

describe('Milestone 6: the 15 concepts and 5 paths', () => {
  let map: SystemMap;
  beforeAll(async () => {
    map = (await import('../content/system-map.json')).default as unknown as SystemMap;
  });
  beforeEach(() => {
    setup();
    reduceMotion(false);
  });
  afterEach(() => {
    TestBed.inject(HttpTestingController, null)?.verify();
    vi.unstubAllGlobals();
  });

  it('has exactly the five paths and 15 concepts of the spec, in order, none planned', () => {
    expect(map.paths.map((p) => p.number)).toEqual([1, 2, 3, 4, 5]);
    for (const p of map.paths) {
      expect(p.concepts).toEqual(SPEC_CONCEPTS[p.number]);
      expect(p.planned).toEqual([]);
      expect(p.teaches.length).toBeGreaterThan(0);
    }
    expect(map.concepts.map((c) => c.id).sort()).toEqual([...ALL].sort());
    expect(Object.keys(CONCEPTS).sort()).toEqual([...ALL].sort());
    expect(Object.keys(LABS).sort()).toEqual([...ALL].sort());
  });

  it('gives every concept the five levels’ content, a deep dive, related concepts and resolvable code', async () => {
    for (const id of ALL) {
      const c: ConceptContent = await CONCEPTS[id]();
      expect(c.icon, id).toBeTruthy();
      expect(c.hook, id).toBeTruthy();
      for (const k of ['why', 'everyday', 'analogy', 'beginner', 'technical', 'example', 'limits'] as const) {
        expect(c.understand[k].length, `${id} ${k}`).toBeGreaterThan(0);
      }
      expect(c.understand.check.length, id).toBeGreaterThanOrEqual(3);
      expect(c.deep.terms.length, id).toBeGreaterThan(0);
      expect(c.deep.tradeoffs.length, id).toBeGreaterThan(0);
      expect(c.deep.interview.length, id).toBeGreaterThanOrEqual(2);
      expect(c.related.length, id).toBeGreaterThan(0);
      for (const r of c.related) expect(ALL, `${id} → ${r}`).toContain(r);
      expect(c.code.length, id).toBeGreaterThan(0);
      for (const e of c.code) expect(CODE_ENTRIES[e], `${id} code ${e}`).toBeDefined();
    }
  });

  it('opens every concept on every level without errors, each lab block labelled with its provenance', async () => {
    for (const id of ALL) {
      for (const layer of [undefined, 'visualise', 'experiment', 'code']) {
        TestBed.resetTestingModule();
        const { el } = await mount(ConceptPage, { conceptId: id, layer });
        const where = `${id} ${layer ?? 'understand'}`;
        expect(el.querySelector('h1')?.textContent, where).toBeTruthy();
        expect(el.querySelector('[role="alert"]'), where).toBeNull();
        expect(el.querySelector('.layers a.active')!.getAttribute('aria-current'), where).toBe('page');
        if (layer === 'visualise' || layer === 'experiment') {
          const heads = [...el.querySelectorAll('.lab-card app-lab-head')];
          expect(heads.length, where).toBeGreaterThan(0);
          for (const h of heads) expect(h.querySelectorAll('app-provenance').length, where).toBe(1);
        }
        if (layer === 'code') {
          const c = await CONCEPTS[id]();
          expect(el.querySelectorAll('app-code-panel').length, where).toBe(c.code.length);
        }
      }
    }
  }, 120_000);

  it('recorded results always say when, at which commit and with which models they were recorded', async () => {
    for (const [id, part] of [['embeddings', 'visual'], ['bm25-dense', 'experiment'], ['rag', 'experiment'], ['claim-verification', 'experiment'], ['tokens', 'experiment']] as const) {
      TestBed.resetTestingModule();
      const { el } = await lab(id, part);
      const meta = el.querySelector('.lab-meta')!;
      expect(meta.textContent, id).toContain('c477070');
      expect(meta.textContent, id).toMatch(/Recorded \d{4}-\d{2}-\d{2}/);
      expect(meta.closest('app-lab-head')!.querySelector('app-provenance')!.textContent, id).toContain('Recorded run');
    }
  });

  it('shows the position on the path, a collapsed deep dive and related concepts', async () => {
    const { el } = await mount(ConceptPage, { conceptId: 'hybrid-rrf' });
    const stops = [...el.querySelectorAll('.stops a')];
    expect(stops.length).toBe(SPEC_CONCEPTS[2].length);
    expect(el.querySelector('.stops a[aria-current="step"]')!.getAttribute('href')).toBe('/under-the-hood/concepts/hybrid-rrf');
    const deep = el.querySelector('details.deep') as HTMLDetailsElement;
    expect(deep.open).toBe(false);
    const c = await CONCEPTS['hybrid-rrf']();
    expect(deep.textContent).toContain(c.deep.terms[0].term);
    expect(deep.querySelectorAll('details.check').length).toBe(c.deep.interview.length);
    for (const r of c.related) expect(el.querySelector(`.related a[href="/under-the-hood/concepts/${r}"]`)).not.toBeNull();
  });

  it('moves on to the next path after a path’s last concept', async () => {
    const { el } = await mount(ConceptPage, { conceptId: 'rag' });
    expect(el.querySelector('.pager a.next')!.getAttribute('href')).toBe('/under-the-hood/concepts/claim-verification');
  });

  it('fails clearly, without partial code, when a concept’s code entry is missing', async () => {
    TestBed.configureTestingModule({ imports: [ConceptPage], providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()] });
    const cat = TestBed.inject(Catalogue);
    vi.spyOn(cat, 'entry').mockImplementation(async (id: string) => (id === 'rag.verify-draft' ? null : CODE_ENTRIES[id]()));
    const fixture = TestBed.createComponent(ConceptPage);
    fixture.componentRef.setInput('conceptId', 'claim-verification');
    fixture.componentRef.setInput('layer', 'code');
    await settle(fixture);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('[role="alert"]')!.textContent).toContain('Couldn’t load this concept');
    expect(el.querySelector('app-code-panel')).toBeNull();
  });

  it('the overview lists every path, what it teaches, and opens every concept', async () => {
    const { el } = await mount(ConceptsPage);
    expect(el.querySelectorAll('.path').length).toBe(5);
    for (const id of ALL) expect(el.querySelector(`.stop a[href="/under-the-hood/concepts/${id}"]`), id).not.toBeNull();
    for (const p of map.paths) {
      const section = el.querySelector(`#path-${p.number}`)!;
      expect(section.textContent).toContain(p.title);
      expect(section.textContent).toContain(p.teaches.map((x) => x[1]).join(''));
    }
    expect(el.querySelector('.subnav a[aria-current="page"]')!.getAttribute('href')).toBe('/under-the-hood/concepts');
  });
});

describe('Milestone 6: experiments compute what Explainify computes', () => {
  beforeEach(() => {
    setup();
    reduceMotion(false);
  });
  afterEach(() => vi.unstubAllGlobals());

  it('chunking: the sliders and Explainify’s setting give split_text()’s pieces', async () => {
    const { fixture, el } = await mount(ChunkingExperiment);
    (el.querySelector('.controls button') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(el.querySelectorAll('ol.rows li').length).toBe(splitText(chunkingData.text, REAL_SIZE, REAL_OVERLAP).length);
    input(el, 'input[aria-label="Chunk size in characters"]', '100');
    input(el, 'input[aria-label="Overlap in characters"]', '0');
    fixture.detectChanges();
    expect(el.querySelectorAll('ol.rows li').length).toBe(splitText(chunkingData.text, 100, 0).length);
  });

  it('the labs’ fixed settings are the ones in the catalogued source', async () => {
    const line = async (id: string) => (await CODE_ENTRIES[id]()).lines.map((l) => l.map((t) => t[1]).join('')).join('\n');
    expect(await line('config.chunk-size')).toContain(`chunk_size: int = ${REAL_SIZE}`);
    expect(await line('config.chunk-overlap')).toContain(`chunk_overlap: int = ${REAL_OVERLAP}`);
    expect(await line('config.rrf-k')).toContain(`rrf_k: float = ${RETRIEVAL.rrfK.toFixed(1)}`);
  });

  it('fusion: the browser RRF at k = 60 reproduces every recorded fused ranking', () => {
    for (const q of RETRIEVAL.queries) {
      expect(fuse(q, RETRIEVAL.rrfK).map((f) => f[0]), q.id).toEqual(q.fused.map((f) => f[0]));
    }
  });

  it('fusion: changing k reorders the list on screen', async () => {
    const { fixture, el } = await lab('hybrid-rrf', 'experiment');
    const order = () => [...el.querySelectorAll('.row.abs')].sort((a, b) => parseFloat((a as HTMLElement).style.transform.slice(11)) - parseFloat((b as HTMLElement).style.transform.slice(11))).map((r) => r.querySelector('strong')!.textContent);
    const q = RETRIEVAL.queries.find((x) => x.id === 'q-paraphrase')!;
    expect(order()).toEqual(fuse(q, 60).map((f) => f[0]));
    input(el, 'input[aria-label="k"]', '0');
    fixture.detectChanges();
    expect(order()).toEqual(fuse(q, 0).map((f) => f[0]));
  });

  it('verification: the verifier’s rules on the recorded scores give the recorded verdicts and statuses', () => {
    const { entailment, contradiction } = VERIFY.thresholds;
    for (const c of VERIFY.cases) {
      const verdicts = c.claims.map((cl) => verdictOf(cl, entailment, contradiction));
      expect(verdicts, c.id).toEqual(c.claims.map((cl) => cl.verdict));
      expect(statusOf(verdicts), c.id).toBe(c.status);
    }
  });

  it('verification: lowering the threshold is shown as a what-if, and passes the false alarm', async () => {
    const { fixture, el } = await lab('claim-verification', 'experiment');
    [...el.querySelectorAll('.chips button')].find((b) => b.textContent!.includes('false-alarm'))!.dispatchEvent(new Event('click'));
    fixture.detectChanges();
    expect(el.textContent).toContain('Answer status: unsupported');
    input(el, 'input[aria-label="Entailment threshold"]', '0.85');
    fixture.detectChanges();
    expect(el.textContent).toContain('Answer status: supported');
    expect(el.textContent).toContain('what-if');
  });

  it('LangGraph: every path follows real edges, and each decision is the recorded router answer', () => {
    const edges = new Set(GRAPH.edges.map((e) => `${e.source}>${e.target}`));
    const base: Scenario = { conversation: false, followUp: false, passages: true, coverage: true, covered: true, verifier: true, generate: ['draft', 'draft'], verify: ['supported', 'supported'] };
    const cases: [Partial<Scenario>, string[]][] = [
      [{}, ['prepare', 'classify', 'retrieve', 'select_context', 'check_coverage', 'generate', 'verify', 'respond']],
      [{ passages: false }, ['prepare', 'classify', 'retrieve', 'select_context', 'abstain']],
      [{ verify: ['partial', 'supported'] }, ['prepare', 'classify', 'retrieve', 'select_context', 'check_coverage', 'generate', 'verify', 'generate', 'verify', 'respond']],
      [{ verify: ['unsupported', 'unsupported'] }, ['prepare', 'classify', 'retrieve', 'select_context', 'check_coverage', 'generate', 'verify', 'generate', 'verify', 'respond']],
      [{ conversation: true, followUp: true, coverage: false, verifier: false }, ['prepare', 'load_memory', 'classify', 'rewrite', 'retrieve', 'select_context', 'generate', 'respond', 'save_turn']],
      [{ generate: ['abstain', 'draft'] }, ['prepare', 'classify', 'retrieve', 'select_context', 'check_coverage', 'generate', 'abstain']],
    ];
    for (const [change, middle] of cases) {
      const { path } = walk({ ...base, ...change });
      expect(path, JSON.stringify(change)).toEqual(['__start__', ...middle, '__end__']);
      for (let i = 1; i < path.length; i++) expect(edges.has(`${path[i - 1]}>${path[i]}`), `${path[i - 1]}>${path[i]}`).toBe(true);
    }
  });

  it('LangGraph: graph nodes can be chosen from the keyboard', async () => {
    const { fixture, el } = await mount(GraphSvg);
    const picked: string[] = [];
    fixture.componentInstance.pick.subscribe((n: string) => picked.push(n));
    const node = el.querySelector('g.node[aria-label^="verify"]') as SVGGElement;
    node.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    expect(picked).toEqual(['verify']);
  });

  it('LoRA: the parameter count at the committed settings equals the committed run’s', async () => {
    expect(loraParams(LORA.rank, LORA.modules, LORA.layers)).toBe(LORA.parameters.trainable);
    const { fixture, el } = await lab('fine-tuning', 'experiment');
    expect(el.textContent).toContain('= the committed run');
    input(el, 'input[aria-label="LoRA rank"]', '32');
    fixture.detectChanges();
    expect(el.textContent).not.toContain('= the committed run');
    expect(el.querySelector('.big')!.textContent).toBe((LORA.parameters.trainable * 2).toLocaleString('en-GB'));
  });

  it('LLM: temperature reshapes real softmax probabilities; top-p keeps the likeliest', () => {
    const logits = [4, 3.4, 2.6];
    for (const t of [0.2, 0.6, 1.2]) expect(softmax(logits, t).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(softmax(logits, 0.2)[0]).toBeGreaterThan(softmax(logits, 1.2)[0]);
    expect(nucleus([0.6, 0.35, 0.05], 0.9)).toEqual([true, true, false]);
  });

  it('tokens: what you type is tokenized on the spot', async () => {
    const { fixture, el } = await lab('tokens', 'experiment');
    input(el, 'textarea', 'The vaccines were studied');
    fixture.detectChanges();
    const terms = [...el.querySelectorAll('[aria-label="Search terms"] .tok')].map((t) => t.firstChild!.textContent!.trim());
    expect(terms).toEqual(['vaccin', 'studi']);
  });

  it('memory: a typed follow-up is recognised, with the recorded resolution', async () => {
    const { fixture, el } = await lab('memory', 'experiment');
    input(el, 'input[aria-label="Follow-up message"]', 'compare the two');
    fixture.detectChanges();
    expect(el.textContent).toContain('compare');
    expect(el.textContent).toContain('photosynthesis compared with black holes');
    input(el, 'input[aria-label="Follow-up message"]', 'why do simpler organisms have fewer cells in their bodies');
    fixture.detectChanges();
    expect(el.textContent).toContain('never read as a fixed follow-up');
  });

  it('prompts, evaluation and MCP: inputs change the outputs', async () => {
    let r = await lab('prompts-structured-output', 'experiment');
    [...r.el.querySelectorAll('.chips button')].find((b) => b.textContent!.includes('not-json'))!.dispatchEvent(new Event('click'));
    r.fixture.detectChanges();
    expect(r.el.textContent).toContain('Rejected');
    expect(r.el.textContent).toContain('json_invalid');

    TestBed.resetTestingModule();
    r = await lab('evaluation-observability', 'experiment');
    expect(r.el.querySelectorAll('.big')[0].textContent).toBe('0.500');
    (r.el.querySelector('button.slot') as HTMLButtonElement).click();
    r.fixture.detectChanges();
    expect(r.el.querySelectorAll('.big')[0].textContent).toBe('1.000');

    TestBed.resetTestingModule();
    r = await lab('mcp', 'experiment');
    expect(r.el.textContent).toContain('complete');
    input(r.el, '.params input[type="text"]', '');
    r.fixture.detectChanges();
    expect(r.el.textContent).toContain('missing question');
  });

  it('embeddings: the similarity shown is the recorded cosine', async () => {
    const data = (await import('../recorded/embeddings.json')).default;
    const { el } = await lab('embeddings', 'experiment');
    expect(el.querySelector('.gauge .big')!.textContent).toBe(data.cosine[0][1].toFixed(2));
  });
});

describe('Milestone 6: motion and keyboard', () => {
  beforeEach(setup);
  afterEach(() => vi.unstubAllGlobals());

  it('with reduced motion, animations show their final step and don’t play', async () => {
    reduceMotion(true);
    const { el } = await lab('rag', 'visual');
    expect(el.querySelector('.play button')!.getAttribute('aria-pressed')).toBe('false');
    expect(el.querySelector('.track li:last-child')!.classList).toContain('now');
  });

  it('without it, they play from the first step', async () => {
    reduceMotion(false);
    const { el } = await lab('rag', 'visual');
    expect(el.querySelector('.play button')!.getAttribute('aria-pressed')).toBe('true');
    expect(el.querySelector('.track li:first-child')!.classList).toContain('now');
  });

  it('zoomable diagrams zoom and reset from the keyboard', async () => {
    const { fixture, el } = await mount(ZoomPan);
    const view = el.querySelector('.zp-view') as HTMLElement;
    const inner = el.querySelector('.zp-inner') as HTMLElement;
    view.dispatchEvent(new KeyboardEvent('keydown', { key: '+' }));
    fixture.detectChanges();
    expect(inner.style.transform).toContain('scale(1.25)');
    view.dispatchEvent(new KeyboardEvent('keydown', { key: '0' }));
    fixture.detectChanges();
    expect(inner.style.transform).toContain('scale(1)');
  });
});
