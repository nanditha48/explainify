import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { TraceRegistry } from '../../services/trace-registry';
import { ASK_SUPPORTED, EXPLAIN_RETRY } from '../under-the-hood/testing/trace-fixtures';
import { ConceptContent } from './catalogue.model';
import { CodePage } from './code-page';
import { ConceptPage } from './concept-page';
import { CODE_ENTRIES, CONCEPTS } from './content';

/** Lets the lazily imported catalogue files load: waits until nothing on the page is loading. */
async function settle(fixture: ComponentFixture<unknown>) {
  const el = fixture.nativeElement as HTMLElement;
  for (let i = 0; i < 100; i++) {
    await new Promise((r) => setTimeout(r, 5));
    await fixture.whenStable();
    if (i >= 3 && !el.querySelector('[aria-busy="true"], [role="status"]')) return;
  }
}

const text = (c: { parts: [string, string][] } | { items: [string, string][][] }) =>
  'parts' in c ? c.parts.map((p) => p[1]).join('') : c.items.map((i) => i.map((p) => p[1]).join('')).join(' ');

describe('ConceptPage', () => {
  let http: HttpTestingController;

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

  async function open(conceptId: string, layer?: string, before?: () => void) {
    TestBed.configureTestingModule({
      imports: [ConceptPage],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    before?.();
    const fixture = TestBed.createComponent(ConceptPage);
    fixture.componentRef.setInput('conceptId', conceptId);
    fixture.componentRef.setInput('layer', layer);
    await settle(fixture);
    return { fixture, el: fixture.nativeElement as HTMLElement };
  }

  it('opens on Understand, with the analogy, the explanation and self-checks', async () => {
    const c: ConceptContent = await CONCEPTS['hybrid-rrf']();
    const { el } = await open('hybrid-rrf');
    expect(el.querySelector('h1')!.textContent).toContain(c.title);
    expect(el.querySelector('.layers a.active')!.textContent).toContain('Understand');
    expect(el.textContent).toContain(text(c.understand.analogy[0]));
    expect(el.textContent).toContain(text(c.understand.beginner[0]));
    expect(el.querySelectorAll('section.card details.check').length).toBe(c.understand.check.length);
    expect(el.textContent).toContain(text(c.understand.why[0]));
    const everyday = c.understand.everyday[0];
    for (const item of 'items' in everyday ? everyday.items : [everyday.parts]) {
      expect(el.textContent).toContain(item.map((p) => p[1]).join(''));
    }
    expect(el.querySelector('app-provenance')!.textContent).toContain('Illustration');
  });

  it('In our code: every catalogued entry with its commit, and the design decisions with their source', async () => {
    const c: ConceptContent = await CONCEPTS['reranking']();
    const { el } = await open('reranking', 'code');
    const panels = [...el.querySelectorAll('app-code-panel')];
    expect(panels.length).toBe(c.code.length);
    for (const [i, id] of c.code.entries()) {
      const e = await CODE_ENTRIES[id]();
      expect(panels[i].textContent).toContain(e.file);
      expect(panels[i].textContent).toContain(e.commit);
    }
    for (const d of c.decisions) expect(el.textContent).toContain(d.heading);
    http.expectNone(() => true);
  });

  it('Visualise: an illustration is labelled as one, and with no recorded request shows an honest empty state', async () => {
    const { el } = await open('rag', 'visualise');
    const sections = [...el.querySelectorAll('section.visual')];
    expect(sections[0].querySelector('app-provenance')!.textContent).toContain('Illustration');
    expect(sections[1].textContent).toContain('None of this tab’s recent recorded requests ran these steps');
    expect(sections[1].querySelector('app-provenance')).toBeNull();
    http.expectNone(() => true);
  });

  it('Visualise: shows the steps from the newest recorded request that ran them', async () => {
    const page = await open('rag', 'visualise', () => {
      const registry = TestBed.inject(TraceRegistry);
      registry.record({}, ASK_SUPPORTED.traceId, 'ask', true);
      registry.record({}, EXPLAIN_RETRY.traceId, 'explain', true); // newest, but runs none of the steps
    });
    http.expectOne(`/api/traces/${EXPLAIN_RETRY.traceId}`).flush(EXPLAIN_RETRY);
    await settle(page.fixture);
    http.expectOne(`/api/traces/${ASK_SUPPORTED.traceId}`).flush(ASK_SUPPORTED);
    await settle(page.fixture);
    const run = [...page.el.querySelectorAll('section.visual')][1];
    expect(run.querySelector('app-provenance')!.textContent).toContain('Ran for you');
    const panels = [...run.querySelectorAll('app-station-panel')];
    const wanted = ['context.selection', 'answer.generate', 'answer.verify'];
    expect(panels.length).toBe(ASK_SUPPORTED.spans.filter((s) => wanted.includes(s.name)).length);
    expect(run.querySelector(`a[href="/under-the-hood/journey?trace=${ASK_SUPPORTED.traceId}"]`)).not.toBeNull();
    // Each station links to the catalogued code its span names.
    expect(run.querySelector('app-station-panel a[href="/under-the-hood/code/rag.select-context"]')).not.toBeNull();
  });

  it('Visualise: shows the real retrieval lanes for a retrieval concept', async () => {
    const page = await open('hybrid-rrf', 'visualise', () => {
      TestBed.inject(TraceRegistry).record({}, ASK_SUPPORTED.traceId, 'ask', true);
    });
    http.expectOne(`/api/traces/${ASK_SUPPORTED.traceId}`).flush(ASK_SUPPORTED);
    await settle(page.fixture);
    expect(page.el.querySelectorAll('app-retrieval-branches').length).toBe(
      ASK_SUPPORTED.spans.filter((s) => s.name === 'retrieval').length,
    );
  });

  it('links to the previous and next concepts of its path', async () => {
    const { el } = await open('hybrid-rrf');
    const links = [...el.querySelectorAll('.pager a:not(.all)')].map((a) => a.getAttribute('href'));
    expect(links).toEqual(['/under-the-hood/concepts/bm25-dense', '/under-the-hood/concepts/reranking']);
    expect(el.querySelector('.pager a.all')!.getAttribute('href')).toBe('/under-the-hood/concepts');
  });

  it('says so for a concept that doesn’t exist', async () => {
    const { el } = await open('time-travel');
    expect(el.textContent).toContain('No concept page with this name');
  });
});

describe('CodePage', () => {
  async function open(entryId: string) {
    TestBed.configureTestingModule({ imports: [CodePage], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(CodePage);
    fixture.componentRef.setInput('entryId', entryId);
    await settle(fixture);
    return fixture.nativeElement as HTMLElement;
  }

  it('shows one catalogued entry and where it is used', async () => {
    const e = await CODE_ENTRIES['hybrid.search']();
    const el = await open('hybrid.search');
    expect(el.querySelector('app-code-panel')!.textContent).toContain(e.file);
    for (const c of e.usedBy.components) expect(el.querySelector(`a[href="/under-the-hood?component=${c}"]`)).not.toBeNull();
  });

  it('refuses an entry that isn’t in the catalogue', async () => {
    const el = await open('../../etc/passwd');
    expect(el.textContent).toContain('No walkthrough with this name');
    expect(el.querySelector('app-code-panel')).toBeNull();
  });
});
