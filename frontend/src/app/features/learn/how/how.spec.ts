import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Type } from '@angular/core';
import { Router, provideRouter, withComponentInputBinding } from '@angular/router';
import { RouterTestingHarness } from '@angular/router/testing';
import { routes } from '../../../app.routes';
import { SystemMap } from '../catalogue.model';
import { ConceptPage } from '../concept-page';
import { ConceptsPage } from '../concepts/concepts-page';
import { loadSystemMap } from '../content';
import { PROGRESS_KEY } from '../progress';
import { StartPage } from './start-page';

let store: Map<string, string>;
function stubStorage(progress?: { explored?: string[]; understood?: string[] }) {
  store = new Map<string, string>();
  if (progress)
    store.set(PROGRESS_KEY, JSON.stringify({ v: 1, explored: [], understood: [], ...progress }));
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, String(v)),
    removeItem: (k: string) => void store.delete(k),
    clear: () => store.clear(),
  });
  sessionStorage.clear();
}
const stored = () => JSON.parse(store.get(PROGRESS_KEY) ?? '{"explored":[],"understood":[]}');

async function settle(fixture: ComponentFixture<unknown>) {
  const el = fixture.nativeElement as HTMLElement;
  for (let i = 0; i < 120; i++) {
    await new Promise((r) => setTimeout(r, 5));
    await fixture.whenStable();
    if (i >= 3 && !el.querySelector('[aria-busy="true"], [role="status"]')) return;
  }
}

async function mount<T>(type: Type<T>, inputs: Record<string, unknown> = {}) {
  TestBed.configureTestingModule({
    imports: [type],
    providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
  });
  const fixture = TestBed.createComponent(type);
  for (const [k, v] of Object.entries(inputs)) fixture.componentRef.setInput(k, v);
  await settle(fixture);
  return { fixture, el: fixture.nativeElement as HTMLElement };
}

let map: SystemMap;
const ALL = () => map.paths.flatMap((p) => p.concepts);
const title = (id: string) => map.concepts.find((c) => c.id === id)!.title;

beforeAll(async () => {
  map = await loadSystemMap();
});
afterEach(() => vi.unstubAllGlobals());

describe('How AI works: Start here', () => {
  it('says what it teaches and where to start, with the five paths at a glance', async () => {
    stubStorage();
    const { el } = await mount(StartPage);
    expect(el.querySelector('h1')!.textContent).toContain('How AI works, from zero');
    const card = el.querySelector<HTMLAnchorElement>('a.next-card')!;
    expect(card.textContent).toContain('Start here');
    expect(card.textContent).toContain(title('llm-fundamentals'));
    expect(card.getAttribute('href')).toBe('/how-ai-works/llm-fundamentals');
    const legs = [...el.querySelectorAll<HTMLAnchorElement>('.trail .leg a')];
    expect(legs.map((a) => a.getAttribute('href'))).toEqual(
      [1, 2, 3, 4, 5].map((n) => `/how-ai-works/paths#path-${n}`),
    );
    for (const p of map.paths) expect(legs[p.number - 1].textContent).toContain(p.title);
    expect(el.querySelectorAll('.trail .ic').length).toBe(15);
    expect(el.querySelector('.tabs a[aria-current="page"]')!.textContent).toContain('Start here');
    // No onboarding tour or welcome dialog.
    expect(el.querySelector('[role="dialog"]')).toBeNull();
  });

  it('picks up where the learner left off, and celebrates when everything is understood', async () => {
    stubStorage({ understood: ['llm-fundamentals'], explored: ['llm-fundamentals', 'rag'] });
    let { el } = await mount(StartPage);
    let card = el.querySelector('a.next-card')!;
    expect(card.textContent).toContain('Up next for you');
    expect(card.getAttribute('href')).toBe('/how-ai-works/tokens');
    expect(el.querySelector('.trail .ic.understood')).not.toBeNull();
    expect(el.querySelectorAll('.trail .ic.explored').length).toBe(1);

    TestBed.resetTestingModule();
    stubStorage({ understood: ALL() });
    ({ el } = await mount(StartPage));
    card = el.querySelector('a.next-card')!;
    expect(card.textContent).toContain('understood all 15 ideas');
    expect(card.getAttribute('href')).toBe('/how-ai-works/paths');
  });

  it('explains explored and understood separately and clears progress only after asking', async () => {
    stubStorage({ explored: ['tokens', 'rag'], understood: ['tokens'] });
    const { fixture, el } = await mount(StartPage);
    const panel = el.querySelector('app-progress-panel')!;
    expect(panel.textContent).toContain('2 of 15 explored');
    expect(panel.textContent).toContain('1 understood');
    expect(panel.textContent).toContain('Explored means you opened it');
    expect(panel.textContent).toContain('Nothing is locked');
    panel.querySelector<HTMLButtonElement>('button.link')!.click();
    await settle(fixture);
    expect(store.has(PROGRESS_KEY)).toBe(true);
    const keep = [...panel.querySelectorAll<HTMLButtonElement>('button')].find((b) =>
      b.textContent!.includes('Keep it'),
    )!;
    keep.click();
    await settle(fixture);
    expect(store.has(PROGRESS_KEY)).toBe(true);
    panel.querySelector<HTMLButtonElement>('button.link')!.click();
    await settle(fixture);
    [...panel.querySelectorAll<HTMLButtonElement>('button')]
      .find((b) => b.textContent!.includes('Yes, clear it'))!
      .click();
    await settle(fixture);
    expect(store.has(PROGRESS_KEY)).toBe(false);
    expect(panel.textContent).toContain('0 of 15 explored');
    expect(el.querySelector('a.next-card')!.textContent).toContain('Start here');
  });
});

describe('How AI works: the path map', () => {
  it('opens every concept whatever the progress: prerequisites never lock', async () => {
    stubStorage();
    const { el } = await mount(ConceptsPage);
    for (const id of ALL()) {
      const a = el.querySelector(`.stop a[href="/how-ai-works/${id}"]`);
      expect(a, id).not.toBeNull();
      expect(a!.closest('[aria-disabled="true"], [inert]'), id).toBeNull();
    }
    expect(el.querySelectorAll('.stop .ribbon').length).toBe(1);
    expect(el.querySelector('.stop.next a')!.getAttribute('href')).toBe(
      '/how-ai-works/llm-fundamentals',
    );
  });

  it('shows what each concept builds on, in words and pictures', async () => {
    stubStorage({ understood: ['llm-fundamentals'] });
    const { el } = await mount(ConceptsPage);
    const stop = (id: string) => el.querySelector(`.stop a[href="/how-ai-works/${id}"]`)!;
    expect(stop('rag').textContent).toContain(
      `Builds on ${title('prompts-structured-output')}, ${title('chunking-ingestion')} and ${title('reranking')}.`,
    );
    expect(stop('rag').querySelectorAll('.pre').length).toBe(3);
    expect(stop('memory').textContent).toContain(`Builds on ${title('llm-fundamentals')}.`);
    expect(stop('memory').querySelector('.pre.ok')).not.toBeNull();
    expect(stop('llm-fundamentals').textContent).toContain('nothing needed before it');
  });

  it('marks explored and understood stops differently, in words as well as colour', async () => {
    stubStorage({ explored: ['tokens', 'rag'], understood: ['rag'] });
    const { el } = await mount(ConceptsPage);
    const stop = (id: string) =>
      el.querySelector(`.stop a[href="/how-ai-works/${id}"]`)!.closest('.stop')!;
    expect(stop('tokens').classList).toContain('explored');
    expect(stop('tokens').querySelector('.tag.state')!.textContent).toBe('Explored');
    expect(stop('rag').classList).toContain('understood');
    expect(stop('rag').querySelector('.tag.state')!.textContent).toBe('Understood');
    expect(stop('embeddings').querySelector('.tag.state')).toBeNull();
    expect(stop('embeddings').textContent).toContain('Not started');
    expect(el.querySelector('#path-2 .path-count')!.textContent).toContain('1 of 6 understood');
  });
});

describe('Concept page progress', () => {
  it('opening a concept explores it; only the learner marks it understood, and can take it back', async () => {
    stubStorage();
    const { fixture, el } = await mount(ConceptPage, { conceptId: 'tokens' });
    expect(stored()).toEqual({ v: 1, explored: ['tokens'], understood: [] });
    const got = el.querySelector('section.got-it')!;
    expect(got.textContent).toContain('Got the idea?');
    got.querySelector<HTMLButtonElement>('button')!.click();
    await settle(fixture);
    expect(stored().understood).toEqual(['tokens']);
    expect(el.querySelector('section.got-it')!.textContent).toContain(
      'You marked this as understood',
    );
    el.querySelector<HTMLButtonElement>('section.got-it button')!.click();
    await settle(fixture);
    expect(stored()).toEqual({ v: 1, explored: ['tokens'], understood: [] });
  });

  it('suggests what helps to know first, as links, without hiding anything', async () => {
    stubStorage({ understood: ['reranking'] });
    const { el } = await mount(ConceptPage, { conceptId: 'rag' });
    const chips = [...el.querySelectorAll<HTMLAnchorElement>('.builds-on a.bo')];
    expect(chips.map((a) => a.getAttribute('href'))).toEqual([
      '/how-ai-works/prompts-structured-output',
      '/how-ai-works/chunking-ingestion',
      '/how-ai-works/reranking',
    ]);
    expect(chips[2].classList).toContain('ok');
    expect(el.querySelector('.builds-on')!.textContent).toContain('nothing is locked');
    // The whole concept is there even though its prerequisites aren't understood.
    expect(el.querySelector('h1')!.textContent).toContain(title('rag'));
    expect(el.querySelector('nav.layers')).not.toBeNull();
  });

  it('calls LLM fundamentals a first idea, and leads back to How AI works', async () => {
    stubStorage();
    const { el } = await mount(ConceptPage, { conceptId: 'llm-fundamentals' });
    expect(el.querySelector('.builds-on')!.textContent).toContain('A first idea');
    const crumbs = [...el.querySelectorAll<HTMLAnchorElement>('nav.crumbs a')].map((a) =>
      a.getAttribute('href'),
    );
    expect(crumbs).toEqual(['/how-ai-works', '/how-ai-works/paths', '/how-ai-works/paths#path-1']);
  });
});

describe('How AI works routes', () => {
  async function harness() {
    stubStorage();
    TestBed.configureTestingModule({
      providers: [
        provideRouter(routes, withComponentInputBinding()),
        provideHttpClient(),
        provideHttpClientTesting(),
      ],
    });
    return RouterTestingHarness.create();
  }

  it('gives Start here, the paths and each concept their own address', async () => {
    const h = await harness();
    expect(await h.navigateByUrl('/how-ai-works')).toBeInstanceOf(StartPage);
    expect(await h.navigateByUrl('/how-ai-works/paths')).toBeInstanceOf(ConceptsPage);
    expect(await h.navigateByUrl('/how-ai-works/rag')).toBeInstanceOf(ConceptPage);
  });

  for (const [from, to] of [
    ['/under-the-hood/concepts', '/how-ai-works/paths'],
    ['/under-the-hood/concepts#path-3', '/how-ai-works/paths#path-3'],
    ['/under-the-hood/concepts/rag', '/how-ai-works/rag'],
    ['/under-the-hood/concepts/reranking?layer=code', '/how-ai-works/reranking?layer=code'],
    [
      '/under-the-hood/concepts/tokens?layer=experiment#deep',
      '/how-ai-works/tokens?layer=experiment#deep',
    ],
  ] as const) {
    it(`sends the old address ${from} to ${to}`, async () => {
      const h = await harness();
      await h.navigateByUrl(from);
      expect(TestBed.inject(Router).url).toBe(to);
    });
  }

  it('leaves the rest of Under the Hood where it is', async () => {
    const h = await harness();
    await h.navigateByUrl('/under-the-hood/code/hybrid.search');
    expect(TestBed.inject(Router).url).toBe('/under-the-hood/code/hybrid.search');
  });
});
