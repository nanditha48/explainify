import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { Component, signal } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { ASK_RETRY, QUIZ } from '../../../features/under-the-hood/testing/trace-fixtures';
import { TRACE_PREF_KEY, TraceRegistry } from '../../../services/trace-registry';
import { BehindTheScenes } from './behind-the-scenes';

@Component({
  imports: [BehindTheScenes],
  template: `<app-behind-the-scenes [result]="result()" [traceId]="traceId()" [kind]="kind()" (askAgain)="asked = asked + 1" />`,
})
class Host {
  readonly result = signal<unknown>(null);
  readonly traceId = signal<string | null>(null);
  readonly kind = signal<'explanation' | 'quiz' | 'answer'>('answer');
  asked = 0;
}

describe('BehindTheScenes', () => {
  let http: HttpTestingController;
  let store: Map<string, string>;

  beforeEach(() => {
    store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
    });
    sessionStorage.clear();
  });
  afterEach(() => {
    http?.verify();
    vi.unstubAllGlobals();
  });

  async function render({ recording = false } = {}) {
    if (recording) store.set(TRACE_PREF_KEY, 'on');
    TestBed.configureTestingModule({
      imports: [Host],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    const fixture = TestBed.createComponent(Host);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    const toggle = el.querySelector<HTMLButtonElement>('.toggle')!;
    const openPanel = async () => {
      toggle.click();
      await fixture.whenStable();
    };
    return { fixture, el, toggle, openPanel, registry: TestBed.inject(TraceRegistry) };
  }
  const text = (el: HTMLElement) => el.textContent?.replace(/\s+/g, ' ') ?? '';
  const button = (el: HTMLElement, label: string) =>
    [...el.querySelectorAll('button')].find((b) => b.textContent?.trim() === label)!;

  it('is closed by default and says nothing was recorded when recording is off', async () => {
    const { el, toggle, openPanel, registry } = await render();
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(el.querySelector('.body')).toBeNull();
    expect(el.querySelector('.pill')).toBeNull();
    await openPanel();
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(text(el)).toContain('Recording is off, so nothing was recorded for this answer');
    expect(el.querySelector('app-trace-journey')).toBeNull();
    expect(registry.enabled()).toBe(false);
    http.expectNone(() => true); // no trace is fetched, or shown
  });

  it('"Switch recording on and ask again" switches recording on, then asks the page to repeat', async () => {
    const { fixture, el, openPanel, registry } = await render();
    await openPanel();
    button(el, 'Switch recording on and ask again').click();
    await fixture.whenStable();
    expect(registry.enabled()).toBe(true);
    expect(store.get(TRACE_PREF_KEY)).toBe('on');
    expect(fixture.componentInstance.asked).toBe(1);
  });

  it('when recording is on but this result has no trace, says it was made before', async () => {
    const { el, fixture, openPanel } = await render({ recording: true });
    fixture.componentInstance.result.set({ answer: 'x' });
    await fixture.whenStable();
    await openPanel();
    expect(text(el)).toContain('made before recording was switched on');
    expect(button(el, 'Ask again (it will be recorded)')).toBeTruthy();
    http.expectNone(() => true);
  });

  it('loads this result’s own trace only when opened, and replays its journey', async () => {
    const { el, fixture, openPanel, registry } = await render({ recording: true });
    const body = { answer: 'x' };
    registry.record(body, ASK_RETRY.traceId, 'ask', true, 4000);
    fixture.componentInstance.result.set(body);
    await fixture.whenStable();
    expect(el.querySelector('.pill')?.textContent).toContain('recorded');
    http.expectNone(`/api/traces/${ASK_RETRY.traceId}`); // not until opened
    await openPanel();
    http.expectOne(`/api/traces/${ASK_RETRY.traceId}`).flush(ASK_RETRY);
    await fixture.whenStable();
    expect(el.querySelector('app-trace-journey')).not.toBeNull();
    expect(el.querySelectorAll('.station').length).toBeGreaterThan(0);
    expect(el.querySelector('.tag.again')).not.toBeNull(); // the retry, as it happened
    const full = el.querySelector<HTMLAnchorElement>('a.full')!;
    expect(full.getAttribute('href')).toBe(`/under-the-hood/journey?trace=${ASK_RETRY.traceId}`);
  });

  it('switches between Beginner and Technical wording', async () => {
    const { el, fixture, openPanel } = await render({ recording: true });
    fixture.componentInstance.traceId.set(QUIZ.traceId);
    fixture.componentInstance.kind.set('quiz');
    await fixture.whenStable();
    await openPanel();
    http.expectOne(`/api/traces/${QUIZ.traceId}`).flush(QUIZ);
    await fixture.whenStable();
    const names = () => [...el.querySelectorAll('.station .name')].map((n) => n.textContent?.trim());
    const beginner = names();
    button(el, 'Technical').click();
    await fixture.whenStable();
    const technical = names();
    expect(technical).not.toEqual(beginner);
    expect(technical.some((n) => n?.startsWith('quiz.'))).toBe(true);
  });

  it('says when the recording is gone, rather than showing another', async () => {
    const { el, fixture, openPanel } = await render({ recording: true });
    fixture.componentInstance.traceId.set(QUIZ.traceId);
    await fixture.whenStable();
    await openPanel();
    http
      .expectOne(`/api/traces/${QUIZ.traceId}`)
      .flush({ error: { code: 'trace_not_found', message: 'gone' } }, { status: 404, statusText: 'Not Found' });
    await fixture.whenStable();
    expect(text(el)).toContain('This recording is no longer available');
    expect(el.querySelector('app-trace-journey')).toBeNull();
  });

  it('ignores an id that is not a trace id', async () => {
    const { el, fixture, openPanel } = await render({ recording: true });
    fixture.componentInstance.traceId.set('../../etc/passwd');
    await fixture.whenStable();
    await openPanel();
    expect(text(el)).toContain('made before recording');
    http.expectNone(() => true);
  });
});
