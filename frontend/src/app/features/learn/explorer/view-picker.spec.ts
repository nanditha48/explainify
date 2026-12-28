import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { RecentTrace } from '../../../services/trace-registry';
import { SERVER_TRACE_MINUTES, ViewPicker } from './view-picker';

const id = (c: string) => c.repeat(32);
const MIN = 60_000;

describe('ViewPicker', () => {
  const attached: HTMLElement[] = [];
  afterEach(() => attached.splice(0).forEach((n) => n.remove()));

  async function settle(fixture: ComponentFixture<unknown>) {
    for (let i = 0; i < 3; i++) {
      await new Promise((r) => setTimeout(r));
      await fixture.whenStable();
    }
  }

  async function make(opts: { recent?: RecentTrace[]; selected?: string | null; recordingOn?: boolean; saved?: string[] } = {}) {
    TestBed.configureTestingModule({ imports: [ViewPicker], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(ViewPicker);
    fixture.componentRef.setInput('recent', opts.recent ?? []);
    fixture.componentRef.setInput('selected', opts.selected ?? null);
    fixture.componentRef.setInput('recordingOn', opts.recordingOn ?? false);
    const saved = new Set(opts.saved ?? []);
    fixture.componentRef.setInput('hasSavedCopy', (x: string) => saved.has(x));
    const chosen: (string | null)[] = [];
    fixture.componentInstance.choose.subscribe((v) => chosen.push(v));
    document.body.appendChild(fixture.nativeElement);
    attached.push(fixture.nativeElement);
    await settle(fixture);
    const el = fixture.nativeElement as HTMLElement;
    const radios = () => [...el.querySelectorAll<HTMLButtonElement>('[role="radio"]')];
    const options = () => [...el.querySelectorAll<HTMLElement>('[role="option"]')];
    const key = async (target: Element, k: string) => {
      target.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
      await settle(fixture);
    };
    return { fixture, el, chosen, radios, options, key };
  }

  const now = Date.now();
  const fresh: RecentTrace = { id: id('a'), operation: 'explain', at: now - 2 * MIN, ok: true };
  const old: RecentTrace = { id: id('b'), operation: 'ask', at: now - (SERVER_TRACE_MINUTES + 15) * MIN, ok: true };
  const oldSaved: RecentTrace = { id: id('c'), operation: 'ask', at: now - (SERVER_TRACE_MINUTES + 5) * MIN, ok: false };
  const fresh2: RecentTrace = { id: id('d'), operation: 'ask', at: now - 5 * MIN, ok: true };

  it('is a labelled two-way choice between the architecture and a recorded request', async () => {
    const { el, radios } = await make();
    const group = el.querySelector('[role="radiogroup"]')!;
    expect(el.querySelector(`#${group.getAttribute('aria-labelledby')}`)!.textContent).toBe('Show');
    expect(radios().map((r) => r.textContent!.trim())).toEqual(['🗺️ Architecture', '⏺ Recorded request']);
    expect(radios().map((r) => r.getAttribute('aria-checked'))).toEqual(['true', 'false']);
    expect(radios().map((r) => r.getAttribute('tabindex'))).toEqual(['0', '-1']);
    expect(el.textContent).toContain('Every part that exists');
    expect(el.querySelector('select')).toBeNull();
  });

  it('explains why there is nothing to pick, depending on whether recording is on', async () => {
    const off = await make();
    off.radios()[1].click();
    await settle(off.fixture);
    expect(off.el.textContent).toContain('Recording is off (it’s off by default)');
    expect(off.el.querySelector('a[href="/under-the-hood/journey"]')).not.toBeNull();
    expect(off.el.querySelector('[role="listbox"]')).toBeNull();
    expect(off.chosen).toEqual([]);
    TestBed.resetTestingModule();
    const on = await make({ recordingOn: true });
    on.radios()[1].click();
    await settle(on.fixture);
    expect(on.el.textContent).toContain('Nothing recorded in this tab yet');
  });

  it('lists this tab’s recordings, saying which can be shown and why an expired one can’t', async () => {
    const { el, radios, options, fixture } = await make({ recent: [fresh, oldSaved, old], recordingOn: true, saved: [oldSaved.id] });
    radios()[1].click();
    await settle(fixture);
    const list = el.querySelector('[role="listbox"]')!;
    expect(el.querySelector('.trigger')!.getAttribute('aria-expanded')).toBe('true');
    expect(el.querySelector('.trigger')!.getAttribute('aria-controls')).toBe(list.id);
    const [a, c, b] = options();
    expect(a.textContent).toContain('Ready to show.');
    expect(a.getAttribute('aria-disabled')).toBe('false');
    expect(c.textContent).toContain('this tab kept its own copy');
    expect(c.textContent).toContain('failed');
    expect(c.getAttribute('aria-disabled')).toBe('false');
    expect(b.textContent).toContain(`Expired: the server keeps recordings for ${SERVER_TRACE_MINUTES} minutes`);
    expect(b.getAttribute('aria-disabled')).toBe('true');
    // Focus starts on the first option that can be picked.
    expect(document.activeElement).toBe(a);
  });

  it('never offers an expired recording: clicking it does nothing', async () => {
    const { fixture, radios, options, chosen, el } = await make({ recent: [old, fresh], recordingOn: true });
    radios()[1].click();
    await settle(fixture);
    expect(document.activeElement).toBe(options()[1]);
    options()[0].click();
    await settle(fixture);
    expect(chosen).toEqual([]);
    expect(el.querySelector('[role="listbox"]')).not.toBeNull();
  });

  it('picks with the keyboard, skipping expired recordings', async () => {
    const { fixture, radios, options, chosen, key, el } = await make({ recent: [fresh, old, fresh2], recordingOn: true });
    radios()[1].click();
    await settle(fixture);
    expect(document.activeElement).toBe(options()[0]);
    await key(options()[0], 'ArrowDown');
    expect(document.activeElement).toBe(options()[2]);
    await key(options()[2], 'ArrowUp');
    expect(document.activeElement).toBe(options()[0]);
    await key(options()[0], 'End');
    expect(document.activeElement).toBe(options()[2]);
    await key(options()[2], 'Enter');
    expect(chosen).toEqual([fresh2.id]);
    expect(el.querySelector('[role="listbox"]')).toBeNull();
    expect(document.activeElement).toBe(el.querySelector('.trigger'));
  });

  it('closes on Escape and on a click elsewhere, without choosing', async () => {
    const { fixture, radios, options, chosen, key, el } = await make({ recent: [fresh], recordingOn: true });
    radios()[1].click();
    await settle(fixture);
    await key(options()[0], 'Escape');
    expect(el.querySelector('[role="listbox"]')).toBeNull();
    expect(document.activeElement).toBe(el.querySelector('.trigger'));
    await key(el.querySelector('.trigger')!, 'ArrowDown');
    expect(el.querySelector('[role="listbox"]')).not.toBeNull();
    document.body.click();
    await settle(fixture);
    expect(el.querySelector('[role="listbox"]')).toBeNull();
    expect(chosen).toEqual([]);
  });

  it('shows the chosen recording, and going back to the architecture clears it', async () => {
    const { radios, chosen, el, key } = await make({ recent: [fresh], selected: fresh.id, recordingOn: true });
    expect(radios().map((r) => r.getAttribute('aria-checked'))).toEqual(['false', 'true']);
    expect(el.querySelector('.trigger')!.textContent).toContain('Explanation');
    expect(el.querySelector('[role="listbox"]')).toBeNull();
    await key(el.querySelector('[role="radiogroup"]')!, 'ArrowLeft');
    expect(chosen).toEqual([null]);
    expect(radios()[0].getAttribute('aria-checked')).toBe('true');
  });
});
