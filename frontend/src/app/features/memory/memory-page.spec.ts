import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Subject } from 'rxjs';
import { MemoryState } from '../../models/memory.model';
import { MemoryApi } from '../../services/memory-api';
import { FakeMemoryApi } from '../../services/testing/fake-memory-api';
import { MemoryPage } from './memory-page';

describe('MemoryPage', () => {
  async function setup(memory: FakeMemoryApi | null = new FakeMemoryApi()) {
    TestBed.configureTestingModule({
      imports: [MemoryPage],
      providers: [provideRouter([]), ...(memory ? [{ provide: MemoryApi, useValue: memory }] : [])],
    });
    const fixture = TestBed.createComponent(MemoryPage);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    const button = (text: string) =>
      [...el.querySelectorAll<HTMLButtonElement>('button')].find((b) =>
        b.textContent?.includes(text),
      )!;
    return { fixture, memory, el, button, stable: () => fixture.whenStable() };
  }

  it('shows loading, then an empty memory that is off', async () => {
    const memory = new FakeMemoryApi();
    memory.memoryResult = new Subject<MemoryState>();
    const { el, stable } = await setup(memory);
    expect(el.textContent).toContain('Loading your memory');
    memory.memoryResult.next(memory.state);
    await stable();
    expect(el.textContent).toContain('Long-term memory is off');
    expect(el.textContent).toContain('Nothing saved yet');
    expect(el.querySelector('form.add')).toBeNull(); // nothing can be added while it's off
    expect(el.textContent).toContain('24 hours');
  });

  it('shows an error with retry', async () => {
    const memory = new FakeMemoryApi();
    memory.failMemory = new Error('Can’t reach the database.');
    const { el, button, stable } = await setup(memory);
    expect(el.querySelector('[role=alert]')?.textContent).toContain('Can’t reach the database.');
    memory.failMemory = null;
    button('Try again').click();
    await stable();
    expect(el.textContent).toContain('Long-term memory is off');
  });

  it('turns memory on, adds, edits and deletes a preference', async () => {
    const { el, memory, button, stable } = await setup();
    const toggle = el.querySelector<HTMLInputElement>('.switch input')!;
    toggle.checked = true;
    toggle.dispatchEvent(new Event('change'));
    await stable();
    expect(memory!.state.memoryEnabled).toBe(true);
    expect(el.textContent).toContain('Memory is on.');

    const value = el.querySelector<HTMLInputElement>('#new-value')!;
    value.value = 'examples from cooking';
    value.dispatchEvent(new Event('input'));
    await stable();
    button('Save').click();
    await stable();
    expect(memory!.added).toEqual([['learning_preference', 'examples from cooking']]);
    expect(el.textContent).toContain('How I like to learn');
    expect(el.textContent).toContain('examples from cooking');

    button('Edit').click();
    await stable();
    const edit = el.querySelector<HTMLInputElement>('form.inline input')!;
    edit.value = 'examples from football';
    edit.dispatchEvent(new Event('input'));
    el.querySelector<HTMLFormElement>('form.inline')!.dispatchEvent(new Event('submit'));
    await stable();
    expect(el.textContent).toContain('examples from football');

    el.querySelector<HTMLButtonElement>('[aria-label="Delete examples from football"]')!.click();
    await stable();
    expect(memory!.state.preferences).toEqual([]);
    expect(el.textContent).toContain('Nothing saved yet');
  });

  it('clear all and forget me ask first', async () => {
    const memory = new FakeMemoryApi();
    memory.state.memoryEnabled = true;
    memory.state.preferences = [
      { id: 1, kind: 'studying', value: 'gravity', createdAt: '', updatedAt: '' },
    ];
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false);
    const { el, button, stable } = await setup(memory);
    button('Delete all preferences').click();
    expect(memory.state.preferences.length).toBe(1); // cancelled
    confirm.mockReturnValue(true);
    button('Forget me').click();
    await stable();
    expect(memory.state.preferences).toEqual([]);
    expect(el.textContent).toContain('Everything was deleted');
    confirm.mockRestore();
  });

  it('says so when this build has no memory', async () => {
    const { el } = await setup(null);
    expect(el.textContent).toContain('Memory isn’t available');
  });
});
