import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { HomePage } from './home-page';

describe('HomePage', () => {
  async function setup() {
    TestBed.configureTestingModule({ imports: [HomePage], providers: [provideRouter([])] });
    const router = TestBed.inject(Router);
    const navigate = vi.spyOn(router, 'navigate').mockResolvedValue(true);
    const fixture = TestBed.createComponent(HomePage);
    await fixture.whenStable();
    return { fixture, el: fixture.nativeElement as HTMLElement, navigate };
  }

  it('shows a validation error and does not navigate when the topic is empty', async () => {
    const { fixture, el, navigate } = await setup();
    el.querySelector<HTMLButtonElement>('button[type=submit]')!.click();
    await fixture.whenStable();
    expect(el.querySelector('#topic-error')?.textContent).toContain('Enter a topic');
    expect(navigate).not.toHaveBeenCalled();
  });

  it('navigates with the trimmed topic and chosen style', async () => {
    const { fixture, el, navigate } = await setup();
    const input = el.querySelector<HTMLInputElement>('#topic')!;
    input.value = '  Black holes ';
    input.dispatchEvent(new Event('input'));
    el.querySelector<HTMLInputElement>('input[value=eli5]')!.click();
    el.querySelector<HTMLButtonElement>('button[type=submit]')!.click();
    await fixture.whenStable();
    expect(navigate).toHaveBeenCalledWith(['/explain'], {
      queryParams: { topic: 'Black holes', style: 'eli5' },
    });
  });

  it('keeps the question form as the focus: one primary action, and says what happens next', async () => {
    const { el } = await setup();
    expect(el.querySelector('h1')?.textContent).toContain('Understand anything.');
    expect(el.querySelectorAll('.btn-primary').length).toBe(1);
    const next = el.querySelector('#what-next')!;
    expect(next.textContent).toContain('explanation, an analogy, a real example and a quick quiz');
    expect(el.querySelector('#topic')!.getAttribute('aria-describedby')).toBe('what-next');
    // The form comes before the other ways to learn.
    const form = el.querySelector('form.ask')!;
    const more = el.querySelector('section.more')!;
    expect(form.compareDocumentPosition(more) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('explains a suggested topic in one tap, with the chosen style', async () => {
    const { fixture, el, navigate } = await setup();
    const chips = [...el.querySelectorAll<HTMLButtonElement>('.chips .chip')];
    expect(chips.map((c) => c.textContent?.trim())).toContain('How does ChatGPT work?');
    expect(chips.map((c) => c.textContent?.trim())).toContain('How neural networks learn');
    chips[0].click();
    await fixture.whenStable();
    expect(navigate).toHaveBeenCalledWith(['/explain'], {
      queryParams: { topic: 'How does ChatGPT work?', style: 'simple' },
    });
  });

  it('offers exactly two other ways to learn: your documents and How AI works', async () => {
    const { el } = await setup();
    const links = [...el.querySelectorAll<HTMLAnchorElement>('.more-links a')];
    expect(
      links.map((a) => [a.querySelector('strong')?.textContent, a.getAttribute('href')]),
    ).toEqual([
      ['Your own notes', '/documents'],
      ['How AI works, from zero', '/under-the-hood/concepts'],
    ]);
  });
});
