import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { SiteHeader, sectionOf } from './site-header';

@Component({ template: '' })
class Blank {}

async function setup(url = '/') {
  TestBed.configureTestingModule({
    imports: [SiteHeader],
    providers: [provideRouter([{ path: '**', component: Blank }])],
  });
  const fixture = TestBed.createComponent(SiteHeader);
  await TestBed.inject(Router).navigateByUrl(url);
  await fixture.whenStable();
  fixture.detectChanges();
  return { fixture, el: fixture.nativeElement as HTMLElement };
}

describe('sectionOf', () => {
  it('puts result pages under Learn and concepts under How AI works', () => {
    expect(sectionOf('/')).toBe('learn');
    expect(sectionOf('/explain?topic=x&style=simple')).toBe('learn');
    expect(sectionOf('/explainer')).toBeNull();
    expect(sectionOf('/documents?doc=3')).toBe('documents');
    expect(sectionOf('/under-the-hood/concepts')).toBe('ai');
    expect(sectionOf('/under-the-hood/concepts/rag?layer=code')).toBe('ai');
    expect(sectionOf('/how-ai-works')).toBe('ai');
    expect(sectionOf('/how-ai-works/paths#path-2')).toBe('ai');
    expect(sectionOf('/how-ai-works/rag?layer=code')).toBe('ai');
    expect(sectionOf('/playground/tokens')).toBe('ai');
    expect(sectionOf('/under-the-hood')).toBe('hood');
    expect(sectionOf('/under-the-hood/journey?trace=t')).toBe('hood');
    expect(sectionOf('/under-the-hood/code/rag.verify-draft')).toBe('hood');
    expect(sectionOf('/memory')).toBe('memory');
    expect(sectionOf('/nowhere')).toBeNull();
  });
});

describe('SiteHeader', () => {
  it('lists Learn first as the primary link, then Documents, How AI works, Under the Hood, and Memory apart', async () => {
    const { el } = await setup();
    const links = [...el.querySelectorAll<HTMLAnchorElement>('nav.nav a')];
    expect(links.map((a) => [a.textContent?.trim(), a.getAttribute('href')])).toEqual([
      ['Learn', '/'],
      ['Documents', '/documents'],
      ['How AI works', '/how-ai-works'],
      ['Under the Hood', '/under-the-hood'],
      ['Memory', '/memory'],
    ]);
    expect(links[0].classList).toContain('primary');
    expect(links.at(-1)!.classList).toContain('memory');
  });

  it('keeps Learn marked as the current page on a result page', async () => {
    const { el } = await setup('/explain?topic=Black%20holes&style=simple');
    const current = el.querySelectorAll('nav.nav a[aria-current="page"]');
    expect([...current].map((a) => a.textContent?.trim())).toEqual(['Learn']);
    expect(current[0].classList).toContain('active');
  });

  it('marks exactly one section current: concepts belong to How AI works, not Under the Hood', async () => {
    const { el } = await setup('/how-ai-works/embeddings');
    const current = [...el.querySelectorAll('nav.nav a[aria-current="page"]')].map((a) =>
      a.textContent?.trim(),
    );
    expect(current).toEqual(['How AI works']);
  });

  it('opens a menu sheet with every link, and closes it on Escape, returning focus', async () => {
    const { fixture, el } = await setup('/memory');
    const button = el.querySelector<HTMLButtonElement>('.menu-button')!;
    expect(button.getAttribute('aria-expanded')).toBe('false');
    expect(el.querySelector('#site-menu')).toBeNull();
    button.click();
    fixture.detectChanges();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    const items = [...el.querySelectorAll('#site-menu a')].map((a) => a.textContent?.trim());
    expect(items).toEqual(['Learn', 'Documents', 'How AI works', 'Under the Hood', 'Memory']);
    expect(el.querySelector('#site-menu a[aria-current="page"]')?.textContent?.trim()).toBe(
      'Memory',
    );
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    fixture.detectChanges();
    expect(el.querySelector('#site-menu')).toBeNull();
    expect(document.activeElement).toBe(button);
  });

  it('closes the menu after navigating', async () => {
    const { fixture, el } = await setup('/');
    el.querySelector<HTMLButtonElement>('.menu-button')!.click();
    fixture.detectChanges();
    await TestBed.inject(Router).navigateByUrl('/documents');
    await fixture.whenStable();
    fixture.detectChanges();
    expect(el.querySelector('#site-menu')).toBeNull();
  });

  const active = (el: HTMLElement, scope: string) =>
    [...el.querySelectorAll(`${scope} .active`)].map((a) => a.textContent?.trim());

  for (const [url, label] of [
    ['/documents', 'Documents'],
    ['/how-ai-works/rag', 'How AI works'],
    ['/how-ai-works/paths', 'How AI works'],
    ['/under-the-hood', 'Under the Hood'],
    ['/memory', 'Memory'],
  ] as const) {
    it(`shows only ${label} as active on ${url}, on wide and narrow headers`, async () => {
      const { el } = await setup(url);
      expect(active(el, 'nav.nav')).toEqual([label]);
      // Narrow header: Learn is a plain link, and the menu button names the current section.
      const learn = el.querySelector('.compact a')!;
      expect(learn.classList).not.toContain('active');
      expect(learn.getAttribute('aria-current')).toBeNull();
      const button = el.querySelector<HTMLButtonElement>('.menu-button')!;
      expect(button.classList).toContain('active');
      expect(button.textContent?.trim()).toBe(label);
      expect(button.getAttribute('aria-label')).toBe(`Menu (you are in ${label})`);
      expect(active(el, '.compact')).toEqual([label]);
    });
  }

  it('shows only Learn as active on Learn, with a plain Menu button', async () => {
    const { el } = await setup('/explain?topic=x');
    expect(active(el, 'nav.nav')).toEqual(['Learn']);
    expect(active(el, '.compact')).toEqual(['Learn']);
    const button = el.querySelector<HTMLButtonElement>('.menu-button')!;
    expect(button.textContent?.trim()).toBe('Menu');
    expect(button.getAttribute('aria-label')).toBeNull();
  });

  it('shows nothing as active on a page outside the sections', async () => {
    const { el } = await setup('/somewhere-else');
    expect(active(el, 'nav.nav')).toEqual([]);
    expect(active(el, '.compact')).toEqual([]);
  });
});
