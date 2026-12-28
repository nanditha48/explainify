import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { App } from './app';

describe('App shell', () => {
  it('renders the brand and a phase label', async () => {
    TestBed.configureTestingModule({ imports: [App], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.brand-name')?.textContent).toContain('Explainify');
    expect(el.textContent).toContain('Phase 4 · Hybrid RAG');
  });

  it('navigates to Learn, Documents and Under the Hood, with Memory as a secondary link', async () => {
    TestBed.configureTestingModule({ imports: [App], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const links = [...(fixture.nativeElement as HTMLElement).querySelectorAll<HTMLAnchorElement>('nav a')];
    expect(links.map((a) => [a.textContent?.trim(), a.getAttribute('href')])).toEqual([
      ['Learn', '/'],
      ['Documents', '/documents'],
      ['Under the Hood', '/under-the-hood'],
      ['Memory', '/memory'],
    ]);
    expect(links.at(-1)!.classList).toContain('secondary');
  });
});
