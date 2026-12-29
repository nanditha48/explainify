import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { App } from './app';

describe('App shell', () => {
  it('renders the brand, the header and no development phase label', async () => {
    TestBed.configureTestingModule({ imports: [App], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.brand-name')?.textContent).toContain('Explainify');
    expect(el.querySelector('app-site-header nav[aria-label="Main"]')).not.toBeNull();
    expect(el.textContent).not.toContain('Phase 4');
    expect(el.querySelector('a.skip-link')?.getAttribute('href')).toBe('#main');
  });
});
