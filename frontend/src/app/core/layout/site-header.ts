import { Component, ElementRef, computed, inject, signal, viewChild } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { NavigationEnd, Router, RouterLink } from '@angular/router';
import { filter, map } from 'rxjs';

/** The site's sections, in the order the header shows them. */
export type Section = 'learn' | 'documents' | 'ai' | 'hood' | 'memory';

export interface NavItem {
  section: Section;
  label: string;
  link: string;
}

/**
 * Learn is the product; Documents applies it to your own files; How AI works teaches AI from zero;
 * Under the Hood shows how Explainify itself is built. Memory is a setting, so it sits apart.
 * (Until the concepts get their own route, How AI works opens the concepts overview.)
 */
export const NAV: readonly NavItem[] = [
  { section: 'learn', label: 'Learn', link: '/' },
  { section: 'documents', label: 'Documents', link: '/documents' },
  { section: 'ai', label: 'How AI works', link: '/under-the-hood/concepts' },
  { section: 'hood', label: 'Under the Hood', link: '/under-the-hood' },
];
export const MEMORY: NavItem = { section: 'memory', label: 'Memory', link: '/memory' };

/** Which section a URL belongs to (null for none). A result page (/explain) is part of Learn. */
export function sectionOf(url: string): Section | null {
  const path = url.split(/[?#]/)[0].replace(/\/+$/, '') || '/';
  const under = (prefix: string) => path === prefix || path.startsWith(prefix + '/');
  if (path === '/' || under('/explain')) return 'learn';
  if (under('/documents')) return 'documents';
  if (under('/under-the-hood/concepts') || under('/how-ai-works') || under('/playground'))
    return 'ai';
  if (under('/under-the-hood')) return 'hood';
  if (under('/memory')) return 'memory';
  return null;
}

@Component({
  selector: 'app-site-header',
  imports: [RouterLink],
  host: { '(document:keydown.escape)': 'closeMenu(true)' },
  template: `
    <header class="site-header" [class.elsewhere]="!!elsewhere()">
      <div class="container header-inner">
        <a routerLink="/" class="brand" aria-label="Explainify home">
          <span class="brand-mark" aria-hidden="true">E</span>
          <span class="brand-name">Explainify</span>
        </a>

        <nav class="nav" aria-label="Main">
          @for (item of nav; track item.section) {
            <a
              [routerLink]="item.link"
              [class.primary]="item.section === 'learn'"
              [class.active]="current() === item.section"
              [attr.aria-current]="current() === item.section ? 'page' : null"
              >{{ item.label }}</a
            >
          }
          <a
            [routerLink]="memory.link"
            class="memory"
            [class.active]="current() === 'memory'"
            [attr.aria-current]="current() === 'memory' ? 'page' : null"
            ><svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M4 2.5h8v11L8 10.6 4 13.5z" /></svg
            >{{ memory.label }}</a
          >
        </nav>

        <div class="compact">
          <a
            routerLink="/"
            class="primary"
            [class.active]="current() === 'learn'"
            [attr.aria-current]="current() === 'learn' ? 'page' : null"
            >Learn</a
          >
          <button
            #menuButton
            type="button"
            class="menu-button"
            aria-controls="site-menu"
            [class.active]="!!elsewhere()"
            [attr.aria-label]="elsewhere() ? 'Menu (you are in ' + elsewhere() + ')' : null"
            [attr.aria-expanded]="menuOpen()"
            (click)="menuOpen.set(!menuOpen())"
          >
            <span class="bars" aria-hidden="true"><span></span><span></span><span></span></span>
            {{ elsewhere() ?? 'Menu' }}
          </button>
        </div>
      </div>

      @if (menuOpen()) {
        <nav id="site-menu" class="sheet" aria-label="Main">
          <div class="container">
            @for (item of nav; track item.section) {
              <a
                [routerLink]="item.link"
                [class.primary]="item.section === 'learn'"
                [class.active]="current() === item.section"
                [attr.aria-current]="current() === item.section ? 'page' : null"
                (click)="closeMenu()"
                >{{ item.label }}</a
              >
            }
            <a
              [routerLink]="memory.link"
              class="memory"
              [class.active]="current() === 'memory'"
              [attr.aria-current]="current() === 'memory' ? 'page' : null"
              (click)="closeMenu()"
              >{{ memory.label }}</a
            >
          </div>
        </nav>
      }
    </header>
  `,
  styleUrl: './site-header.scss',
})
export class SiteHeader {
  private readonly router = inject(Router);
  protected readonly nav = NAV;
  protected readonly memory = MEMORY;
  protected readonly menuOpen = signal(false);
  private readonly menuButton = viewChild<ElementRef<HTMLButtonElement>>('menuButton');

  private readonly url = toSignal(
    this.router.events.pipe(
      filter((e): e is NavigationEnd => e instanceof NavigationEnd),
      map((e) => {
        this.menuOpen.set(false);
        return e.urlAfterRedirects;
      }),
    ),
    { initialValue: this.router.url },
  );
  protected readonly current = computed(() => sectionOf(this.url()));
  /**
   * On a phone the header shows Learn and the Menu button. When the current section is not Learn,
   * the button carries that section's name and the active style, so exactly one item looks current.
   */
  protected readonly elsewhere = computed(() => {
    const c = this.current();
    if (c === null || c === 'learn') return null;
    return [...NAV, MEMORY].find((i) => i.section === c)!.label;
  });

  protected closeMenu(returnFocus = false): void {
    if (!this.menuOpen()) return;
    this.menuOpen.set(false);
    if (returnFocus) this.menuButton()?.nativeElement.focus();
  }
}
