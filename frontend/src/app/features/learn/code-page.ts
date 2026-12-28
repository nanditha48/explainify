import { Component, computed, inject, input } from '@angular/core';
import { toObservable, toSignal } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, from, map, of, startWith, switchMap } from 'rxjs';
import { HoodMode } from '../under-the-hood/hood-mode';
import { ExplainMode } from '../under-the-hood/stage-catalogue';
import { Catalogue } from './catalogue';
import { CodeEntry } from './catalogue.model';
import { CodePanel } from './code-panel';

type State = { status: 'loading' } | { status: 'missing' } | { status: 'error' } | { status: 'ready'; entry: CodeEntry };

/** One catalogued piece of code, on its own page (/under-the-hood/code/:entryId). */
@Component({
  selector: 'app-code-page',
  imports: [RouterLink, CodePanel],
  template: `
    <div class="container page">
      <header class="page-header">
        <div>
          <p class="eyebrow"><a routerLink="/under-the-hood">Under the Hood</a> · In our code</p>
          @if (entry(); as e) {
            <h1><code>{{ e.title }}</code></h1>
          } @else {
            <h1>In our code</h1>
          }
        </div>
        <div class="mode" role="group" aria-label="Explanation level">
          <button type="button" [class.active]="mode() === 'beginner'" [attr.aria-pressed]="mode() === 'beginner'" (click)="setMode('beginner')">Beginner</button>
          <button type="button" [class.active]="mode() === 'technical'" [attr.aria-pressed]="mode() === 'technical'" (click)="setMode('technical')">Technical</button>
        </div>
      </header>

      @let s = state();
      @switch (s.status) {
        @case ('loading') {
          <div class="card" aria-busy="true"><p class="muted" role="status">Loading the code…</p></div>
        }
        @case ('missing') {
          <section class="card" role="alert">
            <h2>No walkthrough with this name</h2>
            <p>
              Only code that has been catalogued, with its exact lines and commit, can be shown here; there’s no entry
              called <code>{{ entryId() }}</code>.
            </p>
            <a routerLink="/under-the-hood" class="btn btn-secondary">Back to the map</a>
          </section>
        }
        @case ('error') {
          <section class="card" role="alert"><p>Couldn’t load this code walkthrough. Reloading the page usually fixes this.</p></section>
        }
        @case ('ready') {
          <section class="card">
            <app-code-panel [entry]="s.entry" [mode]="mode()" />
          </section>
          @if (s.entry.usedBy.components.length || s.entry.usedBy.concepts.length) {
            <section class="card used">
              @if (s.entry.usedBy.components.length) {
                <div>
                  <h2 class="card-eyebrow">Part of</h2>
                  <ul>
                    @for (c of s.entry.usedBy.components; track c) {
                      <li><a routerLink="/under-the-hood" [queryParams]="{ component: c }">{{ componentName(c) }}</a></li>
                    }
                  </ul>
                </div>
              }
              @if (s.entry.usedBy.concepts.length) {
                <div>
                  <h2 class="card-eyebrow">Explained in</h2>
                  <ul>
                    @for (k of s.entry.usedBy.concepts; track k) {
                      <li><a [routerLink]="['/under-the-hood/concepts', k]" [queryParams]="{ layer: 'code' }">{{ conceptTitle(k) }}</a></li>
                    }
                  </ul>
                </div>
              }
            </section>
          }
        }
      }
    </div>
  `,
  styles: `
    .page { display: grid; gap: var(--space-6); }
    .page-header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: var(--space-4); }
    h1 { margin: 0; font-size: var(--text-2xl); overflow-wrap: anywhere; }
    h1 code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; }
    .eyebrow { margin: 0 0 var(--space-1); font-size: var(--text-xs); font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }
    .mode { display: inline-flex; padding: 3px; border: 1px solid var(--border); border-radius: 999px; background: var(--surface); }
    .mode button { min-height: 36px; padding: 0 var(--space-4); border: 0; border-radius: 999px; background: none; font: inherit; font-size: var(--text-sm); font-weight: 600; color: var(--ink-muted); cursor: pointer; }
    .mode button.active { background: var(--accent); color: var(--accent-ink); }
    .muted { color: var(--ink-muted); }
    .used { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: var(--space-4); }
    .used ul { margin: 0; padding-left: 1.1em; font-size: var(--text-sm); }
  `,
})
export class CodePage {
  private readonly catalogue = inject(Catalogue);
  private readonly hoodMode = inject(HoodMode);
  protected readonly mode = this.hoodMode.mode;

  /** :entryId, bound by withComponentInputBinding(). */
  readonly entryId = input<string>('');

  protected readonly state = toSignal(
    toObservable(this.entryId).pipe(
      switchMap((id) =>
        from(this.catalogue.entry(id)).pipe(
          map((entry): State => (entry ? { status: 'ready', entry } : { status: 'missing' })),
          startWith<State>({ status: 'loading' }),
          catchError(() => of<State>({ status: 'error' })),
        ),
      ),
    ),
    { initialValue: { status: 'loading' } as State },
  );
  protected readonly entry = computed(() => {
    const s = this.state();
    return s.status === 'ready' ? s.entry : null;
  });

  constructor() {
    void this.catalogue.loadMap().catch(() => undefined);
  }

  protected setMode(mode: ExplainMode): void {
    this.hoodMode.set(mode);
  }

  protected componentName(id: string): string {
    return this.catalogue.map()?.components.find((c) => c.id === id)?.name ?? id;
  }

  protected conceptTitle(id: string): string {
    return this.catalogue.map()?.concepts.find((c) => c.id === id)?.title ?? id;
  }
}
