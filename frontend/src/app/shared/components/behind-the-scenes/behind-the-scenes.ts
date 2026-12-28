import { Component, computed, inject, input, output, signal } from '@angular/core';
import { toObservable, toSignal } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, map, of, startWith, switchMap } from 'rxjs';
import { HoodMode } from '../../../features/under-the-hood/hood-mode';
import { TraceJourney } from '../../../features/under-the-hood/trace-journey';
import { TRACE_ID_PATTERN, Trace } from '../../../models/trace.model';
import { errorCode } from '../../../services/http-explanation-api';
import { TraceRegistry } from '../../../services/trace-registry';
import { TracesApi } from '../../../services/traces-api';

type Load =
  | { status: 'none' }
  | { status: 'loading' }
  | { status: 'ready'; trace: Trace; saved: boolean }
  | { status: 'gone' }
  | { status: 'error'; message: string };

/**
 * "What happened behind the scenes?" under an explanation, a quiz or a document answer: the
 * request's real journey, from its own execution trace. Recording is opt-in (off by default):
 * when this result wasn't recorded, the panel says so and offers to ask again with recording on.
 * It never shows another request's trace in its place.
 */
@Component({
  selector: 'app-behind-the-scenes',
  imports: [RouterLink, TraceJourney],
  template: `
    <section class="bts" [class.open]="open()">
      <button type="button" class="toggle" [attr.aria-expanded]="open()" (click)="open.set(!open())">
        <span class="chev" aria-hidden="true">{{ open() ? '▾' : '▸' }}</span>
        What happened behind the scenes?
        @if (id()) {
          <span class="pill">recorded</span>
        }
      </button>

      @if (open()) {
        <div class="body">
          @if (!id()) {
            @if (!registry.enabled()) {
              <p>
                Recording is off, so nothing was recorded for this {{ kind() }}. Explainify only
                records how a request was handled when you switch recording on.
              </p>
            } @else {
              <p>
                This {{ kind() }} was made before recording was switched on, so there is no record of
                how it was made.
              </p>
            }
            <p class="muted small">
              A recording keeps stage names, timings, counts, scores and error codes (never your
              text) in the server’s memory for 30 minutes, readable only from this browser.
            </p>
            <div class="actions">
              @if (!registry.enabled()) {
                <label class="switch">
                  <input type="checkbox" [checked]="registry.enabled()" (change)="registry.setEnabled(!registry.enabled())" />
                  Record how my requests are handled
                </label>
              }
              <button type="button" class="btn btn-secondary" (click)="again()">
                {{ registry.enabled() ? 'Ask again (it will be recorded)' : 'Switch recording on and ask again' }}
              </button>
            </div>
            <p class="muted small">Asking again sends a new request{{ kind() === 'answer' ? ' with the same question' : '' }}.</p>
          } @else {
            @let l = load();
            @switch (l.status) {
              @case ('loading') {
                <p class="muted" role="status">Loading the recording…</p>
              }
              @case ('gone') {
                <p>
                  This recording is no longer available: recordings last 30 minutes, are cleared when
                  the server restarts, and open only in the browser that made the request.
                </p>
              }
              @case ('error') {
                <p role="alert">Couldn’t load the recording: {{ l.message }}</p>
              }
              @case ('ready') {
                <div class="head">
                  <div class="mode" role="group" aria-label="Explanation level">
                    <button type="button" [class.active]="mode() === 'beginner'" [attr.aria-pressed]="mode() === 'beginner'" (click)="hood.set('beginner')">Beginner</button>
                    <button type="button" [class.active]="mode() === 'technical'" [attr.aria-pressed]="mode() === 'technical'" (click)="hood.set('technical')">Technical</button>
                  </div>
                  <a class="full" routerLink="/under-the-hood/journey" [queryParams]="{ trace: l.trace.traceId }">Open the full journey →</a>
                </div>
                @defer (on immediate) {
                  <app-trace-journey [trace]="l.trace" [browserMs]="browserMs()" [mode]="mode()" [saved]="l.saved" />
                } @placeholder {
                  <p class="muted" role="status">Preparing the journey…</p>
                }
              }
            }
          }
        </div>
      }
    </section>
  `,
  styles: `
    .bts { margin-top: var(--space-4); border: 1px solid var(--border); border-radius: var(--radius-lg); background: var(--surface); }
    .toggle { display: flex; align-items: center; gap: var(--space-2); width: 100%; padding: var(--space-3) var(--space-4); border: 0; background: none; color: var(--ink); font: inherit; font-weight: 600; text-align: left; cursor: pointer; border-radius: var(--radius-lg); }
    .toggle:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    .chev { color: var(--ink-muted); width: 1em; }
    .pill { margin-left: auto; padding: 1px var(--space-2); border-radius: 999px; font-size: var(--text-xs); font-weight: 600; background: var(--success-soft); color: var(--success); }
    .body { padding: 0 var(--space-4) var(--space-4); }
    .body > p { margin: 0 0 var(--space-3); font-size: var(--text-sm); }
    .actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-3); margin-bottom: var(--space-2); }
    .switch { display: inline-flex; align-items: center; gap: var(--space-2); font-size: var(--text-sm); }
    .head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: var(--space-3); margin-bottom: var(--space-4); }
    .mode { display: inline-flex; }
    .mode button { font: inherit; font-size: var(--text-xs); padding: 3px var(--space-3); border: 1px solid var(--border); background: var(--surface); color: var(--ink); cursor: pointer; }
    .mode button:first-child { border-radius: var(--radius-sm) 0 0 var(--radius-sm); }
    .mode button:last-child { border-radius: 0 var(--radius-sm) var(--radius-sm) 0; border-left: 0; }
    .mode button.active { background: var(--ink); color: var(--surface); border-color: var(--ink); }
    .full { font-size: var(--text-sm); font-weight: 600; }
    .small { font-size: var(--text-xs); }
  `,
})
export class BehindTheScenes {
  protected readonly registry = inject(TraceRegistry);
  protected readonly hood = inject(HoodMode);
  private readonly api = inject(TracesApi);

  /** The response object shown on the page (its trace is found through TraceRegistry). */
  readonly result = input<unknown>(null);
  /** A trace id known directly (e.g. a quiz), used when there is no response object to look up. */
  readonly traceId = input<string | null | undefined>(null);
  /** What the page shows, for the wording: explanation, quiz or answer. */
  readonly kind = input<'explanation' | 'quiz' | 'answer'>('explanation');
  /** "Ask again": the page repeats the request (recording is switched on first). */
  readonly askAgain = output<void>();

  protected readonly open = signal(false);
  protected readonly mode = this.hood.mode;

  protected readonly id = computed(() => {
    const id = this.traceId() ?? this.registry.idFor(this.result());
    return id && TRACE_ID_PATTERN.test(id) ? id : null;
  });
  protected readonly browserMs = computed(() => {
    const id = this.id();
    return id ? this.registry.browserMs(id) : null;
  });

  /** Fetched only once the panel is open, and only for this result's own trace. */
  protected readonly load = toSignal(
    toObservable(computed(() => (this.open() ? this.id() : null))).pipe(
      switchMap((id) => {
        if (!id) return of<Load>({ status: 'none' });
        return this.api.get(id).pipe(
          map((trace): Load => ({ status: 'ready', trace, saved: this.api.isSavedCopy(trace) })),
          startWith<Load>({ status: 'loading' }),
          catchError((err: unknown) =>
            of<Load>(
              errorCode(err) === 'trace_not_found'
                ? { status: 'gone' }
                : { status: 'error', message: err instanceof Error ? err.message : 'Something went wrong.' },
            ),
          ),
        );
      }),
    ),
    { initialValue: { status: 'none' } as Load },
  );

  protected again(): void {
    if (!this.registry.enabled()) this.registry.setEnabled(true);
    this.askAgain.emit();
  }
}
