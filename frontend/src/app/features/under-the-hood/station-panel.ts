import { Component, computed, inject, input } from '@angular/core';
import { RouterLink } from '@angular/router';
import { MetaValue, TraceSpan } from '../../models/trace.model';
import { Catalogue, entryForCodeRef } from '../learn/catalogue';
import { beginnerFacts, fmtMeta, fmtMs } from './format';
import { Journey, Station } from './journey';
import { KIND_LABEL, ordinal, stationInfo, stationLabel } from './journey-text';
import { ExplainMode, errorText, stageLabel } from './stage-catalogue';

/**
 * Details of one station: what this kind of stage does (general text), then what happened in
 * THIS run, read from its span and the spans inside it. A value the trace didn't record is not
 * shown; there is no fallback text that could pass for a measurement.
 */
@Component({
  selector: 'app-station-panel',
  imports: [RouterLink],
  template: `
    @let s = station();
    @if (s) {
      <div class="panel" [class]="'panel tone-' + s.tone">
        <p class="kind">{{ kindLabel[s.kind] }}{{ s.run > 1 ? ' · ' + ordinal(s.run) + ' time' : '' }}</p>
        <h3>{{ title() }}</h3>
        @if (info(); as i) {
          <p class="about">{{ mode() === 'beginner' ? i.beginner : i.technical }}</p>
        } @else {
          <p class="about muted">No description for this stage yet; it is shown under its recorded name.</p>
        }

        <h4>In this run</h4>
        @if (s.kind === 'browser') {
          @if (journey().outsideServerMs !== null) {
            <p>
              Your browser measured {{ fmt(journey().outsideServerMs! + journey().trace.durationMs) }} from
              sending the request to receiving the answer; the server’s own trace covers
              {{ fmt(journey().trace.durationMs) }} of that.
            </p>
          }
        } @else {
          <ul class="facts">
            <li>{{ s.span!.durationMs === 0 ? 'Recorded as an instant step' : 'Took ' + fmt(s.endMs - s.startMs) }}, starting {{ fmt(s.startMs) }} into the request.</li>
            @if (s.span!.status === 'error') {
              <li class="bad">Failed: {{ mode() === 'technical' ? s.span!.error?.code : errorText(s.span!.error?.code ?? '') }}</li>
            }
            @if (s.tries.length) {
              <li>
                The language model was asked {{ s.tries.length === 1 ? 'once' : s.tries.length + ' times' }}
                @if (failedTries() > 0) {
                  ({{ failedTries() }} {{ failedTries() === 1 ? 'reply was' : 'replies were' }} unusable)
                }.
              </li>
            }
            @if (mode() === 'beginner') {
              @for (f of facts(); track $index) {
                <li>{{ f }}</li>
              }
            }
          </ul>

          @if (mode() === 'technical') {
            @if (metaRows(s.span!).length) {
              <table class="meta">
                <caption class="visually-hidden">Recorded values</caption>
                @for (row of metaRows(s.span!); track row[0]) {
                  <tr><th scope="row">{{ row[0] }}</th><td>{{ row[1] }}</td></tr>
                }
              </table>
            }
            @if (s.span!.codeRef) {
              <p class="code">code_ref <code>{{ s.span!.codeRef }}</code></p>
            }
          }

          @if (s.span!.codeRef) {
            @if (codeEntry(); as id) {
              <p class="code-link">
                <a [routerLink]="['/under-the-hood/code', id]">In our code</a>:
                {{ mode() === 'beginner' ? 'the function that ran for this stage' : 'walkthrough of ' + s.span!.codeRef }}
              </p>
            } @else if (catalogue.map()) {
              <p class="code-link muted">No code walkthrough for this stage yet.</p>
            }
          }

          @if (s.inner.length) {
            <h4>Inside this stage</h4>
            <ul class="inner">
              @for (x of s.inner; track x.id) {
                <li [class.bad]="x.status === 'error'">
                  <span>{{ stageLabel(x.name, mode()) }}</span>
                  <span class="muted">{{ x.durationMs === 0 ? 'instant' : fmt(x.durationMs) }}{{ x.status === 'error' ? ' · failed' : '' }}</span>
                </li>
              }
            </ul>
          }
        }
      </div>
    } @else {
      <p class="hint muted">Select a stage on the line to see what it did in this request.</p>
    }
  `,
  styles: `
    :host { display: block; }
    .panel { padding: var(--space-4); border: 1px solid var(--border); border-radius: var(--radius-md); background: var(--surface); }
    .panel.tone-attention { border-color: var(--warning-ink); }
    .panel.tone-error { border-color: var(--error); }
    .kind { margin: 0; font-size: var(--text-xs); text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); }
    h3 { margin: var(--space-1) 0 var(--space-2); font-size: var(--text-lg); }
    h4 { margin: var(--space-4) 0 var(--space-2); font-size: var(--text-sm); }
    .about { margin: 0; font-size: var(--text-sm); }
    .facts, .inner { margin: 0; padding-left: 1.1em; font-size: var(--text-sm); }
    .facts li + li { margin-top: 4px; }
    .inner { list-style: none; padding: 0; }
    .inner li { display: flex; justify-content: space-between; gap: var(--space-3); padding: 3px 0; border-bottom: 1px solid var(--border); }
    .bad { color: var(--error); }
    .meta { width: 100%; margin-top: var(--space-3); border-collapse: collapse; font-size: var(--text-xs); }
    .meta th { text-align: left; font-weight: 600; padding: 2px var(--space-2) 2px 0; vertical-align: top; white-space: nowrap; }
    .meta td { padding: 2px 0; overflow-wrap: anywhere; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .code { margin: var(--space-3) 0 0; font-size: var(--text-xs); overflow-wrap: anywhere; }
    .hint { margin: 0; font-size: var(--text-sm); }
    .code-link { margin: var(--space-3) 0 0; font-size: var(--text-sm); overflow-wrap: anywhere; }
    .muted { color: var(--ink-muted); }
  `,
})
export class StationPanel {
  readonly journey = input.required<Journey>();
  readonly station = input<Station | null>(null);
  readonly mode = input<ExplainMode>('beginner');

  protected readonly catalogue = inject(Catalogue);
  protected readonly kindLabel = KIND_LABEL;
  protected readonly ordinal = ordinal;
  protected readonly fmt = fmtMs;
  protected readonly errorText = errorText;
  protected readonly stageLabel = stageLabel;

  protected readonly title = computed(() => {
    const s = this.station();
    return s ? stationLabel(s, this.mode()) : '';
  });
  protected readonly info = computed(() => {
    const s = this.station();
    return s ? stationInfo(s) : null;
  });
  /** The catalogue entry for the code this stage's span names (its code_ref), if there is one. */
  protected readonly codeEntry = computed(() => {
    const map = this.catalogue.map();
    const ref = this.station()?.span?.codeRef ?? null;
    return map ? entryForCodeRef(map, ref) : null;
  });

  constructor() {
    void this.catalogue.loadMap().catch(() => undefined);
  }

  protected readonly failedTries = computed(() => this.station()?.tries.filter((t) => t.status === 'error').length ?? 0);

  /** Plain sentences from the station's span and the spans inside it, without repeats. */
  protected readonly facts = computed(() => {
    const s = this.station();
    if (!s?.span) return [];
    const out = [...beginnerFacts(s.span), ...s.inner.flatMap((x) => beginnerFacts(x))];
    return [...new Set(out)];
  });

  protected metaRows(span: TraceSpan): [string, string][] {
    return Object.entries(span.meta).map(([k, v]: [string, MetaValue]) => [k, fmtMeta(v)]);
  }
}
