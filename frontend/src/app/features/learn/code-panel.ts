import { Component, computed, input } from '@angular/core';
import { RouterLink } from '@angular/router';
import { Provenance } from '../../shared/components/provenance/provenance';
import { ExplainMode } from '../under-the-hood/stage-catalogue';
import { short } from './catalogue';
import { CodeEntry, CodeNote } from './catalogue.model';
import { Parts, RichText } from './rich-text';

const LANGUAGE: Record<CodeEntry['language'], string> = { python: 'Python', typescript: 'TypeScript', sql: 'SQL' };

/**
 * One catalogued piece of Explainify's source: the exact lines of the committed file, the commit
 * and blob they came from, notes pinned to real lines, and who calls it (by static analysis).
 * The lines are the generator's copy of the committed file; nothing here reads files at runtime.
 */
@Component({
  selector: 'app-code-panel',
  imports: [RouterLink, Provenance, Parts, RichText],
  template: `
    @let e = entry();
    <article class="code-panel" [attr.aria-labelledby]="'code-' + e.id">
      <header>
        <div class="head">
          <h3 [id]="'code-' + e.id"><code>{{ e.title }}</code></h3>
          <app-provenance kind="code" [detail]="'commit ' + shortCommit()" />
        </div>
        <p class="where">
          <span class="file">{{ e.file }}</span>
          · lines {{ e.startLine }}–{{ e.endLine }} · {{ language() }}
        </p>
        <details class="version">
          <summary>Which version is this?</summary>
          <p>
            These are lines {{ e.startLine }}–{{ e.endLine }} of <code>{{ e.file }}</code> exactly as committed in
            <code [attr.title]="e.commit">{{ shortCommit() }}</code>, the last commit that changed this file. The file’s
            git blob hash is <code [attr.title]="e.blobSha">{{ shortBlob() }}</code>.
          </p>
          <p class="muted">
            When the catalogue was generated, the file at that commit, at <code>HEAD</code> and on disk had this same
            blob hash, and the lines were compared with <code>git show</code>. If the file changes, the catalogue check
            fails until the catalogue is regenerated.
          </p>
          <dl>
            <dt>commit</dt><dd><code>{{ e.commit }}</code></dd>
            <dt>blob</dt><dd><code>{{ e.blobSha }}</code></dd>
          </dl>
        </details>
      </header>

      @if (e.inputs.length || e.outputs.length) {
        <div class="io">
          @if (e.inputs.length) {
            <div><h4>Takes</h4><app-rich-text [blocks]="e.inputs" /></div>
          }
          @if (e.outputs.length) {
            <div><h4>Gives back</h4><app-rich-text [blocks]="e.outputs" /></div>
          }
        </div>
      }

      <div class="source" role="region" [attr.aria-label]="'Source of ' + e.title" tabindex="0">
        <table>
          <tbody>
            @for (line of e.lines; track $index) {
              @let no = e.startLine + $index;
              @let marks = noteAt().get(no) ?? [];
              <tr [class.noted]="marks.length > 0">
                <td class="no" aria-hidden="true">{{ no }}</td>
                <td class="mark">
                  @for (m of marks; track m.n) {
                    <span class="badge" [attr.aria-label]="'Note ' + m.n">{{ m.n }}</span>
                  }
                </td>
                <td class="text"><code>@for (t of line; track $index) {<span [class]="t[0] ? 't-' + t[0] : null">{{ t[1] }}</span>}</code></td>
              </tr>
            }
          </tbody>
        </table>
      </div>

      @if (e.notes.length) {
        <ol class="notes">
          @for (n of e.notes; track n.n) {
            <li>
              <span class="badge" aria-hidden="true">{{ n.n }}</span>
              <span class="line">line {{ n.line }}</span>
              <span><app-parts [parts]="mode() === 'beginner' ? n.beginner : n.technical" /></span>
            </li>
          }
        </ol>
      }

      <div class="links">
        <div>
          <h4>Called by</h4>
          @if (e.calledBy.length) {
            <ul>
              @for (c of e.calledBy; track c.file + c.line) {
                <li>
                  @if (c.entry) {
                    <a [routerLink]="['/under-the-hood/code', c.entry]"><code>{{ c.symbol }}</code></a>
                  } @else {
                    <code>{{ c.symbol }}</code>
                  }
                  <span class="muted"> · {{ c.file }}:{{ c.line }}</span>
                </li>
              }
            </ul>
          } @else {
            <p class="muted">No caller found by static analysis.</p>
          }
          <p class="muted small">
            Found by reading the code, not by running it. Calls made through objects whose type isn’t declared, or
            through LangGraph and FastAPI wiring, aren’t found, so this list can be incomplete; it never lists a call
            that isn’t in the code.
          </p>
        </div>
        @if (e.calls.length) {
          <div>
            <h4>Calls (catalogued)</h4>
            <ul>
              @for (c of e.calls; track c.entry) {
                <li><a [routerLink]="['/under-the-hood/code', c.entry]"><code>{{ c.symbol }}</code></a></li>
              }
            </ul>
          </div>
        }
        @if (e.codeRefs.length && mode() === 'technical') {
          <div>
            <h4>Named in traces as</h4>
            <ul>
              @for (r of e.codeRefs; track r) {
                <li><code>{{ r }}</code></li>
              }
            </ul>
          </div>
        }
      </div>
    </article>
  `,
  styles: `
    :host { display: block; }
    .code-panel { display: grid; gap: var(--space-3); }
    .head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2); }
    h3 { margin: 0; min-width: 0; font-size: var(--text-lg); overflow-wrap: anywhere; }
    h3 code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    h4 { margin: 0 0 var(--space-1); font-size: var(--text-sm); }
    .where { margin: 0; font-size: var(--text-sm); color: var(--ink-muted); overflow-wrap: anywhere; }
    .file { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--ink); }
    .version { font-size: var(--text-sm); }
    .version summary { cursor: pointer; color: var(--accent); width: fit-content; }
    .version p { margin: var(--space-2) 0 0; max-width: 68ch; overflow-wrap: anywhere; }
    .version dl { display: grid; grid-template-columns: auto 1fr; gap: 2px var(--space-3); margin: var(--space-2) 0 0; font-size: var(--text-xs); }
    .version dt { font-weight: 600; }
    .version dd { margin: 0; overflow-wrap: anywhere; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .io { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: var(--space-3); font-size: var(--text-sm); }
    .source { overflow-x: auto; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--surface-muted); }
    .source:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    table { border-collapse: collapse; font-size: 13px; line-height: 1.5; min-width: 100%; }
    td { padding: 0; vertical-align: top; }
    .no { padding: 0 var(--space-2) 0 var(--space-3); text-align: right; color: var(--ink-muted); user-select: none; white-space: nowrap; }
    .mark { width: 1.6em; text-align: center; }
    .text { padding-right: var(--space-3); white-space: pre; }
    tr.noted { background: var(--accent-soft); }
    .badge { display: inline-grid; place-items: center; min-width: 1.35em; height: 1.35em; border-radius: 999px; background: var(--accent); color: var(--accent-ink); font-size: 11px; font-weight: 700; }
    .notes { list-style: none; margin: 0; padding: 0; display: grid; gap: var(--space-2); font-size: var(--text-sm); }
    .notes li { display: grid; grid-template-columns: auto auto 1fr; gap: var(--space-2); align-items: baseline; }
    .notes .line { font-size: var(--text-xs); color: var(--ink-muted); white-space: nowrap; }
    .links { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: var(--space-4); font-size: var(--text-sm); }
    .links ul { margin: 0; padding-left: 1.1em; }
    .links li { overflow-wrap: anywhere; }
    .muted { color: var(--ink-muted); }
    .small { font-size: var(--text-xs); margin: var(--space-2) 0 0; }

    /* Pygments token classes (short names): keywords, names, strings, numbers, comments, operators. */
    [class^='t-k'] { color: #6f3fd1; font-weight: 600; }
    [class^='t-s'] { color: #1f7a3a; }
    [class^='t-m'] { color: #a4520a; }
    [class^='t-c'] { color: #6b6976; font-style: italic; }
    [class^='t-o'] { color: #9b2c5a; }
    .t-nf, .t-fm, .t-nc { color: #1d5fb8; font-weight: 600; }
    .t-nb, .t-bp { color: #0d7480; }
    .t-nd { color: #a4520a; }
    @media (prefers-color-scheme: dark) {
      [class^='t-k'] { color: #b9a4ff; }
      [class^='t-s'] { color: #7fd39b; }
      [class^='t-m'] { color: #f0a868; }
      [class^='t-c'] { color: #9a98a6; }
      [class^='t-o'] { color: #f08cb5; }
      .t-nf, .t-fm, .t-nc { color: #8cbcff; }
      .t-nb, .t-bp { color: #6fd0db; }
      .t-nd { color: #f0a868; }
    }
  `,
})
export class CodePanel {
  readonly entry = input.required<CodeEntry>();
  readonly mode = input<ExplainMode>('beginner');

  protected readonly language = computed(() => LANGUAGE[this.entry().language]);
  protected readonly shortCommit = computed(() => short(this.entry().commit));
  protected readonly shortBlob = computed(() => short(this.entry().blobSha));
  /** Source line → the notes pinned to it. */
  protected readonly noteAt = computed(() => {
    const at = new Map<number, CodeNote[]>();
    for (const n of this.entry().notes) at.set(n.line, [...(at.get(n.line) ?? []), n]);
    return at;
  });
}
