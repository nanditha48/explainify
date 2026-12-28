import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { ExplainMode } from '../under-the-hood/stage-catalogue';
import { CodeEntry } from './catalogue.model';
import { CodePanel } from './code-panel';
import { CODE_ENTRIES } from './content';

async function render(entry: CodeEntry, mode: ExplainMode = 'beginner') {
  TestBed.configureTestingModule({ imports: [CodePanel], providers: [provideRouter([])] });
  const fixture = TestBed.createComponent(CodePanel);
  fixture.componentRef.setInput('entry', entry);
  fixture.componentRef.setInput('mode', mode);
  await fixture.whenStable();
  return { fixture, el: fixture.nativeElement as HTMLElement };
}

describe('CodePanel', () => {
  let entry: CodeEntry;
  beforeEach(async () => {
    entry = await CODE_ENTRIES['rrf.reciprocal-rank-fusion']();
  });

  it('shows the exact lines with their real line numbers', async () => {
    const { el } = await render(entry);
    const rows = [...el.querySelectorAll('.source tr')];
    expect(rows.length).toBe(entry.endLine - entry.startLine + 1);
    expect(rows[0].querySelector('.no')!.textContent!.trim()).toBe(String(entry.startLine));
    expect(rows.at(-1)!.querySelector('.no')!.textContent!.trim()).toBe(String(entry.endLine));
    const text = rows.map((r) => r.querySelector('.text')!.textContent).join('\n');
    expect(text).toBe(entry.lines.map((l) => l.map((t) => t[1]).join('')).join('\n'));
    expect(text).toContain('def reciprocal_rank_fusion(');
    expect(el.textContent).toContain(`${entry.file}`);
    expect(el.textContent).toContain(`lines ${entry.startLine}–${entry.endLine}`);
  });

  it('shows the commit and blob, with the full hashes', async () => {
    const { el } = await render(entry);
    expect(el.querySelector('app-provenance')!.textContent).toContain('In the code');
    expect(el.querySelector('app-provenance')!.textContent).toContain(`commit ${entry.commit.slice(0, 7)}`);
    const version = el.querySelector('.version')!;
    expect(version.querySelector(`[title="${entry.commit}"]`)).not.toBeNull();
    expect(version.querySelector(`[title="${entry.blobSha}"]`)).not.toBeNull();
    expect(version.textContent).toContain(entry.commit);
    expect(version.textContent).toContain(entry.blobSha);
  });

  it('pins each note to its line and follows the explanation level', async () => {
    const { fixture, el } = await render(entry, 'beginner');
    for (const n of entry.notes) {
      const row = el.querySelectorAll('.source tr')[n.line - entry.startLine];
      expect(row.classList.contains('noted')).toBe(true);
      expect(row.querySelector('.badge')!.textContent!.trim()).toContain(String(n.n));
    }
    const notes = () => el.querySelector('.notes')!.textContent!;
    const beginner = entry.notes[0].beginner.map((p) => p[1]).join('');
    const technical = entry.notes[0].technical.map((p) => p[1]).join('');
    expect(notes()).toContain(beginner);
    fixture.componentRef.setInput('mode', 'technical');
    await fixture.whenStable();
    expect(notes()).toContain(technical);
    expect(notes()).not.toContain(beginner);
  });

  it('lists static callers with file and line, labelled as static analysis', async () => {
    const e = await CODE_ENTRIES['rerank.score']();
    expect(e.calledBy.length).toBeGreaterThan(0);
    const { el } = await render(e);
    const links = el.querySelector('.links')!;
    for (const c of e.calledBy) expect(links.textContent).toContain(`${c.file}:${c.line}`);
    expect(links.textContent).toContain('Found by reading the code, not by running it');
    const caller = e.calledBy.find((c) => c.entry)!;
    expect(links.querySelector(`a[href="/under-the-hood/code/${caller.entry}"]`)).not.toBeNull();
  });

  it('says so when static analysis found no caller', async () => {
    const e = await CODE_ENTRIES['config.rrf-k']();
    expect(e.calledBy).toEqual([]);
    const { el } = await render(e);
    expect(el.textContent).toContain('No caller found by static analysis.');
  });
});
