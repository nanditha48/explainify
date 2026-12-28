import { Trace } from '../../models/trace.model';
import {
  ASK_ABSTAIN,
  ASK_DENSE_ONLY,
  ASK_EMBEDDING_ERROR,
  ASK_RERANK_FALLBACK,
  ASK_RETRY,
  ASK_RETRY_THEN_ABSTAIN,
  ASK_SUPPORTED,
  EXPLAIN_LLM_DOWN,
  EXPLAIN_RETRY,
  QUIZ,
  SEARCH,
} from '../under-the-hood/testing/trace-fixtures';
import { componentRun, entryForCodeRef, unmatchedSpans, usedBy } from './catalogue';
import { CodeEntry, SystemMap } from './catalogue.model';
import { CODE_ENTRIES, CONCEPTS, loadSystemMap } from './content';

// The fixtures are real traces recorded from the running backend (see trace-fixtures.ts).
const TRACES: Trace[] = [
  ASK_SUPPORTED,
  ASK_RETRY,
  ASK_RETRY_THEN_ABSTAIN,
  ASK_ABSTAIN,
  ASK_RERANK_FALLBACK,
  ASK_DENSE_ONLY,
  ASK_EMBEDDING_ERROR,
  SEARCH,
  EXPLAIN_RETRY,
  QUIZ,
  EXPLAIN_LLM_DOWN,
];

let map: SystemMap;
beforeAll(async () => {
  map = await loadSystemMap();
});

const withSpan = (trace: Trace, name: string): Trace => ({
  ...trace,
  spans: [
    ...trace.spans,
    { ...trace.spans[1], id: 'extra', name, meta: {}, codeRef: null },
  ],
});

describe('the generated system map', () => {
  it('maps every span name of every component to exactly that component', () => {
    const seen = new Set<string>();
    for (const c of map.components) {
      for (const name of c.spanNames) {
        expect(seen.has(name), `${name} is claimed twice`).toBe(false);
        seen.add(name);
        expect(map.spanIndex[name]).toBe(c.id);
      }
    }
    expect(Object.keys(map.spanIndex).sort()).toEqual([...seen].sort());
  });

  it('knows every span name the real recorded traces contain', () => {
    for (const t of TRACES) expect(unmatchedSpans(map, t), t.operation).toEqual([]);
  });

  it('only links to code entries and concepts that exist', () => {
    for (const c of map.components) {
      for (const e of c.codeEntries) expect(Object.hasOwn(CODE_ENTRIES, e.id), e.id).toBe(true);
      for (const k of c.concepts) expect(Object.hasOwn(CONCEPTS, k), k).toBe(true);
      for (const d of c.dependsOn) {
        expect(map.components.some((x) => x.id === d.to)).toBe(true);
        expect(Object.hasOwn(CODE_ENTRIES, d.evidence.entry)).toBe(true);
      }
    }
    for (const id of Object.values(map.codeRefIndex)) expect(Object.hasOwn(CODE_ENTRIES, id), id).toBe(true);
    for (const p of map.paths) for (const k of p.concepts) expect(Object.hasOwn(CONCEPTS, k)).toBe(true);
  });

  it('gives every code entry exact lines and full provenance', async () => {
    for (const [id, load] of Object.entries(CODE_ENTRIES)) {
      const e: CodeEntry = await load();
      expect(e.id).toBe(id);
      expect(e.commit).toMatch(/^[0-9a-f]{40}$/);
      expect(e.blobSha).toMatch(/^[0-9a-f]{40}$/);
      expect(e.lines.length, id).toBe(e.endLine - e.startLine + 1);
      for (const n of e.notes) {
        expect(n.line).toBeGreaterThanOrEqual(e.startLine);
        expect(n.line).toBeLessThanOrEqual(e.endLine);
        const text = e.lines[n.line - e.startLine].map((t) => t[1]).join('');
        expect(text, `${id} note ${n.n}`).toContain(n.anchor);
      }
      for (const c of e.calledBy) expect(c.how).toBe('static');
    }
  });
});

describe('componentRun', () => {
  it('marks a component as ran exactly when the trace contains one of its spans', () => {
    for (const t of TRACES) {
      const names = new Set(t.spans.map((s) => s.name));
      for (const c of map.components) {
        const run = componentRun(c, t);
        const expected = !c.spanNames.length ? 'not_traced' : c.spanNames.some((n) => names.has(n)) ? 'ran' : 'not_run';
        expect(run.state, `${c.id} in ${t.operation}`).toBe(expected);
        for (const s of run.spans) expect(names.has(s.name)).toBe(true);
      }
    }
  });

  it('lights the retrieval and answering parts for a document answer, not the explanation service', () => {
    const state = (id: string) => componentRun(map.components.find((c) => c.id === id)!, ASK_SUPPORTED).state;
    expect(state('rag-answering')).toBe('ran');
    expect(state('langgraph')).toBe('ran');
    expect(state('reranker')).toBe('ran');
    expect(state('explanation-service')).toBe('not_run');
    expect(state('pgvector')).toBe('not_traced');
  });

  it('lights neither search method nor the reranker for an explanation', () => {
    const state = (id: string) => componentRun(map.components.find((c) => c.id === id)!, EXPLAIN_RETRY).state;
    expect(state('explanation-service')).toBe('ran');
    expect(state('dense-retrieval')).toBe('not_run');
    expect(state('reranker')).toBe('not_run');
  });

  it('counts each recorded run of a span and its failures', () => {
    const ollama = map.components.find((c) => c.id === 'ollama')!;
    const run = componentRun(ollama, EXPLAIN_RETRY);
    const attempts = EXPLAIN_RETRY.spans.filter((s) => s.name === 'llm.attempt');
    const row = run.spans.find((s) => s.name === 'llm.attempt')!;
    expect(row.count).toBe(attempts.length);
    expect(row.failed).toBe(attempts.filter((s) => s.status === 'error').length);
  });
});

describe('unmatchedSpans', () => {
  it('lists a span no component records, and it lights nothing', () => {
    const t = withSpan(QUIZ, 'future.step');
    expect(unmatchedSpans(map, t)).toEqual([{ name: 'future.step', count: 1 }]);
    for (const c of map.components) expect(componentRun(c, t).state).toBe(componentRun(c, QUIZ).state);
  });
});

describe('entryForCodeRef', () => {
  it('finds the walkthrough for a code_ref the trace recorded', () => {
    const rerank = ASK_SUPPORTED.spans.find((s) => s.name === 'retrieval.rerank')!;
    expect(entryForCodeRef(map, rerank.codeRef)).toBe('rerank.score');
    const node = ASK_SUPPORTED.spans.find((s) => s.name === 'graph.retrieve')!;
    expect(entryForCodeRef(map, node.codeRef)).toBe('graph.node-retrieve');
  });

  it('returns null for code without a walkthrough, unknown code and spans without a code_ref', () => {
    expect(entryForCodeRef(map, 'app.schemas.documents:AskRequest')).toBeNull();
    expect(entryForCodeRef(map, 'app.nowhere:invented')).toBeNull();
    expect(entryForCodeRef(map, 'constructor')).toBeNull();
    expect(entryForCodeRef(map, null)).toBeNull();
  });
});

describe('usedBy', () => {
  it('is the reverse of dependsOn', () => {
    const users = usedBy(map, 'local-models').map((u) => u.from.id).sort();
    const expected = map.components.filter((c) => c.dependsOn.some((d) => d.to === 'local-models')).map((c) => c.id).sort();
    expect(users).toEqual(expected);
    expect(users.length).toBeGreaterThan(0);
  });
});
