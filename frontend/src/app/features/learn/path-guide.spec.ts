import { SystemMap } from './catalogue.model';
import { loadSystemMap } from './content';
import { buildsOn, pathProgress, readingOrder, suggestNext } from './path-guide';
import { ConceptState } from './progress';

/** The approved table in docs/part2-ux-redesign.md ("Prerequisites (builds_on)"). */
const APPROVED: Record<string, string[]> = {
  'llm-fundamentals': [],
  tokens: ['llm-fundamentals'],
  'prompts-structured-output': ['llm-fundamentals'],
  'chunking-ingestion': ['tokens'],
  embeddings: ['tokens'],
  'bm25-dense': ['tokens', 'embeddings'],
  'hybrid-rrf': ['bm25-dense'],
  reranking: ['hybrid-rrf'],
  rag: ['prompts-structured-output', 'chunking-ingestion', 'reranking'],
  'claim-verification': ['rag'],
  'evaluation-observability': ['rag'],
  langgraph: ['rag', 'claim-verification'],
  memory: ['llm-fundamentals'],
  mcp: ['llm-fundamentals'],
  'fine-tuning': ['llm-fundamentals', 'evaluation-observability'],
};

const states =
  (understood: string[], explored: string[] = []) =>
  (id: string): ConceptState =>
    understood.includes(id) ? 'understood' : explored.includes(id) ? 'explored' : 'new';

describe('path guide', () => {
  let map: SystemMap;
  beforeAll(async () => {
    map = await loadSystemMap();
  });

  it('reads the 15 concepts path by path, in the specification’s order', () => {
    expect(readingOrder(map).map((c) => c.id)).toEqual(Object.keys(APPROVED));
  });

  it('carries exactly the approved prerequisites, each earlier in the reading order', () => {
    const order = readingOrder(map).map((c) => c.id);
    for (const c of map.concepts) {
      expect(c.buildsOn, c.id).toEqual(APPROVED[c.id]);
      for (const b of c.buildsOn)
        expect(order.indexOf(b), `${c.id} → ${b}`).toBeLessThan(order.indexOf(c.id));
    }
    // Memory and MCP need neither RAG nor structured output.
    expect(
      buildsOn(
        map,
        map.concepts.find((c) => c.id === 'memory')!,
      ).map((c) => c.id),
    ).toEqual(['llm-fundamentals']);
    expect(
      buildsOn(
        map,
        map.concepts.find((c) => c.id === 'mcp')!,
      ).map((c) => c.id),
    ).toEqual(['llm-fundamentals']);
  });

  it('suggests the first idea not yet understood whose prerequisites are', () => {
    expect(suggestNext(map, states([]))!.id).toBe('llm-fundamentals');
    expect(suggestNext(map, states(['llm-fundamentals']))!.id).toBe('tokens');
    // Opening a page is not understanding it.
    expect(suggestNext(map, states([], ['llm-fundamentals', 'tokens']))!.id).toBe(
      'llm-fundamentals',
    );
    expect(
      suggestNext(map, states(['llm-fundamentals', 'tokens', 'prompts-structured-output']))!.id,
    ).toBe('chunking-ingestion');
    // Jumping ahead: RAG understood without its prerequisites still suggests the start.
    expect(suggestNext(map, states(['rag']))!.id).toBe('llm-fundamentals');
    expect(suggestNext(map, states(Object.keys(APPROVED)))).toBeNull();
  });

  it('counts explored and understood per path, separately', () => {
    const rows = pathProgress(map, states(['tokens'], ['llm-fundamentals', 'rag']));
    expect(rows.map((r) => [r.path.number, r.stops.length, r.explored, r.understood])).toEqual([
      [1, 3, 2, 1],
      [2, 6, 1, 0],
      [3, 2, 0, 0],
      [4, 3, 0, 0],
      [5, 1, 0, 0],
    ]);
  });
});
