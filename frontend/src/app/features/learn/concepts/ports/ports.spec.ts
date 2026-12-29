import intents from '../../recorded/goldens/intents.json';
import metrics from '../../recorded/goldens/metrics.json';
import rrf from '../../recorded/goldens/rrf.json';
import split from '../../recorded/goldens/split-text.json';
import stems from '../../recorded/goldens/stems.json';
import tokenizeGolden from '../../recorded/goldens/tokenize.json';
import { detectIntent } from './intents';
import { ndcgAtK, reciprocalRank } from './metrics';
import { stem } from './porter2';
import { reciprocalRankFusion } from './rrf';
import { splitText } from './split-text';
import { STOPWORDS, tokenize } from './tokenize';

/**
 * The browser copies must give exactly what Explainify's Python gives. The goldens were recorded
 * from the Python by backend/learning_tools/record_examples.py (and the backend test suite checks
 * they're still what the Python returns).
 */
describe('browser copies of Explainify functions match the recorded Python', () => {
  it('stems every recorded word exactly as snowballstemmer does', () => {
    const pairs = stems.pairs as [string, string][];
    expect(pairs.length).toBeGreaterThan(4000);
    const wrong = pairs.filter(([w, s]) => stem(w) !== s).map(([w, s]) => `${w}: ${stem(w)} ≠ ${s}`);
    expect(wrong).toEqual([]);
  });

  it('has the same stopwords and tokenizes every recorded text the same way', () => {
    expect([...STOPWORDS].sort()).toEqual([...tokenizeGolden.stopwords].sort());
    for (const c of tokenizeGolden.cases) {
      expect(tokenize(c.text), c.text).toEqual(c.terms);
      expect(tokenize(c.text, { stem: false }), c.text).toEqual(c.unstemmed);
    }
  });

  it('splits every recorded text, size and overlap the same way', () => {
    for (const c of split.cases) {
      expect(splitText(c.text, c.size, c.overlap), `${c.size}/${c.overlap}`).toEqual(c.pieces);
    }
  });

  it('fuses every recorded ranking the same way', () => {
    for (const c of rrf.cases) {
      const got = reciprocalRankFusion(c.rankings as unknown as Record<string, string[]>, c.k, (c.weights ?? null) as unknown as Record<string, number> | null);
      const want = c.fused as unknown as [string, number][];
      expect(got.map(([id]) => id)).toEqual(want.map(([id]) => id));
      got.forEach(([, score], i) => expect(score).toBeCloseTo(want[i][1], 12));
    }
  });

  it('computes reciprocal rank and nDCG the same way', () => {
    for (const c of metrics.cases) {
      expect(reciprocalRank(c.relevant)).toBeCloseTo(c.rr, 12);
      expect(ndcgAtK(c.relevant, c.k, c.available)).toBeCloseTo(c.ndcg, 12);
    }
  });

  it('detects every recorded follow-up intent the same way', () => {
    for (const c of intents.cases) {
      expect(detectIntent(c.text), c.text).toBe(c.intent as ReturnType<typeof detectIntent>);
    }
  });
});
