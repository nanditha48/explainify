import { stem } from './porter2';

/**
 * A TypeScript copy of backend/app/services/retrieval/tokenizer.py::tokenize (BM25's tokenizer):
 * NFKC + lowercase, letter runs and digit runs, stopwords dropped, Porter2 stems. Checked against
 * recorded/goldens/tokenize.json, recorded from the Python.
 */
export const STOPWORDS: ReadonlySet<string> = new Set(
  (
    'a an the and or but if of to in on at by for with from as is are was were be been being do does ' +
    'did i my me we our you your it its this that these those what which who whom how why when where ' +
    'there their they them can could would should will just so than too very into out up down over ' +
    'some any all get gets got have has had not no about also only then such s t'
  ).split(' '),
);

// Python's [^\W\d_]+|\d+ : runs of letters (any alphabet), or runs of decimal digits.
const TOKEN = /[\p{L}\p{Nl}\p{No}]+|\p{Nd}+/gu;

export interface TokenStep {
  /** Every letter or digit run, in order. */
  words: string[];
  /** The ones that are stopwords. */
  dropped: string[];
  /** The kept words and their stems, in order. */
  kept: { word: string; stem: string }[];
}

export function tokenSteps(text: string): TokenStep {
  const words = text.normalize('NFKC').toLowerCase().match(TOKEN) ?? [];
  return {
    words,
    dropped: words.filter((w) => STOPWORDS.has(w)),
    kept: words.filter((w) => !STOPWORDS.has(w)).map((w) => ({ word: w, stem: stem(w) })),
  };
}

export function tokenize(text: string, options: { stem?: boolean } = {}): string[] {
  const kept = tokenSteps(text).kept;
  return options.stem === false ? kept.map((k) => k.word) : kept.map((k) => k.stem);
}
