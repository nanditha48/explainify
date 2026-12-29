import data from '../../recorded/retrieval.json';
import type { RecordedMetaData } from '../lab-kit';
import { tokenize } from '../ports/tokenize';

/** The recorded retrieval runs over the synthetic handbook (record_examples.py --models). */
export interface Passage { id: string; page: number; text: string }
export interface Query {
  id: string;
  question: string;
  why: string;
  bm25Terms: string[];
  bm25: [string, number][];
  dense: [string, number][];
  fused: [string, number][];
  rerank: [string, number][];
}

export const RETRIEVAL = data as unknown as {
  meta: RecordedMetaData;
  title: string;
  passages: Passage[];
  rrfK: number;
  queries: Query[];
};
export const PASSAGES = new Map(RETRIEVAL.passages.map((p) => [p.id, p]));
export const passage = (id: string) => PASSAGES.get(id)!;

/** The passage's text in runs, marking the words whose BM25 term is one of the query's. */
export function highlight(text: string, terms: readonly string[]): { text: string; hit: boolean }[] {
  const wanted = new Set(terms);
  return (text.match(/[\p{L}\p{N}]+|[^\p{L}\p{N}]+/gu) ?? []).map((run) => {
    const t = tokenize(run);
    return { text: run, hit: t.length > 0 && t.every((x) => wanted.has(x)) };
  });
}
