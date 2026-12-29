/**
 * TypeScript copies of backend/evaluation/metrics.py::reciprocal_rank, dcg_at_k and ndcg_at_k.
 * Checked against recorded/goldens/metrics.json.
 */
export function reciprocalRank(relevant: readonly boolean[]): number {
  const i = relevant.indexOf(true);
  return i === -1 ? 0 : 1 / (i + 1);
}

export function dcgAtK(gains: readonly number[], k: number): number {
  return gains.slice(0, k).reduce((sum, g, i) => sum + g / Math.log2(i + 2), 0);
}

export function ndcgAtK(relevant: readonly boolean[], k: number, nRelevantAvailable: number): number {
  const ideal = dcgAtK(new Array(Math.min(k, nRelevantAvailable)).fill(1), k);
  return ideal ? dcgAtK(relevant.map((r) => (r ? 1 : 0)), k) / ideal : 0;
}
