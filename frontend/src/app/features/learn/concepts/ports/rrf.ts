/**
 * A TypeScript copy of backend/app/services/retrieval/rrf.py::reciprocal_rank_fusion.
 * Checked against recorded/goldens/rrf.json.
 */
export function reciprocalRankFusion(
  rankings: Record<string, readonly string[]>,
  k = 60,
  weights: Record<string, number> | null = null,
): [string, number][] {
  if (k < 0) throw new RangeError('k must be non-negative');
  const scores = new Map<string, number>();
  const bestRank = new Map<string, number>();
  const firstSeen = new Map<string, number>();
  for (const [name, ranking] of Object.entries(rankings)) {
    const weight = weights === null ? 1 : (weights[name] ?? 1);
    const seenHere = new Set<string>();
    ranking.forEach((key, index) => {
      const rank = index + 1;
      if (seenHere.has(key)) return;
      seenHere.add(key);
      scores.set(key, (scores.get(key) ?? 0) + weight / (k + rank));
      bestRank.set(key, Math.min(bestRank.get(key) ?? rank, rank));
      if (!firstSeen.has(key)) firstSeen.set(key, firstSeen.size);
    });
  }
  return [...scores.entries()].sort(
    (a, b) => b[1] - a[1] || bestRank.get(a[0])! - bestRank.get(b[0])! || firstSeen.get(a[0])! - firstSeen.get(b[0])!,
  );
}
