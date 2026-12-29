import { ConceptSummary } from './catalogue.model';

/**
 * The bridge from a Learn-page topic to the concept that teaches it ("How does ChatGPT work?" →
 * LLM fundamentals). It is a fixed lookup, not a model call: each concept manifest lists its
 * aliases, and a topic matches an alias only as whole words, so "rag" never matches "ragdoll".
 */
export function normaliseTopic(topic: string): string {
  return topic
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();
}

/** The concept whose longest alias appears in the topic, or null when none does. */
export function conceptForTopic(
  concepts: readonly ConceptSummary[],
  topic: string,
): ConceptSummary | null {
  const padded = ` ${normaliseTopic(topic)} `;
  let best: { concept: ConceptSummary; length: number } | null = null;
  for (const c of concepts) {
    for (const alias of c.aliases ?? []) {
      if (padded.includes(` ${alias} `) && (!best || alias.length > best.length)) {
        best = { concept: c, length: alias.length };
      }
    }
  }
  return best?.concept ?? null;
}
