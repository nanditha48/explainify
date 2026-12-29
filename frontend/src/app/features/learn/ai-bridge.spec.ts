import { ConceptSummary } from './catalogue.model';
import { conceptForTopic, normaliseTopic } from './ai-bridge';
import systemMap from './content/system-map.json';

const concepts = (systemMap as unknown as { concepts: ConceptSummary[] }).concepts;

describe('AI bridge: Learn topic → concept', () => {
  it('normalises case, punctuation and width', () => {
    expect(normaliseTopic('  How does ChatGPT work?! ')).toBe('how does chatgpt work');
    expect(normaliseTopic('Re-ranking & RAG')).toBe('re ranking rag');
    expect(normaliseTopic('ＲＡＧ')).toBe('rag');
  });

  it('finds the concept for AI topics from the generated catalogue', () => {
    const id = (t: string) => conceptForTopic(concepts, t)?.id ?? null;
    expect(id('How does ChatGPT work?')).toBe('llm-fundamentals');
    expect(id('What is RAG?')).toBe('rag');
    expect(id('Retrieval-augmented generation')).toBe('rag');
    expect(id('Vector embeddings')).toBe('embeddings');
    expect(id('Fine-tuning with LoRA')).toBe('fine-tuning');
    expect(id('Model Context Protocol')).toBe('mcp');
    expect(id('Why do AI hallucinations happen?')).toBe('claim-verification');
  });

  it('matches whole words only, and stays quiet for other topics', () => {
    const id = (t: string) => conceptForTopic(concepts, t)?.id ?? null;
    expect(id('Ragdoll physics')).toBeNull();
    expect(id('Black holes')).toBeNull();
    expect(id('How the human brain stores memory')).toBeNull();
    expect(id('Prompt payment discounts')).toBeNull();
    expect(id('')).toBeNull();
  });

  it('prefers the longest alias when several match', () => {
    // "chatgpt memory" (memory) is longer than "chatgpt" (LLM fundamentals).
    expect(conceptForTopic(concepts, 'How does ChatGPT memory work')?.id).toBe('memory');
  });

  it('has aliases for every concept, each used once', () => {
    const all = concepts.flatMap((c) => c.aliases);
    expect(concepts.every((c) => c.aliases.length > 0)).toBe(true);
    expect(new Set(all).size).toBe(all.length);
  });
});
