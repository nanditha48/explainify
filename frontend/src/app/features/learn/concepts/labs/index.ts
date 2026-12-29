import { Type } from '@angular/core';

/** A concept's interactive visual and experiment. Each concept's lab is its own lazily loaded chunk. */
export interface Lab {
  visual: Type<unknown>;
  experiment: Type<unknown>;
}

export const LABS: Record<string, () => Promise<Lab>> = {
  'llm-fundamentals': () => import('./llm-fundamentals').then((m) => m.LAB),
  tokens: () => import('./tokens').then((m) => m.LAB),
  'prompts-structured-output': () => import('./prompts').then((m) => m.LAB),
  'chunking-ingestion': () => import('./chunking').then((m) => m.LAB),
  embeddings: () => import('./embeddings').then((m) => m.LAB),
  'bm25-dense': () => import('./bm25-dense').then((m) => m.LAB),
  'hybrid-rrf': () => import('./hybrid-rrf').then((m) => m.LAB),
  reranking: () => import('./reranking').then((m) => m.LAB),
  rag: () => import('./rag').then((m) => m.LAB),
  'claim-verification': () => import('./verification').then((m) => m.LAB),
  'evaluation-observability': () => import('./evaluation').then((m) => m.LAB),
  langgraph: () => import('./langgraph').then((m) => m.LAB),
  memory: () => import('./memory').then((m) => m.LAB),
  mcp: () => import('./mcp').then((m) => m.LAB),
  'fine-tuning': () => import('./fine-tuning').then((m) => m.LAB),
};
