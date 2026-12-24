/**
 * Document Q&A (Phase 3) types: the camelCase JSON of backend/app/schemas/documents.py.
 */

import { ConversationRef } from './memory.model';

export type DocumentStatus = 'processing' | 'ready' | 'failed';

export interface DocumentInfo {
  id: number;
  filename: string;
  status: DocumentStatus;
  /** Why processing failed (e.g. a scanned PDF without text), shown to the learner. */
  error: string | null;
  title: string | null;
  sizeBytes: number;
  pageCount: number;
  pagesWithText: number | null;
  chunkCount: number;
  embeddingModel: string;
  uploadedAt: string;
  processedAt: string | null;
}

/** How passages are found (Phase 4). The server has a default; experiments may override it. */
export type RetrievalMode = 'dense' | 'bm25' | 'hybrid' | 'hybrid_with_reranking';

export const RETRIEVAL_MODES: readonly { value: RetrievalMode; label: string; hint: string }[] = [
  { value: 'dense', label: 'Dense (meaning)', hint: 'Embeddings + vector search' },
  { value: 'bm25', label: 'BM25 (keywords)', hint: 'Exact words, weighted by rarity' },
  { value: 'hybrid', label: 'Hybrid', hint: 'BM25 + dense, fused with RRF' },
  {
    value: 'hybrid_with_reranking',
    label: 'Hybrid + reranking',
    hint: 'Hybrid candidates re-scored by a cross-encoder',
  },
];

export function retrievalModeLabel(mode: RetrievalMode): string {
  return RETRIEVAL_MODES.find((m) => m.value === mode)?.label ?? mode;
}

/** Each method's score for a passage, on that method's own scale (null = not scored by it). */
export interface RetrievalScores {
  /** Cosine similarity, -1..1. */
  dense: number | null;
  /** BM25 score, 0..∞. */
  bm25: number | null;
  /** RRF fused score (about 0.01–0.03). */
  fusion: number | null;
  /** Cross-encoder logit (about -11..+11). */
  rerank: number | null;
}

export interface RetrievalRanks {
  dense: number | null;
  bm25: number | null;
  fusion: number | null;
  rerank: number | null;
}

/** One retrieved passage the answer was (or could have been) based on. */
export interface SourceRef {
  /** The n in the answer's [n] citations. */
  sourceNumber: number;
  chunkId: number;
  chunkIndex: number;
  pageNumber: number;
  excerpt: string;
  /** Cosine similarity between the question and this passage (0–1), null if not computed (BM25). */
  similarity: number | null;
  cited: boolean;
  scores: RetrievalScores;
}

/** How the passages for an answer were retrieved. */
export interface RetrievalInfo {
  /** The mode actually used (differs from requestedMode if the reranker was unavailable). */
  mode: RetrievalMode;
  requestedMode: RetrievalMode;
  fallback: string | null;
  retrieved: number;
  relevant: number;
  droppedDuplicates: number;
  droppedForBudget: number;
  timingsMs: Record<string, number>;
}

export interface AskResponse {
  question: string;
  answer: string;
  /** False when the document doesn't contain the answer. */
  supported: boolean;
  /** Optional background that is NOT from the document; must be labelled as such. */
  generalKnowledge: string | null;
  documentId: number;
  documentName: string;
  pages: number[];
  sources: SourceRef[];
  model: string | null;
  retrieval: RetrievalInfo | null;
  /** The standalone question actually used, when a follow-up was rewritten. */
  rewrittenQuestion?: string | null;
  verification?: VerificationInfo | null;
  /** Full step-by-step trace; only present when diagnostics were requested (the lab). */
  trace?: AnswerTrace | null;
  /** Phase 5, Stage 4: set when the question was part of a server conversation. */
  conversation?: ConversationRef | null;
}

/** An earlier question and answer, sent with a follow-up so it can be understood on its own. */
export interface HistoryTurn {
  question: string;
  answer: string;
}

/** How many earlier turns are sent with a question (the server accepts at most 3). */
export const HISTORY_TURNS = 3;

export type VerificationStatus =
  'supported' | 'partial' | 'abstained' | 'unverified' | 'not_checked';

export type AbstentionReason =
  'no_relevant_passages' | 'not_in_document' | 'model_abstained' | 'failed_verification';

/** Whether each statement of the answer was checked against the passages it cites. */
export interface VerificationInfo {
  status: VerificationStatus;
  reason: AbstentionReason | null;
  missingTerms: string[];
  retries: number;
  claimsChecked: number;
  claimsSupported: number;
  claimsRemoved: number;
}

/** The parts of the diagnostics trace the lab shows (the API returns more). */
export interface AnswerTrace {
  originalQuestion: string;
  /** graph (LangGraph, the default) | sequential (the Stage 1 reference orchestrator). */
  orchestrator?: string;
  /** The workflow nodes that ran, in order, with their duration (graph only). */
  steps?: { node: string; ms: number }[];
  rewrite: {
    decision: string;
    rewritten: string | null;
    /** Why a proposed rewrite was refused: new_terms | dropped_terms | too_long. */
    rejectedFor?: string | null;
    newTerms: string[];
    droppedTerms?: string[];
  };
  /** Why a partly verified draft was refused instead of trimmed. */
  partialRejected?: string | null;
  attempts: {
    attempt: number;
    status: string;
    claims: { text: string; verdict: string; entailment: number | null; fabricated: string[] }[];
  }[];
  timingsMs: Record<string, number>;
}

/** POST /documents/{id}/search: what each retrieval mode finds (no LLM). */
export interface SearchHit {
  rank: number;
  chunkId: number;
  chunkIndex: number;
  pageNumber: number;
  excerpt: string;
  /** Passed this mode's relevance threshold. */
  relevant: boolean;
  scores: RetrievalScores;
  ranks: RetrievalRanks;
}

export interface ModeResults {
  mode: RetrievalMode;
  requestedMode: RetrievalMode;
  fallback: string | null;
  latencyMs: number;
  timingsMs: Record<string, number>;
  hits: SearchHit[];
}

export interface SearchResponse {
  question: string;
  documentId: number;
  documentName: string;
  results: ModeResults[];
}

/** Progress of an upload, as emitted by DocumentsApi.upload(). */
export type UploadEvent =
  { type: 'progress'; percent: number } | { type: 'done'; document: DocumentInfo };

/** Same limit as the backend's EXPLAINIFY_MAX_UPLOAD_MB default. The server checks again. */
export const MAX_UPLOAD_MB = 20;
export const QUESTION_MIN_LENGTH = 3;
export const QUESTION_MAX_LENGTH = 500;

/** Client-side checks for instant feedback; the backend re-validates everything. */
export function validatePdfFile(file: File): string | null {
  const looksLikePdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
  if (!looksLikePdf) return 'Only PDF files are supported.';
  if (file.size === 0) return 'That file is empty.';
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `Keep PDFs under ${MAX_UPLOAD_MB} MB.`;
  return null;
}

export function validateQuestion(raw: string): string | null {
  const q = raw.trim();
  if (q.length < QUESTION_MIN_LENGTH) return 'Type a question about the document.';
  if (q.length > QUESTION_MAX_LENGTH) return `Keep it under ${QUESTION_MAX_LENGTH} characters.`;
  return null;
}
