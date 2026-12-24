/**
 * Domain models for Explainify.
 *
 * These types are the contract between the UI and whatever produces explanations. Since Phase 2 that
 * is the FastAPI backend (backend/app/schemas/), whose Pydantic models serialise to exactly these
 * camelCase shapes. The Phase 1 sample-data source implements the same contract.
 */

import { ConversationRef, FollowUpInfo } from './memory.model';

/** The ways a topic can be explained. The string values are what travel over the wire. */
export type ExplanationStyle = 'simple' | 'eli5' | 'bollywood' | 'gossip' | 'technical';

export interface ExplanationStyleOption {
  id: ExplanationStyle;
  label: string;
  description: string;
  /** A single decorative glyph shown on the style card. */
  icon: string;
}

export interface ExplanationRequest {
  topic: string;
  /** Left out for a conversation follow-up ("make it simpler"): the server picks the style. */
  style?: ExplanationStyle;
  /** Phase 5, Stage 4: continue this conversation. */
  conversationId?: string;
}

/** Body of POST /api/quiz: the quiz is grounded in the text the learner just read. */
export interface QuizRequest {
  topic: string;
  explanation: string;
}

export interface QuizQuestion {
  question: string;
  options: string[];
  /** Index into `options`. */
  correctIndex: number;
  /** Shown after the learner answers, whether they were right or wrong. */
  rationale: string;
}

export interface Explanation {
  topic: string;
  style: ExplanationStyle;
  title: string;
  summary: string;
  /** The main explanation, as a list of paragraphs. */
  explanation: string[];
  analogy: string;
  example: string;
  keyTakeaways: string[];
  followUpQuestions: string[];
  /**
   * Where this content came from. 'sample' means hand-written placeholder data; 'llm' means a local
   * model wrote it. The UI labels both honestly.
   */
  source: 'sample' | 'llm';
  /** The local model that generated it (only for source 'llm'). */
  model?: string;
  /** Phase 5, Stage 4: set when the explanation is part of a conversation. */
  conversation?: ConversationRef | null;
  /** How the request was understood in its conversation. */
  followUp?: FollowUpInfo | null;
  /** Whether saved learner preferences shaped it. */
  personalised?: boolean;
}

/** Response of POST /api/quiz. */
export interface Quiz {
  topic: string;
  questions: QuizQuestion[];
  model?: string;
}
