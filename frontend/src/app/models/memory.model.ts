/**
 * Memory (Phase 5, Stage 4): the shapes of /api/memory and /api/conversations
 * (backend/app/schemas/memory.py), in the camelCase the backend sends.
 */

export type PreferenceKind =
  'style' | 'difficulty' | 'studying' | 'knowledge_gap' | 'learning_preference';

export interface Preference {
  id: number;
  kind: PreferenceKind;
  value: string;
  createdAt: string;
  updatedAt: string;
}

export interface MemoryState {
  /** Whether saved preferences are used and new ones can be saved. Off for a new session. */
  memoryEnabled: boolean;
  createdAt: string;
  preferences: Preference[];
  /** Idle time before the server deletes them. */
  retention: { conversationHours: number; sessionDays: number };
}

export interface ConversationTurn {
  /** Exactly what was typed. */
  question: string;
  /** The topic or standalone question it was understood as, if different. */
  resolved: string | null;
  style: string | null;
  answer: string;
  createdAt: string;
}

export interface Conversation {
  id: string;
  kind: 'explain' | 'document';
  documentId: number | null;
  createdAt: string;
  lastActiveAt: string;
  expiresAt: string;
  turns: ConversationTurn[];
}

/** On an explanation or answer that belongs to a conversation. */
export interface ConversationRef {
  id: string;
  turns: number;
  /** False if this turn couldn't be stored (the answer itself is still valid). */
  saved: boolean;
}

export interface FollowUpInfo {
  original: string;
  /** again | simpler | deeper | another_example | previous | compare | reference; null = a new topic. */
  intent: string | null;
  basedOn: string[];
}

export interface PreferenceKindOption {
  kind: PreferenceKind;
  label: string;
  hint: string;
  /** Single-valued kinds hold one value: saving another replaces it. */
  single: boolean;
}

export const PREFERENCE_KINDS: PreferenceKindOption[] = [
  {
    kind: 'style',
    label: 'Preferred style',
    hint: 'simple, eli5, bollywood, gossip or technical',
    single: true,
  },
  { kind: 'difficulty', label: 'Quiz difficulty', hint: 'easy, medium or hard', single: true },
  {
    kind: 'learning_preference',
    label: 'How I like to learn',
    hint: 'e.g. examples from cooking',
    single: false,
  },
  { kind: 'studying', label: 'Topics I’m studying', hint: 'e.g. organic chemistry', single: false },
  { kind: 'knowledge_gap', label: 'Things I find hard', hint: 'e.g. fractions', single: false },
];

export function preferenceLabel(kind: PreferenceKind): string {
  return PREFERENCE_KINDS.find((k) => k.kind === kind)?.label ?? kind;
}

/** Errors meaning "this conversation is gone": start a new one. */
export const CONVERSATION_GONE = ['conversation_not_found', 'conversation_expired'];

/** The fixed follow-ups the backend understands without an LLM call (followups.py). */
export const FOLLOW_UP_PHRASES = [
  'Explain that again',
  'Make it simpler',
  'Give me another example',
  'What about the previous concept?',
  'Can you compare the two?',
];
