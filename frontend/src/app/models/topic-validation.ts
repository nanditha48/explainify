/**
 * Topic validation, shared by the home form and the results page (which can be reached with any
 * ?topic= in the URL, so it can't trust that the form ran first). Phase 2's backend will enforce
 * the same limits again; client-side checks are for user experience, not security.
 */
export const TOPIC_MIN_LENGTH = 2;
export const TOPIC_MAX_LENGTH = 200;

/** Returns a user-facing error message, or null if the topic is valid. */
export function validateTopic(raw: string): string | null {
  const topic = raw.trim();
  if (topic.length === 0) return 'Enter a topic you’d like explained.';
  if (topic.length < TOPIC_MIN_LENGTH) return `Use at least ${TOPIC_MIN_LENGTH} characters.`;
  if (topic.length > TOPIC_MAX_LENGTH) return `Keep it under ${TOPIC_MAX_LENGTH} characters.`;
  return null;
}
