/**
 * A TypeScript copy of backend/app/services/memory/followups.py::detect_intent and its INTENTS
 * patterns (the same regular expressions, case-insensitive). Checked against
 * recorded/goldens/intents.json.
 */
export type Intent = 'compare' | 'previous' | 'another_example' | 'simpler' | 'deeper' | 'again';

export const INTENTS: [Intent, RegExp][] = [
  ['compare', new RegExp(
    String.raw`\bcompare (the two|them|both|these|those|the last two)\b|^compare( them)?\W*$|` +
    String.raw`\b(difference|differences) between (them|the two|these|those|both)\b|` +
    String.raw`\bhow (do|are|does) (they|the two|these|those) (differ|different|compare)`, 'i')],
  ['previous', new RegExp(
    String.raw`\b(previous|earlier) (concept|topic|one|thing|idea)\b|\bgo back to\b|` +
    String.raw`\bback to (the )?(previous|earlier|first|last) (one|topic|concept)\b|` +
    String.raw`\b(the )?(other|first) (one|topic|concept)\b`, 'i')],
  ['another_example', new RegExp(
    String.raw`^(please |can you |could you )?((give|show|tell) (me|us) )?` +
    String.raw`(another|a different|one more|a new|some other|more) examples?\b`, 'i')],
  ['simpler', new RegExp(
    String.raw`\b(make|explain|say|put) (it|that|this) (simpler|easier|more simply)\b|^(even |much |a bit )?simpler\b|` +
    String.raw`\bsimpler (please|version|words|terms)\b|\bmore simply\b|\bless (technical|complicated)\b|` +
    String.raw`\bdon'?t (get|understand) (it|that|this)\b|\btoo (complicated|complex|hard|difficult|technical)\b|` +
    String.raw`\blike i'?m (five|5)\b|\beli5\b`, 'i')],
  ['deeper', new RegExp(
    String.raw`\b(go|dig|explain( it| that)?) deeper\b|^deeper\W*$|\bmore detail(ed|s)?\b|\bmore technical\b|` +
    String.raw`\bin (more )?depth\b|\bmore advanced\b`, 'i')],
  ['again', new RegExp(
    String.raw`\b(explain|say|tell me|go over|describe) (that|it|this) again\b|^(again|repeat( that)?|one more time)\W*$|` +
    String.raw`\bexplain again\b|\bonce more\b`, 'i')],
];

/** A fixed phrasing is short: "make it simpler please", not "why do simpler organisms…". */
export const MAX_INTENT_WORDS = 8;

export function wordCount(text: string): number {
  return text.split(/\s+/).filter(Boolean).length;
}

export function detectIntent(text: string): Intent | null {
  if (wordCount(text) > MAX_INTENT_WORDS) return null;
  const lowered = text.toLowerCase().trim();
  return INTENTS.find(([, pattern]) => pattern.test(lowered))?.[0] ?? null;
}
