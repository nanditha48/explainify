import { Station, StationKind } from './journey';
import { ExplainMode, StageInfo, stageInfo, stageLabel } from './stage-catalogue';

/**
 * Words for the journey's stations. Server stations use the stage catalogue (the same text as the
 * timeline); the two browser stations are described here. Unknown stages keep their real name.
 */

const BROWSER: Record<'browser.sent' | 'browser.received', StageInfo> = {
  'browser.sent': {
    title: 'Your browser sends the request',
    beginner: 'The Explainify page (Angular) packs up what you asked and sends it to the backend over HTTP.',
    technical: 'Angular HttpClient POST, through the session and trace interceptors (X-Explainify-Trace: 1).',
  },
  'browser.received': {
    title: 'The answer arrives',
    beginner: 'The backend’s reply comes back to the page, which shows it to you.',
    technical: 'HttpResponse received by the interceptor; the page renders the typed response.',
  },
};

export function stationInfo(s: Station): StageInfo | null {
  if (s.kind === 'browser') return BROWSER[s.name as keyof typeof BROWSER];
  return stageInfo(s.name);
}

export function stationLabel(s: Station, mode: ExplainMode): string {
  if (s.kind === 'browser') return mode === 'technical' ? s.name : BROWSER[s.name as keyof typeof BROWSER].title;
  const base = stageLabel(s.name, mode);
  return s.group ? `${base} · ${s.group}` : base;
}

/** A small, decorative symbol per kind of station (the label always says what it is). */
export const KIND_GLYPH: Record<StationKind, string> = {
  browser: '🖥',
  api: '⇄',
  service: '⚙',
  memory: '🗂',
  prompt: '✎',
  model: '✦',
  retrieval: '🔎',
  context: '▤',
  verify: '✓',
  answer: '↩',
  tool: '🔧',
  other: '•',
};

export const KIND_LABEL: Record<StationKind, string> = {
  browser: 'Browser',
  api: 'API',
  service: 'Service',
  memory: 'Memory',
  prompt: 'Prompt',
  model: 'Language model',
  retrieval: 'Retrieval',
  context: 'Context',
  verify: 'Verification',
  answer: 'Answer',
  tool: 'Tool',
  other: 'Other step',
};

export function ordinal(n: number): string {
  return n === 2 ? '2nd' : n === 3 ? '3rd' : `${n}th`;
}
