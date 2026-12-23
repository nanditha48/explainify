import { ExplanationStyle, ExplanationStyleOption } from './explanation.model';

/** Ordered from most approachable to most rigorous; "simplify" and "go deeper" walk this scale. */
export const EXPLANATION_STYLES: readonly ExplanationStyleOption[] = [
  { id: 'eli5', label: "Like I'm Five", description: 'Tiny words, big ideas.', icon: '🧸' },
  { id: 'simple', label: 'Simple', description: 'Plain language, no jargon.', icon: '☀️' },
  {
    id: 'bollywood',
    label: 'Bollywood',
    description: 'Drama, heroes and a plot twist.',
    icon: '🎬',
  },
  { id: 'gossip', label: 'Gossip', description: 'Spill the tea on the topic.', icon: '☕' },
  {
    id: 'technical',
    label: 'Technical',
    description: 'Precise terms and the mechanics.',
    icon: '⚙️',
  },
];

export const DEFAULT_STYLE: ExplanationStyle = 'simple';

export function isExplanationStyle(value: unknown): value is ExplanationStyle {
  return EXPLANATION_STYLES.some((s) => s.id === value);
}

export function styleLabel(style: ExplanationStyle): string {
  return EXPLANATION_STYLES.find((s) => s.id === style)?.label ?? style;
}

/**
 * The style one step simpler / one step deeper than `style`, or null at either end.
 * Bollywood and gossip are "flavours" rather than depth levels, so simplifying them goes to Simple
 * and going deeper goes to Technical.
 */
export function simplerStyle(style: ExplanationStyle): ExplanationStyle | null {
  if (style === 'eli5') return null;
  if (style === 'technical') return 'simple';
  return style === 'simple' ? 'eli5' : 'simple';
}

export function deeperStyle(style: ExplanationStyle): ExplanationStyle | null {
  if (style === 'technical') return null;
  return style === 'eli5' ? 'simple' : 'technical';
}
