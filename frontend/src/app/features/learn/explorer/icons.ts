/**
 * The picture on each node: a familiar object for what the part does. The keywords are checked by
 * the catalogue generator (ICONS in backend/learning_tools/build_catalogue.py).
 */
export const ICONS: Record<string, string> = {
  screen: '🖥️',
  door: '🚪',
  spark: '✨',
  answer: '📖',
  flow: '🔀',
  scroll: '📜',
  plug: '🔌',
  scissors: '✂️',
  library: '📚',
  compass: '🧭',
  search: '🔤',
  merge: '🤝',
  podium: '🏆',
  magnifier: '🔎',
  chip: '⚙️',
  brain: '🧠',
  check: '✅',
  recorder: '📼',
  grade: '🎓',
  notebook: '📓',
  person: '👤',
  flask: '🧪',
};

export function iconFor(keyword: string): string {
  return ICONS[keyword] ?? '•';
}

/** One colour family per layer, used as the node's accent (CSS custom properties in map-canvas). */
export const LAYER_HUE: Record<string, number> = {
  interface: 210,
  api: 190,
  orchestration: 250,
  retrieval: 150,
  models: 320,
  quality: 35,
  memory: 280,
  training: 0,
};
