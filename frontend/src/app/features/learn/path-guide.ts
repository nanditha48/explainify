import { ConceptSummary, LearningPath, SystemMap } from './catalogue.model';
import { ConceptState } from './progress';

/** Every concept in the suggested reading order: path by path, then by order within a path. */
export function readingOrder(map: SystemMap): ConceptSummary[] {
  const byId = new Map(map.concepts.map((c) => [c.id, c]));
  return map.paths.flatMap((p) =>
    p.concepts.map((id) => byId.get(id)).filter((c): c is ConceptSummary => !!c),
  );
}

/** The concepts a concept builds on, as summaries (unknown ids are dropped). */
export function buildsOn(map: SystemMap, concept: ConceptSummary): ConceptSummary[] {
  const byId = new Map(map.concepts.map((c) => [c.id, c]));
  return concept.buildsOn.map((id) => byId.get(id)).filter((c): c is ConceptSummary => !!c);
}

/**
 * What to suggest next: the first concept, in reading order, that isn't understood yet and whose
 * prerequisites all are; failing that, the first one that isn't understood; null when all are.
 * Only a suggestion: every concept can always be opened.
 */
export function suggestNext(
  map: SystemMap,
  stateOf: (id: string) => ConceptState,
): ConceptSummary | null {
  const order = readingOrder(map);
  const open = order.filter((c) => stateOf(c.id) !== 'understood');
  return open.find((c) => c.buildsOn.every((b) => stateOf(b) === 'understood')) ?? open[0] ?? null;
}

export interface PathProgress {
  path: LearningPath;
  stops: ConceptSummary[];
  explored: number;
  understood: number;
}

/** Each path with its concepts and how many of them are explored and understood. */
export function pathProgress(
  map: SystemMap,
  stateOf: (id: string) => ConceptState,
): PathProgress[] {
  const byId = new Map(map.concepts.map((c) => [c.id, c]));
  return map.paths.map((path) => {
    const stops = path.concepts.map((id) => byId.get(id)).filter((c): c is ConceptSummary => !!c);
    const states = stops.map((c) => stateOf(c.id));
    return {
      path,
      stops,
      explored: states.filter((s) => s !== 'new').length,
      understood: states.filter((s) => s === 'understood').length,
    };
  });
}

/** Labels for a state, in words (never colour alone). */
export const STATE_LABEL: Record<ConceptState, string> = {
  new: 'Not started',
  explored: 'Explored',
  understood: 'Understood',
};
