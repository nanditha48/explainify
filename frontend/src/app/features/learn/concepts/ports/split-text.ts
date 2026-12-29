/**
 * A TypeScript copy of backend/app/services/chunking.py::split_text and _best_cut, with Python's
 * str.rfind / str.find semantics. Checked against recorded/goldens/split-text.json.
 */

/** Python text.rfind(sub, start, end). */
function rfind(text: string, sub: string, start: number, end: number): number {
  if (end - sub.length < start) return -1;
  const i = text.lastIndexOf(sub, end - sub.length);
  return i >= start ? i : -1;
}

/** Python text.find(sub, start, end) (a negative start counts from the end, as in Python). */
function find(text: string, sub: string, start: number, end: number): number {
  const from = start < 0 ? Math.max(0, start + text.length) : start;
  const i = text.indexOf(sub, from);
  return i !== -1 && i + sub.length <= end ? i : -1;
}

function bestCut(text: string, start: number, end: number): number {
  const halfway = start + Math.floor((end - start) / 2);
  for (const boundary of ['. ', '? ', '! ', '\n']) {
    const cut = rfind(text, boundary, halfway, end);
    if (cut !== -1) return cut + 1;
  }
  const cut = rfind(text, ' ', halfway, end);
  return cut !== -1 ? cut : end;
}

export interface Piece {
  text: string;
  /** Where the piece starts and ends in the stripped text, before its own trimming. */
  start: number;
  end: number;
}

export function splitWithPositions(input: string, size: number, overlap: number): { text: string; pieces: Piece[] } {
  if (!(overlap >= 0 && overlap < size)) throw new RangeError('overlap must be >= 0 and smaller than size');
  const text = input.trim();
  const pieces: Piece[] = [];
  let start = 0;
  while (start < text.length) {
    let end = Math.min(start + size, text.length);
    if (end < text.length) end = bestCut(text, start, end);
    const piece = text.slice(start, end).trim();
    if (piece) pieces.push({ text: piece, start, end });
    if (end >= text.length) break;
    let nextStart = end - overlap;
    const space = find(text, ' ', nextStart, end);
    if (overlap && space !== -1) nextStart = space + 1;
    start = Math.max(nextStart, start + 1);
  }
  return { text, pieces };
}

export function splitText(text: string, size: number, overlap: number): string[] {
  return splitWithPositions(text, size, overlap).pieces.map((p) => p.text);
}
