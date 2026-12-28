import { MetaValue, TraceSpan } from '../../models/trace.model';
import { abstainText, errorText } from './stage-catalogue';
import { list, num, str } from './trace-view';

/** Durations as people read them: 0.4 ms, 123 ms, 4.2 s. */
export function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '—';
  if (ms < 1) return `${ms.toFixed(1)} ms`;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
}

export function fmtNumber(n: number | null | undefined, digits = 0): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  return n.toLocaleString('en-GB', { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function fmtScore(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  return Math.abs(n) >= 10 ? n.toFixed(2) : n.toFixed(4).replace(/0+$/, '').replace(/\.$/, '');
}

export function fmtMeta(value: MetaValue): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return `[${value.map((v) => fmtMeta(v)).join(', ')}]`;
  return String(value);
}

const plural = (n: number, one: string, many = `${one}s`) => `${fmtNumber(n)} ${n === 1 ? one : many}`;

/**
 * A few plain sentences about a stage, written only from values the trace recorded. A value the
 * stage didn't record produces no sentence (nothing is filled in).
 */
export function beginnerFacts(span: TraceSpan): string[] {
  const m = span.meta;
  const facts: string[] = [];
  const n = (k: string) => num(m, k);
  const s = (k: string) => str(m, k);
  switch (span.name) {
    case 'llm.inference': {
      const p = n('prompt_tokens');
      const o = n('output_tokens');
      if (p !== null) facts.push(`The model read ${plural(p, 'token')} of instructions.`);
      if (o !== null) facts.push(`It wrote ${plural(o, 'token')}${n('tokens_per_second') !== null ? `, at ${fmtNumber(n('tokens_per_second'), 1)} tokens per second` : ''}.`);
      if (n('load_ms') !== null) facts.push(`Ollama reported ${fmtMs(n('load_ms'))} loading the model.`);
      if (s('failure') === 'cut_off') facts.push('The reply was cut off before it finished.');
      if (s('failure') === 'empty_reply') facts.push('The reply was empty.');
      break;
    }
    case 'llm.attempt':
      if (n('attempt') !== null && n('of') !== null) facts.push(`Try ${n('attempt')} of at most ${n('of')}.`);
      if (m['retried'] === true) facts.push('It failed, so Explainify asked again.');
      break;
    case 'prompt.construction':
      if (n('system_chars') !== null && n('user_chars') !== null)
        facts.push(`The instructions were ${fmtNumber(n('system_chars')! + n('user_chars')!)} characters long.`);
      if (n('passages') !== null) facts.push(`They included ${plural(n('passages')!, 'passage')} from the document.`);
      if (n('rejected_claims')) facts.push(`They named ${plural(n('rejected_claims')!, 'sentence')} that failed the check last time.`);
      break;
    case 'retrieval.dense':
    case 'retrieval.bm25':
    case 'retrieval.fusion':
    case 'retrieval.rerank':
      if (n('hits') !== null) facts.push(`${plural(n('hits')!, 'passage')} came back.`);
      if (span.name === 'retrieval.bm25' && m['index_cached'] === true) facts.push('The keyword index was already built.');
      if (span.name === 'retrieval.bm25' && m['index_cached'] === false) facts.push('The keyword index was built for this request.');
      if (span.name === 'retrieval.fusion' && n('found_by_both') !== null)
        facts.push(`${plural(n('found_by_both')!, 'passage')} were found by both searches.`);
      break;
    case 'retrieval':
      if (n('candidates') !== null && n('relevant') !== null)
        facts.push(`${fmtNumber(n('relevant'))} of ${plural(n('candidates')!, 'passage')} were relevant enough.`);
      if (m['fallback'] === true) facts.push('A step wasn’t available, so a simpler search was used.');
      break;
    case 'context.selection':
      if (n('selected') !== null) facts.push(`${plural(n('selected')!, 'passage')} went to the AI.`);
      if (n('dropped_duplicates')) facts.push(`${plural(n('dropped_duplicates')!, 'repeat')} removed.`);
      if (n('dropped_for_budget')) facts.push(`${plural(n('dropped_for_budget')!, 'passage')} left out to stay within the size limit.`);
      break;
    case 'coverage.check':
      if (n('specific_terms') !== null)
        facts.push(`${plural(n('specific_terms')!, 'specific name')} in the question; ${fmtNumber(n('missing_terms'))} not in the document.`);
      break;
    case 'answer.verify': {
      const verdicts = list<string>(m, 'verdicts');
      if (verdicts.length)
        facts.push(`${fmtNumber(verdicts.filter((v) => v === 'supported').length)} of ${plural(verdicts.length, 'sentence')} backed by the passages.`);
      if (s('status')) facts.push(`Result: ${s('status')}.`);
      break;
    }
    case 'answer.abstain':
      if (s('reason')) facts.push(abstainText(s('reason')!));
      break;
    case 'model.load':
      if (m['loaded_here'] === true) facts.push('This request loaded the model into memory.');
      if (m['loaded_here'] === false) facts.push('Another request was loading this model; this one waited for it.');
      break;
    case 'model.predict':
    case 'model.encode':
      if (m['model_was_loaded'] === true) facts.push('The model was already in memory.');
      if (m['model_was_loaded'] === false) facts.push('The model wasn’t in memory when this started.');
      break;
    case 'graph.route':
      if (s('to_node')) facts.push(`Next: ${s('to_node') === '__end__' ? 'finish' : s('to_node')}.`);
      if (m['retry'] === true) facts.push('The answer failed the check, so it is written again.');
      if (s('abstain_reason')) facts.push(abstainText(s('abstain_reason')!));
      break;
    case 'memory.turns.read':
      if (n('turns_loaded') !== null) facts.push(`${plural(n('turns_loaded')!, 'earlier turn')} read.`);
      break;
    case 'memory.turn.save':
      if (m['saved'] === true) facts.push('Saved.');
      if (m['saved'] === false) facts.push('Not saved (the answer was still shown).');
      break;
    case 'quiz.shuffle': {
      const before = list<number>(m, 'correct_before');
      const after = list<number>(m, 'correct_after');
      if (before.length && after.length) {
        const moved = before.filter((b, i) => after[i] !== b).length;
        facts.push(`The correct answer moved in ${fmtNumber(moved)} of ${plural(before.length, 'question')}.`);
      }
      break;
    }
  }
  if (span.error) facts.push(errorText(span.error.code));
  return facts;
}
