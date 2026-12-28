import { Component, computed, input } from '@angular/core';
import { Trace, TraceSpan } from '../../models/trace.model';
import { fmtMs, fmtNumber, fmtScore } from './format';
import { ExplainMode, abstainText, errorText } from './stage-catalogue';
import { answerAttempts, byName, descendants, first, list, modelCalls, num, str } from './trace-view';

interface Claim {
  verdict: string;
  entailment: number | null;
  contradiction: number | null;
  evidence: string | null;
  citations: number | null;
  fabricated: number | null;
}

const VERDICT_TEXT: Record<string, string> = {
  supported: 'backed by the passages',
  unsupported: 'not backed by the passages',
  contradicted: 'contradicted by the passages',
  skipped: 'not a statement to check',
  unchecked: 'not checked (checking model unavailable)',
};

/**
 * Retries and abstention, as they happened: each answer attempt with its verification, the
 * decision taken after it, LLM calls that needed another try, and why Explainify declined to
 * answer. Only recorded stages appear.
 */
@Component({
  selector: 'app-attempts-panel',
  template: `
    @for (a of attempts(); track a.n) {
      <article class="attempt" [class.retried]="a.retried" [class.failed]="!a.retried && a.status !== null && a.status !== 'supported' && a.status !== 'partial'">
        <header>
          <h4>Attempt {{ a.n }}{{ a.isRetry ? (mode() === 'beginner' ? ' — written again' : ' (is_retry)') : '' }}</h4>
          <span class="ms">{{ fmt(a.generate.durationMs) }} writing{{ a.verify ? ' · ' + fmt(a.verify.durationMs) + ' checking' : '' }}</span>
        </header>
        @if (a.llmTries > 1) {
          <p class="sub">The AI needed {{ a.llmTries }} tries to give a usable reply.</p>
        }
        @if (a.rejected) {
          <p class="sub">
            {{ mode() === 'beginner' ? 'This time the AI was told which ' + a.rejected + ' sentence(s) failed the check before.' : 'rejected_claims=' + a.rejected + ' passed to the prompt' }}
          </p>
        }
        @if (a.verify; as v) {
          <p class="verdict" [class]="a.status ?? ''">
            {{ mode() === 'beginner' ? 'Check result:' : 'verification.status =' }} <strong>{{ a.status }}</strong>
          </p>
          @if (a.claims.length) {
            <table class="claims">
              <caption class="visually-hidden">Each sentence of attempt {{ a.n }} and how it was checked</caption>
              <thead>
                <tr>
                  <th scope="col">Sentence</th>
                  <th scope="col">Verdict</th>
                  <th scope="col">Entailment (needs ≥ {{ score(a.threshold) }})</th>
                  @if (mode() === 'technical') {
                    <th scope="col">Contradiction (≥ {{ score(a.contradictionThreshold) }} rejects)</th>
                    <th scope="col">Evidence</th>
                  }
                </tr>
              </thead>
              <tbody>
                @for (c of a.claims; track $index) {
                  <tr>
                    <td>#{{ $index + 1 }}</td>
                    <td><span class="chip" [class]="c.verdict">{{ mode() === 'beginner' ? verdictText(c.verdict) : c.verdict }}</span></td>
                    <td>
                      @if (c.entailment !== null) {
                        <span class="meter" aria-hidden="true">
                          <span class="fill" [style.width.%]="c.entailment * 100"></span>
                          @if (a.threshold !== null) {
                            <span class="threshold" [style.left.%]="a.threshold * 100"></span>
                          }
                        </span>
                        {{ score(c.entailment) }}
                      } @else {
                        —
                      }
                    </td>
                    @if (mode() === 'technical') {
                      <td>{{ score(c.contradiction) }}</td>
                      <td>{{ c.evidence ?? '—' }}{{ c.fabricated ? ' · ' + c.fabricated + ' made-up citation(s)' : '' }}</td>
                    }
                  </tr>
                }
              </tbody>
            </table>
            <p class="hint">Sentences are numbered, not shown: traces never include the answer’s text.</p>
          }
        } @else {
          <p class="sub">This attempt was not checked{{ a.notCheckedWhy ? ': ' + a.notCheckedWhy : '' }}.</p>
        }
        @if (a.next; as n) {
          <p class="next" [class.retry]="n.meta['retry'] === true">
            <span aria-hidden="true">↳</span>
            @if (n.meta['retry'] === true) {
              {{ mode() === 'beginner' ? 'Not good enough, so the answer was written again.' : 'route verify → generate (retry, attempts ' + n.meta['attempts'] + '/' + n.meta['max_attempts'] + ')' }}
            } @else if (n.meta['to_node'] === 'abstain') {
              {{ mode() === 'beginner' ? 'Explainify decided not to answer.' : 'route → abstain (' + n.meta['abstain_reason'] + ')' }}
            } @else {
              {{ mode() === 'beginner' ? 'Good enough: on to the reply.' : 'route → ' + n.meta['to_node'] }}
            }
          </p>
        }
      </article>
    }

    @if (abstain(); as ab) {
      <article class="abstain">
        <h4>{{ mode() === 'beginner' ? 'Why there was no answer' : 'answer.abstain' }}</h4>
        <p>{{ abstainText(reason(ab)) }}</p>
        <p class="sub">
          @if (ab.meta['model_called'] === false) {
            {{ mode() === 'beginner' ? 'The AI model was never asked, so no time was spent writing a guess.' : 'model_called=false: no LLM call was made' }}
          } @else {
            {{ mode() === 'beginner' ? 'The AI had written ' + attempts().length + ' answer(s) before this decision.' : 'model_called=true · retries=' + ab.meta['retries'] }}
          }
          @if (missing(ab)) {
            · {{ missing(ab) }} term(s) from the question not found in the document
          }
        </p>
        @if (mode() === 'technical') {
          <p class="sub"><code>reason={{ reason(ab) }}</code></p>
        }
      </article>
    }

    @if (llmRetries().length) {
      <article class="llm-retries">
        <h4>{{ mode() === 'beginner' ? 'Asking the AI again' : 'llm.generate_structured retries' }}</h4>
        @for (c of llmRetries(); track c.call.id) {
          <ol class="tries">
            @for (t of c.attempts; track t.id) {
              <li [class.failed]="t.status === 'error'">
                Try {{ t.meta['attempt'] }}: {{ t.status === 'error' ? (mode() === 'beginner' ? errorText(t.error?.code ?? '') : t.error?.code) : 'usable reply' }}
                <span class="ms">{{ fmt(t.durationMs) }}</span>
              </li>
            }
          </ol>
        }
      </article>
    }

    @if (nothingToShow()) {
      <p class="none">
        No retries and no abstention: every step succeeded on its first try.
      </p>
    }
  `,
  styleUrl: './attempts-panel.scss',
})
export class AttemptsPanel {
  readonly trace = input.required<Trace>();
  readonly mode = input<ExplainMode>('beginner');

  protected readonly fmt = fmtMs;
  protected readonly score = fmtScore;
  protected readonly abstainText = abstainText;
  protected readonly errorText = errorText;

  protected readonly attempts = computed(() =>
    answerAttempts(this.trace()).map((a) => {
      const v = a.verify?.meta ?? {};
      const verdicts = list<string>(v, 'verdicts');
      const ent = list<number | null>(v, 'entailment');
      const con = list<number | null>(v, 'contradiction');
      const ev = list<string | null>(v, 'evidence_from');
      const cit = list<number | null>(v, 'citations');
      const fab = list<number | null>(v, 'fabricated');
      const claims: Claim[] = verdicts.map((verdict, i) => ({
        verdict,
        entailment: ent[i] ?? null,
        contradiction: con[i] ?? null,
        evidence: ev[i] ?? null,
        citations: cit[i] ?? null,
        fabricated: fab[i] ?? null,
      }));
      const prompt = descendants(this.trace(), a.generate).find((s) => s.name === 'prompt.construction');
      const llm = descendants(this.trace(), a.generate).filter((s) => s.name === 'llm.attempt');
      return {
        ...a,
        isRetry: a.generate.meta['is_retry'] === true,
        rejected: prompt ? (num(prompt.meta, 'rejected_claims') ?? 0) : 0,
        llmTries: llm.length,
        status: str(v, 'status'),
        threshold: num(v, 'entailment_threshold'),
        contradictionThreshold: num(v, 'contradiction_threshold'),
        claims,
        retried: a.next?.meta['retry'] === true,
        notCheckedWhy:
          a.generate.meta['model_supported'] === false
            ? 'the AI said the passages don’t answer the question'
            : a.generate.status === 'error'
              ? errorText(a.generate.error?.code ?? '')
              : null,
      };
    }),
  );

  protected readonly abstain = computed<TraceSpan | undefined>(() => first(this.trace(), 'answer.abstain'));

  /** LLM calls that needed more than one try (explanations, quizzes, rewrites, answers). */
  protected readonly llmRetries = computed(() => modelCalls(this.trace()).filter((c) => c.attempts.length > 1 || c.attempts.some((t) => t.status === 'error')));

  protected readonly nothingToShow = computed(
    () =>
      !this.abstain() &&
      !this.llmRetries().length &&
      this.attempts().length <= 1 &&
      !this.attempts().some((a) => a.retried) &&
      byName(this.trace(), 'llm.inference').length > 0 &&
      this.trace().outcome.status === 'ok',
  );

  protected verdictText(v: string): string {
    return VERDICT_TEXT[v] ?? v;
  }

  protected reason(span: TraceSpan): string {
    return str(span.meta, 'reason') ?? '';
  }

  protected missing(span: TraceSpan): string | null {
    const n = num(span.meta, 'missing_terms');
    return n ? fmtNumber(n) : null;
  }
}
