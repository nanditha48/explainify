import { Component, computed, input } from '@angular/core';
import { AskResponse, retrievalModeLabel } from '../../models/document.model';
import { TraceLink } from '../../shared/components/trace-link/trace-link';

/**
 * One answer from the document, with the evidence behind it. Showing sources lets the learner
 * check the answer against the document itself, which matters because the model can still
 * misread a passage.
 */
@Component({
  selector: 'app-answer-card',
  imports: [TraceLink],
  template: `
    @let r = response();
    <div class="answer">
      @if (r.supported) {
        <p class="badge ok">From your document{{ pagesLabel() ? ' · ' + pagesLabel() : '' }}</p>
      } @else {
        <p class="badge no">Not covered by this document</p>
      }
      @if (r.rewrittenQuestion) {
        <p class="note">Answering: “{{ r.rewrittenQuestion }}”</p>
      }
      <p class="prose">{{ r.answer }}</p>
      @let v = r.verification;
      @if (v?.status === 'partial') {
        <p class="note warn" role="note">
          Only part of the answer could be checked against your document, so the rest was left out.
        </p>
      } @else if (v?.status === 'unverified') {
        <p class="note warn" role="note">
          This answer couldn’t be double-checked against the document right now.
        </p>
      } @else if (missingTerms().length) {
        <p class="note" role="note">
          Your document doesn’t mention {{ quoteList(missingTerms()) }}.
        </p>
      }

      @if (r.generalKnowledge) {
        <aside class="general" aria-label="General knowledge, not from the document">
          <strong>Beyond the document</strong> (general knowledge, not from your PDF):
          {{ r.generalKnowledge }}
        </aside>
      }

      @if (diagnostics() && r.retrieval; as info) {
        <p class="diagnostics">
          Retrieved with {{ modeLabel(info.mode) }} · {{ info.relevant }} of
          {{ info.retrieved }} passages relevant
          @if (info.droppedDuplicates) {
            · {{ info.droppedDuplicates }} duplicate{{ info.droppedDuplicates > 1 ? 's' : '' }}
            removed
          }
          @if (info.timingsMs['total'] !== undefined) {
            · {{ info.timingsMs['total'].toFixed(0) }} ms
          }
        </p>
        @if (info.fallback) {
          <p class="diagnostics warn" role="note">{{ info.fallback }}</p>
        }
        @if (v) {
          <p class="diagnostics">
            Verification: {{ v.status }}{{ v.reason ? ' (' + v.reason + ')' : '' }}
            @if (v.claimsChecked) {
              · {{ v.claimsSupported }} of {{ v.claimsChecked }} statements supported
            }
            @if (v.retries) {
              · {{ v.retries }} retry
            }
            @if (r.trace?.rewrite?.decision === 'rejected') {
              · rewrite rejected ({{ rewriteRejection() }})
            }
          </p>
        }
        @if (workflowPath()) {
          <p class="diagnostics">Workflow: {{ workflowPath() }}</p>
        }
      }

      @if (r.sources.length) {
        <details class="sources">
          <summary>Sources · {{ r.sources.length }} passages retrieved</summary>
          <ol>
            @for (s of r.sources; track s.chunkId) {
              <li [class.cited]="s.cited">
                <p class="meta">
                  [{{ s.sourceNumber }}] Page {{ s.pageNumber }}
                  @if (s.similarity !== null) {
                    · {{ (s.similarity * 100).toFixed(0) }}% match
                  }
                  @if (s.cited) {
                    · <strong>cited</strong>
                  }
                </p>
                <blockquote>{{ s.excerpt }}</blockquote>
              </li>
            }
          </ol>
        </details>
      }
      <p class="trace-row"><app-trace-link [result]="r" /></p>
    </div>
  `,
  styles: `
    .trace-row {
      margin: var(--space-2) 0 0;
    }
    .answer {
      display: flex;
      flex-direction: column;
      gap: var(--space-3);
    }
    .badge {
      align-self: flex-start;
      margin: 0;
      padding: 2px var(--space-3);
      border-radius: 999px;
      font-size: var(--text-xs);
      font-weight: 700;
      &.ok {
        background: var(--success-soft);
        color: var(--success);
      }
      &.no {
        background: var(--warning-soft);
        color: var(--warning-ink);
      }
    }
    .prose {
      margin: 0;
      white-space: pre-line;
    }
    .note {
      margin: 0;
      font-size: var(--text-sm);
      color: var(--ink-muted);
      &.warn {
        color: var(--warning-ink);
      }
    }
    .general {
      padding: var(--space-3) var(--space-4);
      border-left: 3px solid var(--accent-border);
      border-radius: var(--radius-sm);
      background: var(--surface-muted);
      font-size: var(--text-sm);
      color: var(--ink-muted);
    }
    .diagnostics {
      margin: 0;
      font-size: var(--text-xs);
      color: var(--ink-muted);
      &.warn {
        color: var(--warning-ink);
      }
    }
    .sources summary {
      cursor: pointer;
      font-size: var(--text-sm);
      color: var(--ink-muted);
    }
    ol {
      display: grid;
      gap: var(--space-3);
      margin: var(--space-3) 0 0;
      padding: 0;
      list-style: none;
    }
    li {
      padding: var(--space-3);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      &.cited {
        border-color: var(--accent-border);
      }
    }
    .meta {
      margin: 0 0 var(--space-2);
      font-size: var(--text-xs);
      color: var(--ink-muted);
    }
    blockquote {
      margin: 0;
      max-height: 10rem;
      overflow: auto;
      font-size: var(--text-sm);
    }
  `,
})
export class AnswerCard {
  readonly response = input.required<AskResponse>();
  /** Show how the passages were retrieved (retrieval lab only). */
  readonly diagnostics = input(false);

  protected readonly modeLabel = retrievalModeLabel;

  /** Terms the question named that the document never mentions (why it wasn't answered). */
  protected readonly missingTerms = computed(() => {
    const v = this.response().verification;
    return v?.reason === 'not_in_document' ? v.missingTerms : [];
  });

  /** The path the answer took through the workflow graph, e.g. "generate → verify → generate → …". */
  protected readonly workflowPath = computed(() => {
    const steps = this.response().trace?.steps ?? [];
    return steps.map((s) => s.node.replace('_', ' ')).join(' → ');
  });

  /** Why the follow-up wasn't rewritten, in the lab's words. */
  protected readonly rewriteRejection = computed(() => {
    const rw = this.response().trace?.rewrite;
    if (!rw) return '';
    if (rw.rejectedFor === 'dropped_terms')
      return `would lose ${this.quoteList(rw.droppedTerms ?? [])}`;
    if (rw.rejectedFor === 'too_long') return 'copied too much of the conversation';
    return `new terms: ${rw.newTerms.join(', ')}`;
  });

  protected quoteList(terms: string[]): string {
    return terms.map((t) => `“${t}”`).join(', ');
  }

  protected readonly pagesLabel = computed(() => {
    const pages = this.response().pages;
    if (!pages.length) return '';
    return (pages.length === 1 ? 'page ' : 'pages ') + pages.join(', ');
  });
}
