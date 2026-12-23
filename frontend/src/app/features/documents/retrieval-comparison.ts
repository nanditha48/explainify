import { Component, computed, input } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import {
  ModeResults,
  SearchHit,
  SearchResponse,
  retrievalModeLabel,
} from '../../models/document.model';

/**
 * Retrieval lab: what each retrieval method found for one question, side by side.
 *
 * Every method's score is shown on its OWN scale (cosine, BM25, RRF, cross-encoder logit), never
 * converted into a common "% match", because the numbers aren't comparable across methods.
 * Passages the answer actually cited are highlighted, so you can see which method found them.
 */
@Component({
  selector: 'app-retrieval-comparison',
  imports: [DecimalPipe],
  template: `
    <section class="compare" aria-label="Retrieval comparison">
      <p class="intro">
        How each method ranked passages for this question.
        <span class="legend cited-mark">cited</span> = used in the answer ·
        <span class="legend weak-mark">below threshold</span> = not relevant enough to send to the
        model.
      </p>
      <div class="grid">
        @for (m of response().results; track m.requestedMode) {
          <div class="col">
            <h4>{{ label(m) }}</h4>
            <p class="meta">{{ m.latencyMs | number: '1.0-1' }} ms · {{ scale(m) }}</p>
            @if (m.fallback) {
              <p class="fallback" role="note">{{ m.fallback }}</p>
            }
            <ol>
              @for (h of m.hits; track h.chunkId) {
                <li [class.cited]="cited().has(h.chunkId)" [class.weak]="!h.relevant">
                  <p class="meta">
                    <strong>#{{ h.rank }}</strong> · page {{ h.pageNumber }} · {{ score(m, h) }}
                    @if (cited().has(h.chunkId)) {
                      · <span class="cited-mark">cited</span>
                    }
                    @if (!h.relevant) {
                      · <span class="weak-mark">below threshold</span>
                    }
                  </p>
                  <p class="excerpt" [title]="h.excerpt">{{ h.excerpt }}</p>
                </li>
              } @empty {
                <li class="empty">Nothing found: no passage shares a word with the question.</li>
              }
            </ol>
          </div>
        }
      </div>
    </section>
  `,
  styles: `
    .compare {
      margin-top: var(--space-3);
      padding: var(--space-3);
      border: 1px dashed var(--border);
      border-radius: var(--radius-md);
      background: var(--surface-muted);
    }
    .intro {
      margin: 0 0 var(--space-3);
      font-size: var(--text-xs);
      color: var(--ink-muted);
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr));
      gap: var(--space-3);
    }
    h4 {
      margin: 0;
      font-size: var(--text-sm);
    }
    .meta {
      margin: 0 0 var(--space-2);
      font-size: var(--text-xs);
      color: var(--ink-muted);
    }
    .fallback {
      margin: 0 0 var(--space-2);
      padding: var(--space-2);
      border-radius: var(--radius-sm);
      background: var(--warning-soft);
      color: var(--warning-ink);
      font-size: var(--text-xs);
    }
    ol {
      display: grid;
      gap: var(--space-2);
      margin: 0;
      padding: 0;
      list-style: none;
    }
    li {
      padding: var(--space-2);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--surface);
      &.cited {
        border-color: var(--accent-border);
        box-shadow: inset 3px 0 0 var(--accent-border);
      }
      &.weak {
        opacity: 0.6;
      }
      &.empty {
        font-size: var(--text-xs);
        color: var(--ink-muted);
      }
    }
    .excerpt {
      display: -webkit-box;
      margin: 0;
      overflow: hidden;
      font-size: var(--text-xs);
      -webkit-line-clamp: 4;
      -webkit-box-orient: vertical;
    }
    .legend,
    .cited-mark,
    .weak-mark {
      font-weight: 700;
    }
    .cited-mark {
      color: var(--accent);
    }
    .weak-mark {
      color: var(--warning-ink);
    }
  `,
})
export class RetrievalComparison {
  readonly response = input.required<SearchResponse>();
  /** Chunks the answer cited, to highlight them in every column. */
  readonly citedChunkIds = input<number[]>([]);

  protected readonly cited = computed(() => new Set(this.citedChunkIds()));

  protected label(m: ModeResults): string {
    const label = retrievalModeLabel(m.requestedMode);
    return m.mode === m.requestedMode ? label : `${label} → ${retrievalModeLabel(m.mode)}`;
  }

  /** What the number on each passage means for this method. */
  protected scale(m: ModeResults): string {
    switch (m.mode) {
      case 'dense':
        return 'cosine similarity (−1 to 1)';
      case 'bm25':
        return 'BM25 score (0 to ∞)';
      case 'hybrid':
        return 'RRF score, with each method’s rank';
      default:
        return 'cross-encoder score (≈ −11 to +11)';
    }
  }

  protected score(m: ModeResults, h: SearchHit): string {
    const s = h.scores;
    const r = h.ranks;
    switch (m.mode) {
      case 'dense':
        return `cos ${fmt(s.dense, 3)}`;
      case 'bm25':
        return `BM25 ${fmt(s.bm25, 2)}`;
      case 'hybrid':
        return `RRF ${fmt(s.fusion, 4)} (dense ${rank(r.dense)}, BM25 ${rank(r.bm25)})`;
      default:
        return `rerank ${fmt(s.rerank, 2)} (was hybrid ${rank(r.fusion)})`;
    }
  }
}

function fmt(value: number | null, digits: number): string {
  return value === null ? '–' : value.toFixed(digits);
}

function rank(value: number | null): string {
  return value === null ? 'not found' : `#${value}`;
}
