import { Component, computed, input } from '@angular/core';
import { Trace, TraceSpan } from '../../models/trace.model';
import { fmtMs, fmtScore } from './format';
import { ExplainMode, errorText } from './stage-catalogue';
import { Lane, Ranked, list, num, ranking, retrievalView, str } from './trace-view';

const LANE_TEXT: Record<Lane['key'], { beginner: string; technical: string }> = {
  embed: { beginner: 'Question → numbers', technical: 'embed_query' },
  dense: { beginner: 'Search by meaning', technical: 'dense (pgvector cosine)' },
  bm25: { beginner: 'Search by keywords', technical: 'BM25' },
  fusion: { beginner: 'Combine both', technical: 'RRF fusion' },
  rerank: { beginner: 'Re-read carefully', technical: 'cross-encoder rerank' },
  similarity: { beginner: 'Fill in scores', technical: 'similarity lookup' },
};

/**
 * One retrieval run, as lanes on its own time axis: the bars are where each stage really started
 * and ended, so the dense and BM25 searches show side by side when they ran at the same time.
 */
@Component({
  selector: 'app-retrieval-branches',
  template: `
    @let v = view();
    <p class="lead">
      @if (mode() === 'beginner') {
        Explainify searched your document
        @if (v.overlapMs !== null) {
          <strong>two ways at the same time</strong> — by meaning and by keywords — then combined the results.
        } @else {
          using <strong>{{ modeName() }}</strong> only.
        }
      } @else {
        mode <code>{{ modeName() }}</code>
        @if (requested() && requested() !== modeName()) {
          (requested <code>{{ requested() }}</code>)
        }
        · top_k {{ topK() ?? '—' }} · {{ fmt(v.span.durationMs) }}
      }
    </p>

    <div class="lanes" role="list">
      @for (lane of v.lanes; track lane.span.id) {
        <div class="lane" role="listitem" [class.error]="lane.span.status === 'error'">
          <div class="lane-name">{{ laneName(lane) }}</div>
          <div class="lane-track" aria-hidden="true">
            <span class="lane-bar" [class]="lane.key" [style.left.%]="left(lane.span)" [style.width.%]="width(lane.span)"></span>
            @for (m of lane.model; track m.id) {
              <span
                class="lane-bar model"
                [class.load]="m.name === 'model.load'"
                [style.left.%]="left(m)"
                [style.width.%]="width(m)"
              ></span>
            }
          </div>
          <div class="lane-ms">
            {{ fmt(lane.span.durationMs) }}
            @if (lane.span.status === 'error') {
              <span class="err">· {{ mode() === 'technical' ? lane.span.error?.code : 'failed' }}</span>
            }
          </div>
        </div>
      }
    </div>

    @if (v.overlapMs !== null) {
      <p class="note">
        @if (v.overlapMs > 0) {
          The keyword and meaning searches were running at the same time for {{ fmt(v.overlapMs) }}{{
            mode() === 'technical' ? ' (asyncio.gather; each timed by its own span)' : ''
          }}.
        } @else {
          The two searches did not overlap in time on this request.
        }
      </p>
    }
    @if (loadInside()) {
      <p class="note">The thin inner bar inside a step marks time spent loading a model into memory on this request.</p>
    }
    @if (v.fallback; as f) {
      <p class="note warn" role="note">
        {{ mode() === 'beginner' ? 'The careful re-reading model wasn’t available, so the combined results were used as they were.' : 'fallback ' + f.meta['from_mode'] + ' → ' + f.meta['to_mode'] + ' (' + f.meta['reason'] + ')' }}
      </p>
    }

    @if (tables().length) {
      <div class="tables">
        @for (t of tables(); track t.key) {
          <section class="ranking">
            <h4>{{ t.title }}</h4>
            <ol>
              @for (r of t.rows; track r.chunkId) {
                <li>
                  <span class="chunk">chunk {{ r.chunkId }}</span>
                  <span class="score">{{ score(r) }}</span>
                  @if (t.key === 'rerank' && moved(r.chunkId, $index); as m) {
                    <span class="moved" [class.up]="m > 0">{{ m > 0 ? '▲' + m : '▼' + -m }}</span>
                  }
                </li>
              }
            </ol>
            <p class="scale">{{ t.scale }}</p>
          </section>
        }
      </div>
      <p class="hint">
        Chunk numbers identify passages without showing their text. Scores are the ones each method
        actually computed; they are on different scales and are not comparable across columns.
      </p>
    }
  `,
  styleUrl: './retrieval-branches.scss',
})
export class RetrievalBranches {
  readonly trace = input.required<Trace>();
  readonly span = input.required<TraceSpan>();
  readonly mode = input<ExplainMode>('beginner');

  protected readonly view = computed(() => retrievalView(this.trace(), this.span()));
  protected readonly fmt = fmtMs;
  protected readonly errorText = errorText;

  protected readonly modeName = computed(() => str(this.span().meta, 'mode') ?? str(this.span().meta, 'requested_mode') ?? '');
  protected readonly requested = computed(() => str(this.span().meta, 'requested_mode'));
  protected readonly topK = computed(() => num(this.span().meta, 'top_k'));
  protected readonly loadInside = computed(() => this.view().lanes.some((l) => l.model.some((m) => m.name === 'model.load')));

  protected readonly tables = computed(() => {
    const beginner = this.mode() === 'beginner';
    const out: { key: Lane['key']; title: string; rows: Ranked[]; scale: string }[] = [];
    for (const lane of this.view().lanes) {
      if (!['dense', 'bm25', 'fusion', 'rerank'].includes(lane.key) || lane.span.status === 'error') continue;
      const rows = ranking(lane.span);
      if (!rows.length) continue;
      const scale = {
        dense: 'cosine similarity, −1 to 1',
        bm25: 'BM25 score, 0 and up',
        fusion: 'RRF score',
        rerank: 'cross-encoder logit (higher = more relevant)',
      }[lane.key as 'dense'];
      out.push({ key: lane.key, title: beginner ? LANE_TEXT[lane.key].beginner : LANE_TEXT[lane.key].technical, rows, scale });
    }
    return out;
  });

  /** Rank movement of a chunk from the fused order to the reranked order (both recorded). */
  protected moved(chunkId: number, index: number): number | null {
    const rerank = this.view().lanes.find((l) => l.key === 'rerank')?.span;
    const before = rerank ? list<number>(rerank.meta, 'order_before') : [];
    const was = before.indexOf(chunkId);
    if (was < 0 || was === index) return null;
    return was - index;
  }

  protected laneName(lane: Lane): string {
    return this.mode() === 'beginner' ? LANE_TEXT[lane.key].beginner : LANE_TEXT[lane.key].technical;
  }

  protected score(r: Ranked): string {
    return fmtScore(r.score);
  }

  protected left(s: TraceSpan): number {
    const base = this.span();
    const total = Math.max(base.durationMs, 0.001);
    return Math.max(0, Math.min(100, ((s.startMs - base.startMs) / total) * 100));
  }

  protected width(s: TraceSpan): number {
    const total = Math.max(this.span().durationMs, 0.001);
    return Math.max(0.5, (s.durationMs / total) * 100);
  }
}
