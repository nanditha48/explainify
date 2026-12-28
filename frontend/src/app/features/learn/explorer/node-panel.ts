import { Component, computed, inject, input, linkedSignal, output, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { Provenance } from '../../../shared/components/provenance/provenance';
import { fmtMs } from '../../under-the-hood/format';
import { ExplainMode } from '../../under-the-hood/stage-catalogue';
import { Catalogue, ComponentRun, LAYER_LABELS, usedBy } from '../catalogue';
import { CodeEntry, SystemComponent, SystemMap } from '../catalogue.model';
import { CodePanel } from '../code-panel';
import { Parts, RichText } from '../rich-text';
import { ChunksDemo } from './demos/chunks-demo';
import { ContextDemo } from './demos/context-demo';
import { FusionDemo } from './demos/fusion-demo';
import { GraphDemo } from './demos/graph-demo';
import { McpDemo } from './demos/mcp-demo';
import { MeaningDemo } from './demos/meaning-demo';
import { RerankDemo } from './demos/rerank-demo';
import { TokensDemo } from './demos/tokens-demo';
import { VerifyDemo } from './demos/verify-demo';
import { WordsDemo } from './demos/words-demo';
import { EdgeState } from './map-canvas';
import { LAYER_HUE, iconFor } from './icons';

export type PanelLevel = 'understand' | 'see' | 'built' | 'code';
export const LEVELS: { id: PanelLevel; label: string }[] = [
  { id: 'understand', label: 'What is it?' },
  { id: 'see', label: 'See it' },
  { id: 'built', label: 'How it works in Explainify' },
  { id: 'code', label: 'Explore the code' },
];

/** Which small demonstration explains each part (parts without one show their input → output). */
export const DEMOS: Record<string, string> = {
  ollama: 'tokens',
  prompts: 'context',
  'rag-answering': 'context',
  ingestion: 'chunks',
  'dense-retrieval': 'meaning',
  'local-models': 'meaning',
  pgvector: 'meaning',
  bm25: 'words',
  'retrieval-service': 'words',
  'hybrid-rrf': 'fusion',
  reranker: 'rerank',
  verification: 'verify',
  langgraph: 'graph',
  mcp: 'mcp',
};

/**
 * One part of Explainify, in four levels: what it is in everyday words, a small demonstration,
 * how it's built (technical names, real relationships), and finally the actual code, collapsed
 * until asked for.
 */
@Component({
  selector: 'app-node-panel',
  imports: [RouterLink, Provenance, Parts, RichText, CodePanel,
    TokensDemo, ChunksDemo, MeaningDemo, WordsDemo, FusionDemo, RerankDemo, ContextDemo, VerifyDemo, GraphDemo, McpDemo],
  templateUrl: './node-panel.html',
  styleUrls: ['./node-panel.scss', './node-panel-head.scss'],
})
export class NodePanel {
  private readonly catalogue = inject(Catalogue);

  readonly component = input.required<SystemComponent>();
  readonly map = input.required<SystemMap>();
  readonly mode = input<ExplainMode>('beginner');
  /** How it took part in the overlaid request, or null without one. */
  readonly run = input<ComponentRun | null>(null);
  readonly edgeStates = input<Map<string, EdgeState> | null>(null);

  readonly select = output<string | null>();
  /** A part this panel points at (a connection being hovered or focused), for the map to mark. */
  readonly hover = output<string | null>();

  protected readonly levels = LEVELS;
  /** Back to level 1 whenever another part is selected. */
  protected readonly level = linkedSignal<string, PanelLevel>({ source: () => this.component().id, computation: () => 'understand' });
  protected readonly layers = LAYER_LABELS;
  protected readonly fmt = fmtMs;

  protected readonly icon = computed(() => iconFor(this.component().learn.icon));
  protected readonly hue = computed(() => LAYER_HUE[this.component().layer] ?? 220);
  protected readonly demo = computed(() => DEMOS[this.component().id] ?? null);
  protected readonly uses = computed(() =>
    this.component().dependsOn.map((d) => ({ ...d, target: this.find(d.to) })),
  );
  protected readonly usedByList = computed(() => usedBy(this.map(), this.component().id));

  /** Code entries the learner opened (loaded on demand). */
  protected readonly opened = signal(new Map<string, CodeEntry | 'loading' | 'missing'>());

  protected runSteps(r: ComponentRun): number {
    return r.spans.reduce((n, s) => n + s.count, 0);
  }

  protected runFailed(r: ComponentRun): number {
    return r.spans.reduce((n, s) => n + s.failed, 0);
  }

  protected setLevel(l: PanelLevel): void {
    this.level.set(l);
  }

  protected find(id: string): SystemComponent | undefined {
    return this.map().components.find((c) => c.id === id);
  }

  protected conceptTitle(id: string): string {
    return this.map().concepts.find((c) => c.id === id)?.title ?? id;
  }

  protected edgeState(from: string, to: string): EdgeState | null {
    return this.edgeStates()?.get(`${from}>${to}`) ?? null;
  }

  protected toggleCode(id: string, open: boolean): void {
    if (!open || this.opened().has(id)) return;
    this.setOpened(id, 'loading');
    void this.catalogue.entry(id).then(
      (e) => this.setOpened(id, e ?? 'missing'),
      () => this.setOpened(id, 'missing'),
    );
  }

  protected entryOf(id: string): CodeEntry | null {
    const e = this.opened().get(id);
    return e && typeof e === 'object' ? e : null;
  }

  protected statusOf(id: string): 'loading' | 'missing' | null {
    const e = this.opened().get(id);
    return e === 'loading' || e === 'missing' ? e : null;
  }

  private setOpened(id: string, v: CodeEntry | 'loading' | 'missing'): void {
    const next = new Map(this.opened());
    next.set(id, v);
    this.opened.set(next);
  }
}
