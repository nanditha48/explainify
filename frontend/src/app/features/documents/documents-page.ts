import { Component, DestroyRef, computed, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Observable, catchError, map, of, switchMap, throwError } from 'rxjs';
import { Router, RouterLink } from '@angular/router';
import {
  AskResponse,
  DocumentInfo,
  HISTORY_TURNS,
  HistoryTurn,
  MAX_UPLOAD_MB,
  RETRIEVAL_MODES,
  RetrievalMode,
  SearchResponse,
  validatePdfFile,
  validateQuestion,
} from '../../models/document.model';
import { CONVERSATION_GONE, ConversationTurn } from '../../models/memory.model';
import { DocumentsApi } from '../../services/documents-api';
import { errorCode, errorTraceId } from '../../services/http-explanation-api';
import { conversationStore } from '../../services/learner-session';
import { MemoryApi } from '../../services/memory-api';
import { StateMessage } from '../../shared/components/state-message/state-message';
import { TraceLink } from '../../shared/components/trace-link/trace-link';
import { BehindTheScenes } from '../../shared/components/behind-the-scenes/behind-the-scenes';
import { AnswerCard } from './answer-card';
import { RetrievalComparison } from './retrieval-comparison';

/** The retrieval lab's side-by-side comparison for one question. */
export type Comparison =
  | { status: 'loading' }
  | { status: 'done'; response: SearchResponse }
  | { status: 'error'; message: string };

/** One question in the conversation with a document. */
export interface Turn {
  id: number;
  question: string;
  status: 'loading' | 'done' | 'error';
  /** Retrieval mode chosen in the lab; undefined = the server's default. */
  mode?: RetrievalMode;
  response?: AskResponse;
  error?: string;
  /** The failed request's execution trace, when it was traced (Under the Hood). */
  traceId?: string;
  comparison?: Comparison;
}

/** Remembers whether the (developer-facing) retrieval lab is open. */
export const LAB_STORAGE_KEY = 'explainify.retrievalLab';

type ListState = { status: 'loading' } | { status: 'ready' } | { status: 'error'; message: string };

/** How often to re-check documents that are still processing. */
export const POLL_MS = 1500;

/**
 * Document learning page: upload PDFs, watch them get processed, ask questions with citations.
 * The selected document lives in the URL (?doc=ID), like the topic on the explanation page.
 */
@Component({
  selector: 'app-documents-page',
  imports: [RouterLink, StateMessage, AnswerCard, RetrievalComparison, TraceLink, BehindTheScenes],
  templateUrl: './documents-page.html',
  styleUrl: './documents-page.scss',
})
export class DocumentsPage {
  private readonly api = inject(DocumentsApi);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);
  /** Stage 4: optional. Without it, follow-ups use the turns kept in this page (as before). */
  private readonly memory = inject(MemoryApi, { optional: true });

  /** Bound from the ?doc= query parameter. */
  readonly doc = input<string | undefined>();

  protected readonly documents = signal<DocumentInfo[]>([]);
  protected readonly listState = signal<ListState>({ status: 'loading' });
  protected readonly uploading = signal<{ filename: string; percent: number } | null>(null);
  protected readonly uploadError = signal<string | null>(null);
  protected readonly dragging = signal(false);
  protected readonly deletingId = signal<number | null>(null);
  protected readonly question = signal('');
  protected readonly questionTouched = signal(false);
  private readonly turnsByDoc = signal<Record<number, Turn[]>>({});
  /** Earlier turns of a document's server conversation, restored after a reload (text only). */
  private readonly restoredByDoc = signal<Record<number, ConversationTurn[]>>({});
  protected readonly conversationNotice = signal<string | null>(null);

  /**
   * Retrieval lab (Phase 4): optional diagnostics for experimenting with retrieval methods.
   * Closed by default, so the normal experience stays free of technical detail.
   */
  protected readonly labOpen = signal(readLabPreference());
  protected readonly labMode = signal<RetrievalMode | ''>('');
  protected readonly retrievalModes = RETRIEVAL_MODES;

  protected readonly maxUploadMb = MAX_UPLOAD_MB;
  protected readonly selectedId = computed(() => Number(this.doc()) || null);
  protected readonly selected = computed(
    () => this.documents().find((d) => d.id === this.selectedId()) ?? null,
  );
  protected readonly turns = computed(() => this.turnsByDoc()[this.selectedId() ?? -1] ?? []);
  protected readonly restored = computed(() => this.restoredByDoc()[this.selectedId() ?? -1] ?? []);
  protected readonly hasConversation = computed(
    () => this.turns().length > 0 || this.restored().length > 0,
  );
  /** One question at a time per page: prevents duplicate submissions while the model works. */
  protected readonly asking = computed(() => this.turns().some((t) => t.status === 'loading'));
  protected readonly questionError = computed(() => validateQuestion(this.question()));

  private pollTimer?: ReturnType<typeof setTimeout>;
  private nextTurnId = 1;

  constructor() {
    this.load();
    const initial = Number(this.doc()) || null;
    queueMicrotask(() => {
      const id = this.selectedId() ?? initial;
      if (id !== null) this.restoreConversation(id);
    });
    this.destroyRef.onDestroy(() => clearTimeout(this.pollTimer));
  }

  // --- Document list ---------------------------------------------------------------------------

  protected load(): void {
    clearTimeout(this.pollTimer);
    this.api
      .list()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (docs) => {
          this.documents.set(docs);
          this.listState.set({ status: 'ready' });
          this.schedulePoll();
        },
        error: (err: Error) => this.listState.set({ status: 'error', message: err.message }),
      });
  }

  /** While anything is processing, re-fetch the list so statuses update by themselves. */
  private schedulePoll(): void {
    clearTimeout(this.pollTimer);
    if (this.documents().some((d) => d.status === 'processing')) {
      this.pollTimer = setTimeout(() => this.load(), POLL_MS);
    }
  }

  protected select(id: number | null): void {
    this.router.navigate([], { queryParams: { doc: id } });
    if (id !== null) this.restoreConversation(id);
  }

  protected remove(doc: DocumentInfo): void {
    if (this.deletingId() !== null) return;
    if (!confirm(`Delete “${doc.filename}” and everything learned from it?`)) return;
    this.deletingId.set(doc.id);
    this.api
      .delete(doc.id)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: () => {
          this.deletingId.set(null);
          this.documents.update((docs) => docs.filter((d) => d.id !== doc.id));
          this.turnsByDoc.update(({ [doc.id]: _, ...rest }) => rest);
          this.restoredByDoc.update(({ [doc.id]: _, ...rest }) => rest);
          conversationStore.set(`doc.${doc.id}`, null); // deleted with the document on the server
          if (this.selectedId() === doc.id) this.select(null);
        },
        error: (err: Error) => {
          this.deletingId.set(null);
          this.uploadError.set(err.message);
        },
      });
  }

  // --- Upload ----------------------------------------------------------------------------------

  protected onFileChosen(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = ''; // so choosing the same file again still triggers (change)
    if (file) this.startUpload(file);
  }

  protected onDrop(event: DragEvent): void {
    event.preventDefault();
    this.dragging.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) this.startUpload(file);
  }

  startUpload(file: File): void {
    if (this.uploading()) return; // one upload at a time
    const invalid = validatePdfFile(file);
    this.uploadError.set(invalid);
    if (invalid) return;

    this.uploading.set({ filename: file.name, percent: 0 });
    this.api
      .upload(file)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (event) => {
          if (event.type === 'progress') {
            this.uploading.set({ filename: file.name, percent: event.percent });
            return;
          }
          this.uploading.set(null);
          this.documents.update((docs) => [event.document, ...docs]);
          this.select(event.document.id);
          this.schedulePoll();
        },
        error: (err: Error) => {
          this.uploading.set(null);
          this.uploadError.set(err.message);
        },
      });
  }

  // --- Questions -------------------------------------------------------------------------------

  protected submitQuestion(event: Event, box?: HTMLTextAreaElement): void {
    event.preventDefault();
    this.questionTouched.set(true);
    const doc = this.selected();
    if (!doc || doc.status !== 'ready' || this.asking() || this.questionError()) return;

    const turn: Turn = {
      id: this.nextTurnId++,
      question: this.question().trim(),
      status: 'loading',
      mode: (this.labOpen() && this.labMode()) || undefined,
    };
    this.question.set('');
    if (box) box.value = ''; // clear the field even if it was filled programmatically
    this.questionTouched.set(false);
    this.runTurn(doc.id, turn);
  }

  protected retry(turn: Turn): void {
    const id = this.selectedId();
    if (id === null || this.asking()) return;
    this.runTurn(id, { ...turn, status: 'loading', error: undefined, traceId: undefined });
  }

  private runTurn(documentId: number, turn: Turn): void {
    const history = this.historyBefore(documentId, turn.id);
    this.setTurn(documentId, turn);
    this.conversationNotice.set(null);
    const options = { mode: turn.mode, history, diagnostics: this.labOpen() };
    this.askInConversation(documentId, turn.question, options)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (response) =>
          this.patchTurn(documentId, turn.id, { status: 'done', response, comparison: undefined }),
        error: (err: Error) =>
          this.patchTurn(documentId, turn.id, {
            status: 'error',
            error: err.message,
            traceId: errorTraceId(err),
          }),
      });
  }

  // --- Conversation (Stage 4) ----------------------------------------------------------------

  /**
   * Ask within the document's server conversation, so follow-ups work after a reload too. If
   * the conversation can't be started, ask with this page's history, as before Stage 4. If it
   * has expired, start a new one and say so.
   */
  private askInConversation(
    documentId: number,
    question: string,
    options: { mode?: RetrievalMode; history: HistoryTurn[]; diagnostics: boolean },
  ) {
    const ask = (conversationId: string | null) =>
      this.api.ask(documentId, question, conversationId ? { ...options, conversationId } : options);
    return this.ensureConversation(documentId).pipe(
      switchMap((id) =>
        ask(id).pipe(
          catchError((err: unknown) => {
            if (!id || !CONVERSATION_GONE.includes(errorCode(err) ?? ''))
              return throwError(() => err);
            conversationStore.set(`doc.${documentId}`, null);
            this.restoredByDoc.update(({ [documentId]: _, ...rest }) => rest);
            this.conversationNotice.set(
              'The earlier conversation had expired, so a new one was started.',
            );
            return this.ensureConversation(documentId).pipe(switchMap((fresh) => ask(fresh)));
          }),
        ),
      ),
    );
  }

  private ensureConversation(documentId: number): Observable<string | null> {
    if (!this.memory) return of(null);
    const known = conversationStore.get(`doc.${documentId}`);
    if (known) return of(known);
    return this.memory.startConversation('document', documentId).pipe(
      map((c) => {
        conversationStore.set(`doc.${documentId}`, c.id);
        return c.id;
      }),
      catchError(() => of(null)),
    );
  }

  /** After a reload, show what this tab's conversation with the document already covered. */
  private restoreConversation(documentId: number): void {
    const id = conversationStore.get(`doc.${documentId}`);
    if (!this.memory || !id || (this.turnsByDoc()[documentId] ?? []).length) return;
    this.memory
      .conversation(id)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (c) => this.restoredByDoc.update((all) => ({ ...all, [documentId]: c.turns })),
        error: () => conversationStore.set(`doc.${documentId}`, null), // expired or gone: start afresh
      });
  }

  protected newConversation(): void {
    const documentId = this.selectedId();
    if (documentId === null || this.asking()) return;
    const id = conversationStore.get(`doc.${documentId}`);
    conversationStore.set(`doc.${documentId}`, null);
    this.turnsByDoc.update(({ [documentId]: _, ...rest }) => rest);
    this.restoredByDoc.update(({ [documentId]: _, ...rest }) => rest);
    this.conversationNotice.set(null);
    if (id && this.memory) {
      this.memory
        .deleteConversation(id)
        .pipe(takeUntilDestroyed(this.destroyRef))
        .subscribe({ error: () => {} });
    }
  }

  /** The last few answered turns before this one, so the server can resolve "it", "what about …". */
  private historyBefore(documentId: number, turnId: number): HistoryTurn[] {
    const turns = this.turnsByDoc()[documentId] ?? [];
    return turns
      .filter((t) => t.id < turnId && t.status === 'done' && t.response)
      .slice(-HISTORY_TURNS)
      .map((t) => ({ question: t.question, answer: t.response!.answer }));
  }

  // --- Retrieval lab ---------------------------------------------------------------------------

  protected setLabOpen(open: boolean): void {
    this.labOpen.set(open);
    try {
      localStorage.setItem(LAB_STORAGE_KEY, open ? '1' : '0');
    } catch {
      // Storage can be unavailable (private mode); the lab then just isn't remembered.
    }
  }

  /** Run all four retrieval methods for a turn's question (retrieval only, no LLM). */
  protected compare(turn: Turn): void {
    const documentId = this.selectedId();
    if (documentId === null || turn.comparison?.status === 'loading') return;
    this.setTurn(documentId, { ...turn, comparison: { status: 'loading' } });
    this.api
      .search(documentId, turn.question)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (response) =>
          this.patchTurn(documentId, turn.id, { comparison: { status: 'done', response } }),
        error: (err: Error) =>
          this.patchTurn(documentId, turn.id, {
            comparison: { status: 'error', message: err.message },
          }),
      });
  }

  protected comparisonResult(turn: Turn): SearchResponse | null {
    return turn.comparison?.status === 'done' ? turn.comparison.response : null;
  }

  protected comparisonError(turn: Turn): string | null {
    return turn.comparison?.status === 'error' ? turn.comparison.message : null;
  }

  protected citedChunkIds(turn: Turn): number[] {
    return turn.response?.sources.filter((s) => s.cited).map((s) => s.chunkId) ?? [];
  }

  /** Update fields of the CURRENT version of a turn (it may have changed since a request started). */
  private patchTurn(documentId: number, turnId: number, patch: Partial<Turn>): void {
    const current = this.turnsByDoc()[documentId]?.find((t) => t.id === turnId);
    if (current) this.setTurn(documentId, { ...current, ...patch });
  }

  private setTurn(documentId: number, turn: Turn): void {
    this.turnsByDoc.update((all) => {
      const turns = all[documentId] ?? [];
      const exists = turns.some((t) => t.id === turn.id);
      return {
        ...all,
        [documentId]: exists ? turns.map((t) => (t.id === turn.id ? turn : t)) : [...turns, turn],
      };
    });
  }

  protected formatSize(bytes: number): string {
    return bytes < 1024 * 1024
      ? `${Math.max(1, Math.round(bytes / 1024))} KB`
      : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
}

function readLabPreference(): boolean {
  try {
    return localStorage.getItem(LAB_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}
