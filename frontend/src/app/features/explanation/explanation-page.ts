import { Component, DestroyRef, computed, effect, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed, toObservable, toSignal } from '@angular/core/rxjs-interop';
import { Router, RouterLink } from '@angular/router';
import {
  Observable,
  catchError,
  distinctUntilChanged,
  map,
  of,
  startWith,
  switchMap,
  tap,
  throwError,
} from 'rxjs';
import {
  DEFAULT_STYLE,
  deeperStyle,
  isExplanationStyle,
  simplerStyle,
  styleLabel,
} from '../../models/explanation-styles';
import { Explanation, ExplanationRequest, ExplanationStyle } from '../../models/explanation.model';
import {
  CONVERSATION_GONE,
  Conversation,
  FOLLOW_UP_PHRASES,
  MemoryState,
  PreferenceKind,
} from '../../models/memory.model';
import { validateTopic } from '../../models/topic-validation';
import { ExplanationApi } from '../../services/explanation-api';
import { errorCode, errorTraceId } from '../../services/http-explanation-api';
import { conversationStore } from '../../services/learner-session';
import { MemoryApi } from '../../services/memory-api';
import { TraceRegistry } from '../../services/trace-registry';
import { AiNotice } from '../../shared/components/ai-notice/ai-notice';
import { SampleNotice } from '../../shared/components/sample-notice/sample-notice';
import { StateMessage } from '../../shared/components/state-message/state-message';
import { StylePicker } from '../../shared/components/style-picker/style-picker';
import { TraceLink } from '../../shared/components/trace-link/trace-link';
import { conceptForTopic } from '../learn/ai-bridge';
import { Catalogue } from '../learn/catalogue';
import { ConceptSummary } from '../learn/catalogue.model';
import { NextStep, NextSteps } from './next-steps';
import { BehindTheScenes } from '../../shared/components/behind-the-scenes/behind-the-scenes';
import { Quiz } from '../quiz/quiz';
import { ExplanationState, QuizState } from './explanation-state';

/**
 * Results page. Data flow:
 *
 *   URL ?topic&style ──► input() signals ──► request (computed) ──► toObservable
 *        ──► switchMap(api.explain) ──► ExplanationState ──► toSignal ──► template
 *
 * `switchMap` cancels the previous in-flight request when the topic or style changes, so a slow
 * old response can never overwrite a newer one (a classic race-condition bug). With HttpClient,
 * "cancel" really aborts the browser request.
 *
 * The quiz is a second, dependent pipeline: once the explanation succeeds, its text is sent to
 * /api/quiz. The learner can read the explanation while the quiz is still being written.
 *
 * Conversations (Phase 5, Stage 4): each explanation is a turn in this tab's conversation, so
 * "Make it simpler" or "Compare the two" refer to what came before. A follow-up is sent as typed,
 * without a style (the server resolves it); the answer then replaces the URL with the topic and
 * style it resolved to, served from a one-entry cache so it isn't fetched twice. Without a
 * MemoryApi, or if the conversation can't be started, explanations work exactly as before.
 */
@Component({
  selector: 'app-explanation-page',
  imports: [
    RouterLink,
    StylePicker,
    Quiz,
    SampleNotice,
    AiNotice,
    StateMessage,
    TraceLink,
    BehindTheScenes,
    NextSteps,
  ],
  templateUrl: './explanation-page.html',
  styleUrls: ['./explanation-page.scss', './explanation-next.scss'],
})
export class ExplanationPage {
  private readonly api = inject(ExplanationApi);
  private readonly router = inject(Router);
  private readonly memory = inject(MemoryApi, { optional: true });
  private readonly destroyRef = inject(DestroyRef);
  private readonly traces = inject(TraceRegistry);

  /** Bound from query params by withComponentInputBinding(). Undefined when absent from the URL. */
  readonly topic = input<string | undefined>();
  readonly style = input<string | undefined>();

  /** Bumped by "Try again" to re-run the same request. */
  private readonly retryCount = signal(0);
  private readonly quizRetryCount = signal(0);

  /** The URL's style, falling back to the default if it's missing or not a real style. */
  protected readonly currentStyle = computed<ExplanationStyle>(() => {
    const s = this.style();
    return isExplanationStyle(s) ? s : DEFAULT_STYLE;
  });

  protected readonly simpler = computed(() => simplerStyle(this.currentStyle()));
  protected readonly deeper = computed(() => deeperStyle(this.currentStyle()));
  protected readonly styleLabel = styleLabel;

  // --- Conversation (Stage 4) ---------------------------------------------------------------
  protected readonly conversationsAvailable = this.memory !== null;
  protected readonly followUpPhrases = FOLLOW_UP_PHRASES;
  /** The follow-up being sent ("Make it simpler"), until its answer arrives. */
  private readonly pendingFollowUp = signal<{ text: string; n: number } | null>(null);
  /** The topic and style a follow-up resolved to, until the URL shows them. */
  private readonly awaitingUrl = signal<{ topic: string; style: string } | null>(null);
  private followUpCount = 0;
  protected readonly followUpText = signal('');
  protected readonly followUpError = signal<string | null>(null);
  protected readonly conversation = signal<Conversation | null>(null);
  /** Set when a conversation couldn't be started: explanations still work, follow-ups don't. */
  protected readonly conversationUnavailable = signal(false);
  protected readonly memoryState = signal<MemoryState | null>(null);
  protected readonly saveNotice = signal<string | null>(null);
  /** The 15 AI concepts (from the bundled catalogue), for the "how it works" bridge. */
  private readonly concepts = signal<readonly ConceptSummary[]>([]);
  private conversationId: string | null = conversationStore.get('explain');
  /** A follow-up's answer, kept for the URL change that follows it (no second request). */
  private cached: { key: string; data: Explanation } | null = null;
  private lastSuccess: { key: string; data: Explanation } | null = null;

  private readonly request = computed(() => ({
    topic: (this.topic() ?? '').trim(),
    style: this.currentStyle(),
    attempt: this.retryCount(),
    followUp: this.pendingFollowUp(),
  }));

  protected readonly state = toSignal(
    toObservable(this.request).pipe(
      // While a follow-up is pending, only the follow-up matters: the URL change its answer
      // causes must not start another request.
      distinctUntilChanged((a, b) => requestKey(a) === requestKey(b)),
      switchMap(({ topic, style, attempt, followUp }) => {
        if (followUp) return this.runFollowUp(followUp.text, attempt);
        if (!topic) return of<ExplanationState>({ status: 'empty' });
        const invalid = validateTopic(topic);
        if (invalid) return of<ExplanationState>({ status: 'invalid', message: invalid });

        const key = cacheKey(topic, style, attempt);
        if (this.cached?.key === key) return of(this.succeeded(this.cached.data, key, false));
        this.cached = null;
        return this.explainInConversation({ topic, style }, true).pipe(
          map((data) => this.succeeded(data, key)),
          startWith<ExplanationState>({ status: 'loading' }),
          catchError((err: unknown) =>
            of<ExplanationState>({ status: 'error', message: errorMessage(err), traceId: errorTraceId(err) }),
          ),
        );
      }),
    ),
    { initialValue: { status: 'loading' } as ExplanationState },
  );

  /** Non-null only once there is an explanation to build a quiz from. */
  private readonly quizRequest = computed(
    () => {
      const s = this.state();
      return s.status === 'success' ? { data: s.data, attempt: this.quizRetryCount() } : null;
    },
    // The same explanation shown again (a cached follow-up) is not a reason for a new quiz.
    { equal: (a, b) => a?.data === b?.data && a?.attempt === b?.attempt },
  );
  /** The last quiz, so an explanation that comes back on screen keeps its quiz. */
  private lastQuiz: { data: Explanation; attempt: number; state: QuizState } | null = null;

  protected readonly quizState = toSignal(
    toObservable(this.quizRequest).pipe(
      switchMap((req) => {
        if (!req) return of<QuizState>({ status: 'idle' });
        const last = this.lastQuiz;
        if (last && last.data === req.data && last.attempt === req.attempt) return of(last.state);
        const { topic } = req.data;
        return this.api.quiz({ topic, explanation: quizSourceText(req.data) }).pipe(
          map((quiz): QuizState =>
            quiz.questions.length > 0
              ? { status: 'success', questions: quiz.questions, traceId: this.traces.idFor(quiz) }
              : { status: 'error', message: 'No quiz questions came back. Try again.' },
          ),
          tap((state) => {
            if (state.status === 'success') this.lastQuiz = { ...req, state };
          }),
          startWith<QuizState>({ status: 'loading' }),
          catchError((err: unknown) =>
            of<QuizState>({ status: 'error', message: errorMessage(err), traceId: errorTraceId(err) }),
          ),
        );
      }),
    ),
    { initialValue: { status: 'idle' } as QuizState },
  );

  /** Changing style updates the URL; the URL change flows back in through the inputs. */
  protected changeStyle(style: ExplanationStyle): void {
    this.router.navigate([], { queryParams: { style }, queryParamsHandling: 'merge' });
  }

  /**
   * The concept that teaches this topic, when it is about AI ("How does ChatGPT work?" → LLM
   * fundamentals). A fixed alias lookup: no model call, and nothing for other topics.
   */
  protected readonly bridge = computed(() => {
    const s = this.state();
    if (s.status !== 'success') return null;
    const all = this.concepts();
    return conceptForTopic(all, s.data.topic) ?? conceptForTopic(all, s.data.title);
  });

  /** What the learner can do next, each pointing at a section that is on the page. */
  protected nextSteps(e: Explanation): NextStep[] {
    return [
      ...(this.conversationsAvailable ? [{ target: 'h-conversation', icon: '💬', label: 'Ask a follow-up' }] : []),
      { target: 'h-quiz', icon: '🧠', label: 'Take the quiz' },
      { target: 'style-switch', icon: '🎚️', label: 'Change style' },
      ...(e.followUpQuestions.length ? [{ target: 'h-follow', icon: '🔭', label: 'Related topics' }] : []),
    ];
  }

  protected explainFollowUp(question: string): void {
    this.router.navigate([], { queryParams: { topic: question }, queryParamsHandling: 'merge' });
  }

  protected retry(): void {
    this.retryCount.update((n) => n + 1);
  }

  protected retryQuiz(): void {
    this.quizRetryCount.update((n) => n + 1);
  }

  constructor() {
    inject(Catalogue)
      .loadMap()
      .then((m) => this.concepts.set(m.concepts))
      .catch(() => {}); // the bridge is optional: without the catalogue it simply isn't offered
    // A follow-up stays "pending" until the URL shows what it resolved to; only then does the
    // page go back to following the URL (and finds the answer in the cache). Waiting for the
    // inputs, not for navigate() to resolve, makes this independent of router timing.
    effect(() => {
      const awaiting = this.awaitingUrl();
      if (
        awaiting &&
        (this.topic() ?? '').trim() === awaiting.topic &&
        this.currentStyle() === awaiting.style
      ) {
        this.awaitingUrl.set(null);
        this.pendingFollowUp.set(null);
      }
    });
    if (this.memory?.hasSession()) {
      // Only an existing session: just reading a page never creates one.
      this.memory
        .memory()
        .pipe(takeUntilDestroyed(this.destroyRef))
        .subscribe({
          next: (m) => this.memoryState.set(m),
          error: () => this.memoryState.set(null),
        });
    }
  }

  // --- Follow-ups and the conversation (Stage 4) --------------------------------------------

  protected askFollowUp(text: string, event?: Event): void {
    event?.preventDefault();
    const followUp = text.trim();
    if (!followUp || this.pendingFollowUp() || this.state().status === 'loading') return;
    const invalid = validateTopic(followUp);
    this.followUpError.set(invalid);
    if (invalid) return;
    this.followUpText.set('');
    this.pendingFollowUp.set({ text: followUp, n: ++this.followUpCount });
  }

  protected newConversation(): void {
    const id = this.conversationId;
    this.setConversation(null);
    this.followUpError.set(null);
    if (id)
      this.memory
        ?.deleteConversation(id)
        .pipe(takeUntilDestroyed(this.destroyRef))
        .subscribe({ error: () => {} });
  }

  /** A turn as the panel lists it: what was typed, and what it was understood as. */
  protected turnLabel(turn: { question: string; resolved: string | null }): string {
    return turn.resolved ? `${turn.question} → ${turn.resolved}` : turn.question;
  }

  protected save(kind: PreferenceKind, value: string, label: string): void {
    if (!this.memory) return;
    this.saveNotice.set(null);
    this.memory
      .addPreference(kind, value)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: () => this.saveNotice.set(`Saved: ${label}.`),
        error: (err: unknown) => this.saveNotice.set(errorMessage(err)),
      });
  }

  /** Send the follow-up as typed; on success show it under the topic and style it resolved to. */
  private runFollowUp(text: string, attempt: number): Observable<ExplanationState> {
    const previous = this.lastSuccess;
    return this.explainInConversation({ topic: text }, false).pipe(
      map((data) => {
        this.followUpError.set(null);
        const key = cacheKey(data.topic, data.style, attempt);
        this.cached = { key, data };
        this.awaitingUrl.set({ topic: data.topic, style: data.style });
        this.router
          .navigate([], {
            queryParams: { topic: data.topic, style: data.style },
            queryParamsHandling: 'merge',
            replaceUrl: true,
          })
          .then(
            (ok) => ok || this.stopAwaitingUrl(),
            () => this.stopAwaitingUrl(),
          );
        return this.succeeded(data, key);
      }),
      startWith<ExplanationState>({ status: 'loading' }),
      catchError((err: unknown) => {
        // A follow-up that can't be answered ("nothing to compare yet") keeps the explanation
        // on screen and says why, instead of replacing the page with an error.
        this.followUpError.set(errorMessage(err));
        if (previous) this.cached = previous;
        queueMicrotask(() => this.pendingFollowUp.set(null));
        return of<ExplanationState>(
          previous
            ? { status: 'success', data: previous.data }
            : { status: 'error', message: errorMessage(err), traceId: errorTraceId(err) },
        );
      }),
    );
  }

  /**
   * Explain within the conversation, starting one if needed. A conversation that has expired or
   * vanished is replaced by a new one: for a new topic the request is simply resent; for a
   * follow-up it is an error (there is nothing left to follow up on).
   */
  private explainInConversation(
    request: ExplanationRequest,
    resendIfGone: boolean,
  ): Observable<Explanation> {
    return this.ensureConversation().pipe(
      switchMap((id) =>
        this.api.explain(id ? { ...request, conversationId: id } : request).pipe(
          catchError((err: unknown) => {
            if (!id || !CONVERSATION_GONE.includes(errorCode(err) ?? ''))
              return throwError(() => err);
            this.setConversation(null);
            if (!resendIfGone) return throwError(() => err);
            return this.ensureConversation().pipe(
              switchMap((fresh) =>
                this.api.explain(fresh ? { ...request, conversationId: fresh } : request),
              ),
            );
          }),
        ),
      ),
    );
  }

  private ensureConversation(): Observable<string | null> {
    if (!this.memory) return of(null);
    if (this.conversationId) return of(this.conversationId);
    return this.memory.startConversation('explain').pipe(
      tap((c) => {
        this.setConversation(c.id);
        this.conversationUnavailable.set(false);
        this.memoryStateRefresh();
      }),
      map((c) => c.id),
      catchError(() => {
        this.conversationUnavailable.set(true);
        return of(null);
      }),
    );
  }

  /** Navigation didn't happen: show the follow-up's answer under the current URL anyway. */
  private stopAwaitingUrl(): void {
    const answer = this.cached;
    this.awaitingUrl.set(null);
    if (answer) {
      this.cached = {
        key: cacheKey((this.topic() ?? '').trim(), this.currentStyle(), this.retryCount()),
        data: answer.data,
      };
    }
    this.pendingFollowUp.set(null);
  }

  private memoryStateRefresh(): void {
    if (this.memoryState() || !this.memory) return;
    this.memory
      .memory()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({ next: (m) => this.memoryState.set(m), error: () => {} });
  }

  private setConversation(id: string | null): void {
    this.conversationId = id;
    conversationStore.set('explain', id);
    if (!id) this.conversation.set(null);
  }

  private succeeded(data: Explanation, key: string, fresh = true): ExplanationState {
    const state: ExplanationState = { status: 'success', data };
    this.lastSuccess = { key, data };
    if (fresh && data.conversation && this.memory) {
      this.memory
        .conversation(data.conversation.id)
        .pipe(takeUntilDestroyed(this.destroyRef))
        .subscribe({ next: (c) => this.conversation.set(c), error: () => {} });
    }
    return state;
  }
}

function requestKey(r: {
  topic: string;
  style: string;
  attempt: number;
  followUp: { text: string; n: number } | null;
}): string {
  return r.followUp ? `follow-up ${r.followUp.n}` : cacheKey(r.topic, r.style, r.attempt);
}

function cacheKey(topic: string, style: string, attempt: number): string {
  return `${topic}\u0000${style}\u0000${attempt}`;
}

function errorMessage(err: unknown): string {
  return err instanceof Error && err.message ? err.message : 'Something went wrong.';
}

/** The text the quiz is grounded in: exactly what the learner was shown. */
function quizSourceText(e: Explanation): string {
  return [e.summary, ...e.explanation, `Key takeaways: ${e.keyTakeaways.join(' ')}`].join('\n\n');
}
