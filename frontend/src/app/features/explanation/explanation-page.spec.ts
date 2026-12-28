import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Subject } from 'rxjs';
import { Explanation, ExplanationRequest, Quiz, QuizRequest } from '../../models/explanation.model';
import { ExplanationApi } from '../../services/explanation-api';
import { featuredSample, sampleQuiz } from '../../services/sample-data/sample-explanations';
import { ApiError } from '../../services/http-explanation-api';
import { TraceRegistry } from '../../services/trace-registry';
import { ExplanationPage } from './explanation-page';

/** A controllable fake: the test decides when (and whether) each response arrives. */
class FakeApi extends ExplanationApi {
  readonly calls: ExplanationRequest[] = [];
  readonly quizCalls: QuizRequest[] = [];
  response = new Subject<Explanation>();
  quizResponse = new Subject<Quiz>();
  explain(request: ExplanationRequest) {
    this.calls.push(request);
    this.response = new Subject<Explanation>();
    return this.response.asObservable();
  }
  quiz(request: QuizRequest) {
    this.quizCalls.push(request);
    this.quizResponse = new Subject<Quiz>();
    return this.quizResponse.asObservable();
  }
}

const LLM_EXPLANATION: Explanation = {
  ...featuredSample('simple'),
  title: 'Machines that learn from mistakes',
  source: 'llm',
  model: 'llama3.1',
};

describe('ExplanationPage', () => {
  async function setup(topic?: string, style?: string) {
    const api = new FakeApi();
    TestBed.configureTestingModule({
      imports: [ExplanationPage],
      providers: [provideRouter([]), { provide: ExplanationApi, useValue: api }],
    });
    const fixture = TestBed.createComponent(ExplanationPage);
    fixture.componentRef.setInput('topic', topic);
    fixture.componentRef.setInput('style', style);
    await fixture.whenStable();
    return { fixture, api, el: fixture.nativeElement as HTMLElement };
  }

  const button = (el: HTMLElement, text: string) =>
    [...el.querySelectorAll('button')].find((b) => b.textContent?.includes(text));

  it('shows the empty state when there is no topic', async () => {
    const { el, api } = await setup(undefined);
    expect(el.textContent).toContain('No topic yet');
    expect(api.calls.length).toBe(0);
  });

  it('shows loading, then the explanation cards and sample notice', async () => {
    const { fixture, el, api } = await setup('How neural networks learn', 'eli5');
    expect(el.querySelector('[aria-busy=true]')).not.toBeNull();
    expect(el.textContent).toContain('local AI model is writing');
    expect(api.calls[0]).toEqual({ topic: 'How neural networks learn', style: 'eli5' });

    api.response.next(featuredSample('eli5'));
    await fixture.whenStable();
    expect(el.querySelector('h1')?.textContent).toContain('How neural networks learn');
    expect(el.textContent).toContain('Analogy');
    expect(el.textContent).toContain('Mini quiz');
    expect(el.querySelector('app-sample-notice')).not.toBeNull();
  });

  it('shows the generated title and an AI notice naming the model', async () => {
    const { fixture, el, api } = await setup('How neural networks learn', 'simple');
    api.response.next(LLM_EXPLANATION);
    await fixture.whenStable();
    expect(el.querySelector('h1')?.textContent).toContain('Machines that learn from mistakes');
    expect(el.querySelector('.eyebrow')?.textContent).toContain('How neural networks learn');
    expect(el.querySelector('app-ai-notice')?.textContent).toContain('llama3.1');
    expect(el.querySelector('app-sample-notice')).toBeNull();
  });

  it('requests the quiz from the explanation text, then renders it', async () => {
    const { fixture, el, api } = await setup('How neural networks learn', 'simple');
    expect(api.quizCalls.length).toBe(0); // no quiz before there is an explanation

    api.response.next(LLM_EXPLANATION);
    await fixture.whenStable();
    expect(api.quizCalls.length).toBe(1);
    expect(api.quizCalls[0].topic).toBe('How neural networks learn');
    expect(api.quizCalls[0].explanation).toContain(LLM_EXPLANATION.explanation[0]);
    expect(el.textContent).toContain('Writing quiz questions');

    api.quizResponse.next(sampleQuiz('How neural networks learn'));
    await fixture.whenStable();
    expect(el.querySelector('app-quiz')).not.toBeNull();
    expect(el.textContent).toContain('0 of');
  });

  it('shows a quiz error with its own retry, keeping the explanation', async () => {
    const { fixture, el, api } = await setup('Black holes', 'simple');
    api.response.next(LLM_EXPLANATION);
    await fixture.whenStable();
    api.quizResponse.error(new Error('The local model took too long.'));
    await fixture.whenStable();

    expect(el.querySelector('.quiz-error')?.textContent).toContain('took too long');
    expect(el.querySelector('h1')).not.toBeNull(); // explanation still shown

    button(el.querySelector('.quiz-error')!, 'Try again')!.click();
    await fixture.whenStable();
    expect(api.quizCalls.length).toBe(2);
    expect(api.calls.length).toBe(1); // the explanation was not re-requested
  });

  it('falls back to the default style for an unknown style in the URL', async () => {
    const { api } = await setup('Black holes', 'pirate');
    expect(api.calls[0].style).toBe('simple');
  });

  it('shows an error state and retries on request', async () => {
    const { fixture, el, api } = await setup('Black holes', 'simple');
    api.response.error(new Error('Model timed out'));
    await fixture.whenStable();
    expect(el.querySelector('[role=alert]')?.textContent).toContain('Model timed out');

    button(el, 'Try again')!.click();
    await fixture.whenStable();
    expect(api.calls.length).toBe(2);
  });

  // --- Under the Hood entry links (Part 2) -------------------------------------------------------

  const TRACE_ID = 'abcdefabcdefabcdefabcdefabcdef12';
  const traceHref = (el: HTMLElement, label: string) =>
    [...el.querySelectorAll<HTMLAnchorElement>('app-trace-link a')]
      .find((a) => a.textContent?.includes(label))
      ?.getAttribute('href');

  it('links a traced explanation and its quiz to their own traces', async () => {
    const { fixture, el, api } = await setup('How neural networks learn', 'simple');
    const registry = TestBed.inject(TraceRegistry);
    const explanation = { ...LLM_EXPLANATION };
    registry.record(explanation, TRACE_ID, 'explain', true);
    api.response.next(explanation);
    await fixture.whenStable();
    expect(traceHref(el, 'See how this was made')).toBe(`/under-the-hood?trace=${TRACE_ID}`);

    const quiz = { ...sampleQuiz('How neural networks learn') };
    const quizTrace = 'f'.repeat(32);
    registry.record(quiz, quizTrace, 'quiz', true);
    api.quizResponse.next(quiz);
    await fixture.whenStable();
    expect(traceHref(el, 'See how this quiz was made')).toBe(`/under-the-hood?trace=${quizTrace}`);
  });

  it('offers "What happened behind the scenes?", and asking again with recording on repeats the request', async () => {
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
    });
    try {
      const { fixture, el, api } = await setup('How neural networks learn', 'simple');
      api.response.next(LLM_EXPLANATION);
      await fixture.whenStable();
      button(el, 'What happened behind the scenes?')!.click();
      await fixture.whenStable();
      expect(el.querySelector('app-behind-the-scenes')?.textContent).toContain('Recording is off');
      button(el, 'Switch recording on and ask again')!.click();
      await fixture.whenStable();
      expect(TestBed.inject(TraceRegistry).enabled()).toBe(true);
      expect(api.calls.length).toBe(2);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('shows no trace link for a result that was not traced', async () => {
    const { fixture, el, api } = await setup('How neural networks learn', 'simple');
    api.response.next(LLM_EXPLANATION);
    await fixture.whenStable();
    expect(el.querySelector('app-trace-link a')).toBeNull();
  });

  it('links a failed explanation to the trace of what went wrong', async () => {
    const { fixture, el, api } = await setup('How neural networks learn', 'simple');
    api.response.error(new ApiError('Ollama is not running.', 503, 'llm_unavailable', 'req', TRACE_ID));
    await fixture.whenStable();
    expect(traceHref(el, 'See what went wrong')).toBe(`/under-the-hood?trace=${TRACE_ID}`);
  });
});
