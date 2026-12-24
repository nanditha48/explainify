import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { Subject } from 'rxjs';
import { Explanation, ExplanationRequest, Quiz, QuizRequest } from '../../models/explanation.model';
import { ExplanationApi } from '../../services/explanation-api';
import { ApiError } from '../../services/http-explanation-api';
import { MemoryApi } from '../../services/memory-api';
import { featuredSample } from '../../services/sample-data/sample-explanations';
import { FakeMemoryApi } from '../../services/testing/fake-memory-api';
import { ExplanationPage } from './explanation-page';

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

const explanation = (over: Partial<Explanation> = {}): Explanation => ({
  ...featuredSample('simple'),
  source: 'llm',
  model: 'llama3.1',
  ...over,
});

describe('ExplanationPage conversations (Stage 4)', () => {
  beforeEach(() => sessionStorage.clear());

  async function setup(topic = 'Photosynthesis', style = 'technical') {
    const api = new FakeApi();
    const memory = new FakeMemoryApi();
    TestBed.configureTestingModule({
      imports: [ExplanationPage],
      providers: [
        provideRouter([]),
        { provide: ExplanationApi, useValue: api },
        { provide: MemoryApi, useValue: memory },
      ],
    });
    const navigate = vi.spyOn(TestBed.inject(Router), 'navigate').mockResolvedValue(true);
    const fixture = TestBed.createComponent(ExplanationPage);
    fixture.componentRef.setInput('topic', topic);
    fixture.componentRef.setInput('style', style);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    return { fixture, api, memory, navigate, el, stable: () => fixture.whenStable() };
  }

  const chip = (el: HTMLElement, text: string) =>
    [...el.querySelectorAll<HTMLButtonElement>('button.chip')].find((b) =>
      b.textContent?.includes(text),
    )!;

  it('each explanation is a turn in this tab’s conversation', async () => {
    const { api, memory, el, stable } = await setup();
    expect(memory.started).toEqual([{ kind: 'explain', documentId: undefined }]);
    expect(api.calls).toEqual([
      { topic: 'Photosynthesis', style: 'technical', conversationId: 'conv-1' },
    ]);
    api.response.next(
      explanation({
        topic: 'Photosynthesis',
        conversation: { id: 'conv-1', turns: 1, saved: true },
      }),
    );
    await stable();
    expect(el.textContent).toContain('Follow up');
    expect(sessionStorage.getItem('explainify.conversation.explain')).toBe('conv-1');
  });

  it('a follow-up is sent as typed, then shown under its resolved topic without a second request', async () => {
    const { fixture, api, navigate, el, stable } = await setup();
    const first = explanation({ topic: 'Photosynthesis', style: 'technical' });
    api.response.next(first);
    await stable();
    expect(api.quizCalls.length).toBe(1);

    chip(el, 'Make it simpler').click();
    await stable();
    expect(api.calls[1]).toEqual({ topic: 'Make it simpler', conversationId: 'conv-1' }); // no style
    expect(el.querySelector('[aria-busy=true]')).not.toBeNull();

    const simpler = explanation({
      topic: 'Photosynthesis',
      style: 'simple',
      summary: 'Plants make food from light.',
      followUp: { original: 'Make it simpler', intent: 'simpler', basedOn: ['Photosynthesis'] },
      conversation: { id: 'conv-1', turns: 2, saved: true },
    });
    api.response.next(simpler);
    await stable();
    expect(navigate).toHaveBeenCalledWith([], {
      queryParams: { topic: 'Photosynthesis', style: 'simple' },
      queryParamsHandling: 'merge',
      replaceUrl: true,
    });
    // The router would now update the inputs:
    fixture.componentRef.setInput('style', 'simple');
    await stable();
    expect(api.calls.length).toBe(2); // served from the cache, not fetched again
    expect(el.textContent).toContain('Plants make food from light.');
    expect(el.textContent).toContain('Understood “Make it simpler”');
    expect(api.quizCalls.length).toBe(2); // one quiz per explanation, not one per render
  });

  it('a follow-up that can’t be answered keeps the explanation and says why', async () => {
    const { api, el, stable } = await setup();
    api.response.next(explanation({ summary: 'The first one.' }));
    await stable();
    api.quizResponse.next({
      topic: 'x',
      questions: [
        { question: 'Q?', options: ['a', 'b', 'c', 'd'], correctIndex: 0, rationale: 'r' },
      ],
    });
    await stable();
    chip(el, 'Can you compare the two?').click();
    await stable();
    api.response.error(new ApiError('Only one topic so far.', 422, 'nothing_to_follow_up'));
    await stable();
    expect(el.textContent).toContain('The first one.');
    expect(el.querySelector('.follow-up-error')?.textContent).toContain('Only one topic so far.');
    expect(api.quizCalls.length).toBe(1); // its finished quiz is kept, not written again
    expect(el.textContent).toContain('Q?');
  });

  it('an expired conversation is replaced and the request resent', async () => {
    const { api, memory, stable } = await setup();
    api.response.error(new ApiError('That conversation has expired.', 410, 'conversation_expired'));
    await stable();
    expect(memory.started.length).toBe(2);
    expect(api.calls[1]).toEqual({
      topic: 'Photosynthesis',
      style: 'technical',
      conversationId: 'conv-2',
    });
  });

  it('explains without a conversation when one can’t be started', async () => {
    sessionStorage.clear();
    const api = new FakeApi();
    const memory = new FakeMemoryApi();
    memory.failStart = true;
    TestBed.configureTestingModule({
      imports: [ExplanationPage],
      providers: [
        provideRouter([]),
        { provide: ExplanationApi, useValue: api },
        { provide: MemoryApi, useValue: memory },
      ],
    });
    const fixture = TestBed.createComponent(ExplanationPage);
    fixture.componentRef.setInput('topic', 'Gravity');
    await fixture.whenStable();
    expect(api.calls).toEqual([{ topic: 'Gravity', style: 'simple' }]);
    api.response.next(explanation());
    await fixture.whenStable();
    expect((fixture.nativeElement as HTMLElement).textContent).toContain(
      'Follow-ups aren’t available right now',
    );
  });

  it('new conversation forgets the old one', async () => {
    const { api, memory, el, stable } = await setup();
    api.response.next(explanation({ conversation: { id: 'conv-1', turns: 1, saved: true } }));
    await stable();
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('New conversation'))!
      .click();
    await stable();
    expect(memory.deleted).toEqual(['conv-1']);
    expect(sessionStorage.getItem('explainify.conversation.explain')).toBeNull();
  });

  it('offers to save preferences only when memory is on', async () => {
    const { api, memory, el, stable } = await setup();
    api.response.next(explanation());
    await stable();
    expect(el.textContent).toContain('Turn on memory to save preferences');

    TestBed.resetTestingModule();
    memory.state.memoryEnabled = true;
    const api2 = new FakeApi();
    TestBed.configureTestingModule({
      imports: [ExplanationPage],
      providers: [
        provideRouter([]),
        { provide: ExplanationApi, useValue: api2 },
        { provide: MemoryApi, useValue: memory },
      ],
    });
    const fixture = TestBed.createComponent(ExplanationPage);
    fixture.componentRef.setInput('topic', 'Gravity');
    await fixture.whenStable();
    api2.response.next(explanation({ topic: 'Gravity' }));
    await fixture.whenStable();
    const page = fixture.nativeElement as HTMLElement;
    [...page.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('I’m studying this'))!
      .click();
    await fixture.whenStable();
    expect(memory.added).toEqual([['studying', 'Gravity']]);
    expect(page.textContent).toContain('Saved: topic.');
  });
});
