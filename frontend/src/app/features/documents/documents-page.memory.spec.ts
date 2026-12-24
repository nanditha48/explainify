import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Subject, of } from 'rxjs';
import { AskResponse, DocumentInfo } from '../../models/document.model';
import { AskOptions, DocumentsApi } from '../../services/documents-api';
import { ApiError } from '../../services/http-explanation-api';
import { MemoryApi } from '../../services/memory-api';
import { FakeMemoryApi } from '../../services/testing/fake-memory-api';
import { DocumentsPage } from './documents-page';

const DOC: DocumentInfo = {
  id: 1,
  filename: 'guide.pdf',
  status: 'ready',
  error: null,
  title: 'Science Guide',
  sizeBytes: 12_000,
  pageCount: 12,
  pagesWithText: 12,
  chunkCount: 12,
  embeddingModel: 'm',
  uploadedAt: '2026-12-23T10:00:00Z',
  processedAt: null,
};

const ANSWER = {
  question: 'Why do germs survive?',
  answer: 'Resistant survivors multiply [1].',
  supported: true,
  generalKnowledge: null,
  documentId: 1,
  documentName: 'guide.pdf',
  pages: [9],
  sources: [],
  model: 'llama3.1',
  retrieval: null,
} as unknown as AskResponse;

class FakeDocumentsApi {
  listResult = new Subject<DocumentInfo[]>();
  askResult = new Subject<AskResponse>();
  askedOptions: AskOptions[] = [];
  list = () => (this.listResult = new Subject<DocumentInfo[]>());
  ask = (_id: number, _q: string, options: AskOptions = {}) => (
    this.askedOptions.push(options),
    (this.askResult = new Subject<AskResponse>())
  );
  search = () => new Subject();
  delete = () => of(undefined);
}

describe('DocumentsPage conversations (Stage 4)', () => {
  beforeEach(() => sessionStorage.clear());

  async function setup(memory = new FakeMemoryApi()) {
    const api = new FakeDocumentsApi();
    TestBed.configureTestingModule({
      imports: [DocumentsPage],
      providers: [
        provideRouter([]),
        { provide: DocumentsApi, useValue: api },
        { provide: MemoryApi, useValue: memory },
      ],
    });
    const fixture = TestBed.createComponent(DocumentsPage);
    fixture.componentRef.setInput('doc', '1');
    await fixture.whenStable();
    api.listResult.next([DOC]);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    const stable = () => fixture.whenStable();
    const ask = async (question: string) => {
      const box = el.querySelector('textarea')!;
      box.value = question;
      box.dispatchEvent(new Event('input'));
      el.querySelector('form.ask')!.dispatchEvent(new Event('submit'));
      await stable();
    };
    return { api, memory, el, stable, ask };
  }

  it('asks within a server conversation instead of sending history', async () => {
    const env = await setup();
    await env.ask('Why do germs survive?');
    expect(env.memory.started).toEqual([{ kind: 'document', documentId: 1 }]);
    expect(env.api.askedOptions[0].conversationId).toBe('conv-1');
    env.api.askResult.next(ANSWER);
    await env.stable();
    await env.ask('How fast does that happen?');
    expect(env.memory.started.length).toBe(1); // the same conversation
    expect(env.api.askedOptions[1].conversationId).toBe('conv-1');
    expect(sessionStorage.getItem('explainify.conversation.doc.1')).toBe('conv-1');
  });

  it('falls back to this page’s history if a conversation can’t be started', async () => {
    const memory = new FakeMemoryApi();
    memory.failStart = true;
    const env = await setup(memory);
    await env.ask('Why do germs survive?');
    env.api.askResult.next(ANSWER);
    await env.stable();
    await env.ask('How fast does that happen?');
    expect(env.api.askedOptions[1].conversationId).toBeUndefined();
    expect(env.api.askedOptions[1].history).toEqual([
      { question: 'Why do germs survive?', answer: 'Resistant survivors multiply [1].' },
    ]);
  });

  it('starts a new conversation when the old one expired, and says so', async () => {
    const env = await setup();
    await env.ask('Why do germs survive?');
    env.api.askResult.error(
      new ApiError('That conversation has expired.', 410, 'conversation_expired'),
    );
    await env.stable();
    expect(env.api.askedOptions[1].conversationId).toBe('conv-2');
    expect(env.el.textContent).toContain('a new one was started');
  });

  it('restores an earlier conversation after a reload, and can start over', async () => {
    const memory = new FakeMemoryApi();
    memory.conversations.set('conv-9', {
      id: 'conv-9',
      kind: 'document',
      documentId: 1,
      createdAt: '',
      lastActiveAt: '',
      expiresAt: '',
      turns: [
        {
          question: 'What is it about?',
          resolved: null,
          style: null,
          answer: 'Science.',
          createdAt: '',
        },
      ],
    });
    sessionStorage.setItem('explainify.conversation.doc.1', 'conv-9');
    const env = await setup(memory);
    expect(env.el.textContent).toContain('Earlier in this conversation (1)');
    expect(env.el.textContent).toContain('What is it about?');
    [...env.el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('New conversation'))!
      .click();
    await env.stable();
    expect(memory.deleted).toEqual(['conv-9']);
    expect(env.el.textContent).not.toContain('Earlier in this conversation');
  });
});
