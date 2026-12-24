import { Observable, Subject, of, throwError } from 'rxjs';
import { Conversation, MemoryState, Preference, PreferenceKind } from '../../models/memory.model';
import { ApiError } from '../http-explanation-api';
import { MemoryApi } from '../memory-api';

/** For specs: an in-memory MemoryApi that records calls; failures can be scripted. */
export class FakeMemoryApi extends MemoryApi {
  session = true;
  state: MemoryState = {
    memoryEnabled: false,
    createdAt: '2026-12-24T10:00:00Z',
    preferences: [],
    retention: { conversationHours: 24, sessionDays: 90 },
  };
  started: { kind: string; documentId?: number }[] = [];
  deleted: string[] = [];
  added: [PreferenceKind, string][] = [];
  failStart = false;
  failMemory: Error | null = null;
  conversations = new Map<string, Conversation>();
  private nextId = 1;
  private nextPreference = 1;
  /** Set to control when memory() answers. */
  memoryResult: Subject<MemoryState> | null = null;

  hasSession(): boolean {
    return this.session;
  }

  memory(): Observable<MemoryState> {
    if (this.failMemory) return throwError(() => this.failMemory);
    if (this.memoryResult) return this.memoryResult.asObservable();
    return of(structuredClone(this.state));
  }

  setEnabled(enabled: boolean): Observable<MemoryState> {
    this.state = { ...this.state, memoryEnabled: enabled };
    return of(structuredClone(this.state));
  }

  addPreference(kind: PreferenceKind, value: string): Observable<Preference> {
    this.added.push([kind, value]);
    if (!this.state.memoryEnabled) {
      return throwError(
        () => new ApiError('Turn on memory to save preferences.', 409, 'memory_off'),
      );
    }
    const p: Preference = { id: this.nextPreference++, kind, value, createdAt: '', updatedAt: '' };
    this.state.preferences = [...this.state.preferences, p];
    return of(p);
  }

  updatePreference(id: number, value: string): Observable<Preference> {
    this.state.preferences = this.state.preferences.map((p) => (p.id === id ? { ...p, value } : p));
    return of(this.state.preferences.find((p) => p.id === id)!);
  }

  deletePreference(id: number): Observable<void> {
    this.state.preferences = this.state.preferences.filter((p) => p.id !== id);
    return of(undefined);
  }

  clearPreferences(): Observable<void> {
    this.state.preferences = [];
    return of(undefined);
  }

  forget(): Observable<void> {
    this.state = { ...this.state, memoryEnabled: false, preferences: [] };
    return of(undefined);
  }

  startConversation(kind: 'explain' | 'document', documentId?: number): Observable<Conversation> {
    this.started.push({ kind, documentId });
    if (this.failStart)
      return throwError(() => new ApiError('Database down', 503, 'database_unavailable'));
    const c: Conversation = {
      id: `conv-${this.nextId++}`,
      kind,
      documentId: documentId ?? null,
      createdAt: '',
      lastActiveAt: '',
      expiresAt: '',
      turns: [],
    };
    this.conversations.set(c.id, c);
    return of(c);
  }

  conversation(id: string): Observable<Conversation> {
    const c = this.conversations.get(id);
    return c ? of(c) : throwError(() => new ApiError('Gone', 404, 'conversation_not_found'));
  }

  deleteConversation(id: string): Observable<void> {
    this.deleted.push(id);
    this.conversations.delete(id);
    return of(undefined);
  }
}
