import { TestBed } from '@angular/core/testing';
import { LearningProgress, PROGRESS_KEY, readProgress } from './progress';

function memoryStorage() {
  const store = new Map<string, string>();
  const storage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, String(v)),
    removeItem: (k: string) => void store.delete(k),
    clear: () => store.clear(),
  };
  vi.stubGlobal('localStorage', storage);
  return store;
}

describe('readProgress', () => {
  it('starts empty for nothing stored, broken JSON or another version', () => {
    for (const raw of [null, '', '{not json', 'null', '[]', '{"v":2,"explored":["rag"]}']) {
      const p = readProgress(raw);
      expect(p.explored.size, String(raw)).toBe(0);
      expect(p.understood.size, String(raw)).toBe(0);
    }
  });

  it('keeps only concept-shaped ids, and counts every understood concept as explored', () => {
    const p = readProgress(
      JSON.stringify({ v: 1, explored: ['tokens', 'Bad Id', 7, '<script>'], understood: ['rag'] }),
    );
    expect([...p.explored].sort()).toEqual(['rag', 'tokens']);
    expect([...p.understood]).toEqual(['rag']);
  });
});

describe('LearningProgress', () => {
  afterEach(() => vi.unstubAllGlobals());

  const fresh = () => {
    TestBed.resetTestingModule();
    return TestBed.inject(LearningProgress);
  };

  it('keeps explored and understood apart, in this browser only', () => {
    const store = memoryStorage();
    const p = fresh();
    expect(p.stateOf('rag')).toBe('new');
    p.markExplored('rag');
    expect(p.stateOf('rag')).toBe('explored');
    expect(p.understood().has('rag')).toBe(false);
    p.setUnderstood('tokens', true);
    expect(p.stateOf('tokens')).toBe('understood');
    expect(p.explored().has('tokens')).toBe(true);
    expect(JSON.parse(store.get(PROGRESS_KEY)!)).toEqual({
      v: 1,
      explored: ['rag', 'tokens'],
      understood: ['tokens'],
    });
    // A new page load reads the same progress back.
    expect(fresh().stateOf('tokens')).toBe('understood');
  });

  it('unmarking understood leaves the concept explored', () => {
    memoryStorage();
    const p = fresh();
    p.setUnderstood('mcp', true);
    p.setUnderstood('mcp', false);
    expect(p.stateOf('mcp')).toBe('explored');
  });

  it('clears everything it stored', () => {
    const store = memoryStorage();
    const p = fresh();
    p.setUnderstood('memory', true);
    p.clear();
    expect(p.stateOf('memory')).toBe('new');
    expect(store.has(PROGRESS_KEY)).toBe(false);
  });

  it('still works, for this tab, when storage refuses to be used', () => {
    const refuse = () => {
      throw new Error('blocked');
    };
    vi.stubGlobal('localStorage', {
      getItem: refuse,
      setItem: refuse,
      removeItem: refuse,
      clear: refuse,
    });
    const p = fresh();
    p.setUnderstood('embeddings', true);
    expect(p.stateOf('embeddings')).toBe('understood');
    expect(() => p.clear()).not.toThrow();
    expect(p.stateOf('embeddings')).toBe('new');
  });

  it('follows changes made in another tab', () => {
    const store = memoryStorage();
    const p = fresh();
    store.set(PROGRESS_KEY, JSON.stringify({ v: 1, explored: [], understood: ['rag'] }));
    window.dispatchEvent(new StorageEvent('storage', { key: PROGRESS_KEY }));
    expect(p.stateOf('rag')).toBe('understood');
  });

  it('ignores ids that are not concept ids', () => {
    const store = memoryStorage();
    const p = fresh();
    p.markExplored('../etc');
    p.setUnderstood('A B', true);
    expect(store.has(PROGRESS_KEY)).toBe(false);
  });
});
