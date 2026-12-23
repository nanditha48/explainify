import { firstValueFrom } from 'rxjs';
import { SIMULATED_ERROR_TOPIC, SampleExplanationApi } from './sample-explanation-api';
import { FEATURED_SAMPLE_TOPIC } from './sample-data/sample-explanations';

describe('SampleExplanationApi', () => {
  const api = new SampleExplanationApi(0); // no artificial latency in tests

  it('returns the full featured sample, case-insensitively, in the requested style', async () => {
    const result = await firstValueFrom(
      api.explain({ topic: FEATURED_SAMPLE_TOPIC.toUpperCase(), style: 'technical' }),
    );
    expect(result.topic).toBe(FEATURED_SAMPLE_TOPIC);
    expect(result.style).toBe('technical');
    expect(result.keyTakeaways.length).toBeGreaterThan(0);
  });

  it('labels every response as sample data', async () => {
    const featured = await firstValueFrom(
      api.explain({ topic: FEATURED_SAMPLE_TOPIC, style: 'simple' }),
    );
    const other = await firstValueFrom(api.explain({ topic: 'Black holes', style: 'simple' }));
    expect(featured.source).toBe('sample');
    expect(other.source).toBe('sample');
  });

  it('returns an honest placeholder for unknown topics', async () => {
    const result = await firstValueFrom(api.explain({ topic: '  Black holes ', style: 'gossip' }));
    expect(result.topic).toBe('Black holes');
    expect(result.summary).toContain('layout preview');
  });

  it('fails for the simulated-error topic', async () => {
    await expect(
      firstValueFrom(api.explain({ topic: SIMULATED_ERROR_TOPIC, style: 'simple' })),
    ).rejects.toThrow(/unavailable/);
  });

  it('returns the full sample quiz for the featured topic', async () => {
    const quiz = await firstValueFrom(api.quiz({ topic: FEATURED_SAMPLE_TOPIC, explanation: '…' }));
    expect(quiz.questions.length).toBeGreaterThan(1);
  });

  it('gives every quiz question a valid correct answer', async () => {
    // Guards against typos in hand-written sample data. Note the `await`: the API is async (even
    // with 0ms latency), so assertions inside a bare .subscribe() would run after the test ended.
    for (const topic of [FEATURED_SAMPLE_TOPIC, 'Black holes']) {
      const quiz = await firstValueFrom(api.quiz({ topic, explanation: '…' }));
      for (const q of quiz.questions) {
        expect(q.correctIndex).toBeGreaterThanOrEqual(0);
        expect(q.correctIndex).toBeLessThan(q.options.length);
      }
    }
  });
});
