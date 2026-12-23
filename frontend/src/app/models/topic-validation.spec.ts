import { TOPIC_MAX_LENGTH, validateTopic } from './topic-validation';

describe('validateTopic', () => {
  it('rejects empty and whitespace-only topics', () => {
    expect(validateTopic('')).not.toBeNull();
    expect(validateTopic('   ')).not.toBeNull();
  });

  it('rejects topics that are too short or too long', () => {
    expect(validateTopic('a')).toContain('at least');
    expect(validateTopic('x'.repeat(TOPIC_MAX_LENGTH + 1))).toContain('under');
  });

  it('accepts a normal topic, ignoring surrounding whitespace', () => {
    expect(validateTopic('  Black holes  ')).toBeNull();
  });
});
