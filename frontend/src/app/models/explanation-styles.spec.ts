import { deeperStyle, isExplanationStyle, simplerStyle, styleLabel } from './explanation-styles';

describe('explanation styles', () => {
  it('recognises valid styles and rejects anything else', () => {
    expect(isExplanationStyle('eli5')).toBe(true);
    expect(isExplanationStyle('pirate')).toBe(false);
    expect(isExplanationStyle(undefined)).toBe(false);
  });

  it('walks the simplicity scale', () => {
    expect(simplerStyle('technical')).toBe('simple');
    expect(simplerStyle('simple')).toBe('eli5');
    expect(simplerStyle('bollywood')).toBe('simple');
    expect(simplerStyle('eli5')).toBeNull();
  });

  it('walks the depth scale', () => {
    expect(deeperStyle('eli5')).toBe('simple');
    expect(deeperStyle('gossip')).toBe('technical');
    expect(deeperStyle('technical')).toBeNull();
  });

  it('has human-readable labels', () => {
    expect(styleLabel('eli5')).toBe("Like I'm Five");
  });
});
