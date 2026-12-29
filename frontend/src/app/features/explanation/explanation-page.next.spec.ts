import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Subject } from 'rxjs';
import { Explanation, ExplanationRequest, Quiz, QuizRequest } from '../../models/explanation.model';
import { ExplanationApi } from '../../services/explanation-api';
import { featuredSample } from '../../services/sample-data/sample-explanations';
import { Catalogue } from '../learn/catalogue';
import { ExplanationPage } from './explanation-page';

class FakeApi extends ExplanationApi {
  response = new Subject<Explanation>();
  explain(_: ExplanationRequest) {
    this.response = new Subject<Explanation>();
    return this.response.asObservable();
  }
  quiz(_: QuizRequest) {
    return new Subject<Quiz>().asObservable();
  }
}

/** The result page's "What next?" strip and its bridge to How AI works. */
describe('ExplanationPage: what next', () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
  });

  async function shown(result: Explanation) {
    const api = new FakeApi();
    TestBed.configureTestingModule({
      imports: [ExplanationPage],
      providers: [provideRouter([]), { provide: ExplanationApi, useValue: api }],
    });
    const fixture = TestBed.createComponent(ExplanationPage);
    fixture.componentRef.setInput('topic', result.topic);
    fixture.componentRef.setInput('style', 'simple');
    await fixture.whenStable();
    api.response.next(result);
    await TestBed.inject(Catalogue).loadMap();
    await fixture.whenStable();
    fixture.detectChanges();
    return { fixture, el: fixture.nativeElement as HTMLElement };
  }

  const steps = (el: HTMLElement) => [
    ...el.querySelectorAll<HTMLButtonElement>('app-next-steps button'),
  ];

  it('sits right after the summary and points only at sections that are on the page', async () => {
    const { el } = await shown(featuredSample('simple'));
    const strip = el.querySelector('app-next-steps')!;
    expect(strip.previousElementSibling?.classList).toContain('result-header');
    const labels = steps(el).map((b) => b.textContent?.trim());
    expect(labels).toEqual(
      expect.arrayContaining(['🧠 Take the quiz', '🎚️ Change style', '🔭 Related topics']),
    );
    for (const target of ['h-quiz', 'style-switch', 'h-follow']) {
      expect(el.querySelector(`#${target}`), target).not.toBeNull();
    }
    expect(labels.some((l) => l?.includes('Ask a follow-up'))).toBe(
      !!el.querySelector('#h-conversation'),
    );
    expect(strip.querySelector('nav')?.getAttribute('aria-label')).toBe('What next');
  });

  it('jumps to the quiz and moves focus there', async () => {
    const { el } = await shown(featuredSample('simple'));
    steps(el)
      .find((b) => b.textContent?.includes('Take the quiz'))!
      .click();
    const quiz = el.querySelector('#h-quiz') as HTMLElement;
    expect(document.activeElement).toBe(quiz);
    expect(quiz.getAttribute('tabindex')).toBe('-1');
    expect(Element.prototype.scrollIntoView).toHaveBeenCalled();
  });

  it('jumps to the style switch and focuses the selected style', async () => {
    const { el } = await shown(featuredSample('simple'));
    steps(el)
      .find((b) => b.textContent?.includes('Change style'))!
      .click();
    const focused = document.activeElement as HTMLInputElement;
    expect(el.querySelector('#style-switch')!.contains(focused)).toBe(true);
    expect(focused.checked).toBe(true);
  });

  it('jumps without smooth scrolling when reduced motion is preferred', async () => {
    const original = window.matchMedia;
    window.matchMedia = ((q: string) =>
      ({ matches: q.includes('reduce') }) as MediaQueryList) as typeof window.matchMedia;
    try {
      const { el } = await shown(featuredSample('simple'));
      steps(el)
        .find((b) => b.textContent?.includes('Related topics'))!
        .click();
      expect(Element.prototype.scrollIntoView).toHaveBeenCalledWith({
        behavior: 'auto',
        block: 'start',
      });
    } finally {
      window.matchMedia = original;
    }
  });

  it('offers the concept that teaches an AI topic, in the strip and after the related topics', async () => {
    const { el } = await shown({
      ...featuredSample('simple'),
      topic: 'How does ChatGPT work?',
      source: 'llm',
    });
    const bridge = el.querySelector<HTMLAnchorElement>('app-next-steps a.bridge')!;
    expect(bridge.getAttribute('href')).toBe('/under-the-hood/concepts/llm-fundamentals');
    expect(bridge.textContent).toContain('See how it works');
    const card = el.querySelector<HTMLAnchorElement>('a.bridge-card')!;
    expect(card.getAttribute('href')).toBe('/under-the-hood/concepts/llm-fundamentals');
    expect(card.textContent).toContain('LLM');
  });

  it('offers no bridge for a topic that is not about AI, but always a new topic', async () => {
    const { el } = await shown({
      ...featuredSample('simple'),
      topic: 'Black holes',
      title: 'Black holes',
    });
    expect(el.querySelector('a.bridge')).toBeNull();
    expect(el.querySelector('a.bridge-card')).toBeNull();
    expect(el.querySelector('.new-topic a')?.getAttribute('href')).toBe('/');
  });
});
