import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { HomePage } from './home-page';

describe('HomePage', () => {
  async function setup() {
    TestBed.configureTestingModule({ imports: [HomePage], providers: [provideRouter([])] });
    const router = TestBed.inject(Router);
    const navigate = vi.spyOn(router, 'navigate').mockResolvedValue(true);
    const fixture = TestBed.createComponent(HomePage);
    await fixture.whenStable();
    return { fixture, el: fixture.nativeElement as HTMLElement, navigate };
  }

  it('shows a validation error and does not navigate when the topic is empty', async () => {
    const { fixture, el, navigate } = await setup();
    el.querySelector<HTMLButtonElement>('button[type=submit]')!.click();
    await fixture.whenStable();
    expect(el.querySelector('#topic-error')?.textContent).toContain('Enter a topic');
    expect(navigate).not.toHaveBeenCalled();
  });

  it('navigates with the trimmed topic and chosen style', async () => {
    const { fixture, el, navigate } = await setup();
    const input = el.querySelector<HTMLInputElement>('#topic')!;
    input.value = '  Black holes ';
    input.dispatchEvent(new Event('input'));
    el.querySelector<HTMLInputElement>('input[value=eli5]')!.click();
    el.querySelector<HTMLButtonElement>('button[type=submit]')!.click();
    await fixture.whenStable();
    expect(navigate).toHaveBeenCalledWith(['/explain'], {
      queryParams: { topic: 'Black holes', style: 'eli5' },
    });
  });
});
