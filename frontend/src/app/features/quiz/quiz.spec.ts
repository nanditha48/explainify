import { ComponentFixture, TestBed } from '@angular/core/testing';
import { QuizQuestion } from '../../models/explanation.model';
import { Quiz } from './quiz';

const QUESTIONS: QuizQuestion[] = [
  { question: 'Q1?', options: ['a', 'b'], correctIndex: 0, rationale: 'Because a.' },
  { question: 'Q2?', options: ['c', 'd'], correctIndex: 1, rationale: 'Because d.' },
];

describe('Quiz', () => {
  let fixture: ComponentFixture<Quiz>;
  let el: HTMLElement;

  const optionButtons = (questionIndex: number) =>
    el.querySelectorAll<HTMLButtonElement>('.question')[questionIndex].querySelectorAll('button');

  beforeEach(async () => {
    TestBed.configureTestingModule({ imports: [Quiz] });
    fixture = TestBed.createComponent(Quiz);
    fixture.componentRef.setInput('questions', QUESTIONS);
    el = fixture.nativeElement;
    await fixture.whenStable();
  });

  it('shows feedback and locks the question once answered', async () => {
    optionButtons(0)[1].click(); // wrong answer
    await fixture.whenStable();

    expect(el.querySelector('.feedback')?.textContent).toContain('Not quite');
    expect(el.querySelector('.feedback')?.textContent).toContain('Because a.');
    expect(optionButtons(0)[0].disabled).toBe(true);
    expect(optionButtons(0)[0].classList).toContain('correct');
    expect(optionButtons(0)[1].classList).toContain('wrong');
  });

  it('shows the final score when every question is answered', async () => {
    optionButtons(0)[0].click(); // correct
    optionButtons(1)[0].click(); // wrong
    await fixture.whenStable();
    expect(el.querySelector('.result')?.textContent).toContain('1 / 2');
  });

  it('resets answers when new questions arrive', async () => {
    optionButtons(0)[0].click();
    await fixture.whenStable();
    fixture.componentRef.setInput('questions', [...QUESTIONS]);
    await fixture.whenStable();
    expect(el.querySelector('.feedback')).toBeNull();
    expect(el.textContent).toContain('0 of 2 answered');
  });
});
