import { Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Router, RouterLink } from '@angular/router';
import { DEFAULT_STYLE, isExplanationStyle } from '../../models/explanation-styles';
import { ExplanationStyle } from '../../models/explanation.model';
import { TOPIC_MAX_LENGTH, validateTopic } from '../../models/topic-validation';
import { MemoryApi } from '../../services/memory-api';
import { StylePicker } from '../../shared/components/style-picker/style-picker';
import { SUGGESTED_TOPICS } from './suggested-topics';

@Component({
  selector: 'app-home-page',
  imports: [StylePicker, RouterLink],
  templateUrl: './home-page.html',
  styleUrl: './home-page.scss',
})
export class HomePage {
  private readonly router = inject(Router);
  private readonly memory = inject(MemoryApi, { optional: true });

  protected readonly topic = signal('');
  protected readonly style = signal<ExplanationStyle>(DEFAULT_STYLE);
  /** True once the learner picks a style here: a saved one must not override that choice. */
  private styleTouched = false;
  /** Errors are only shown after the first submit attempt, so we don't scold people mid-typing. */
  protected readonly submitted = signal(false);

  protected readonly topicError = computed(() => validateTopic(this.topic()));
  protected readonly showError = computed(() => this.submitted() && this.topicError() !== null);

  protected readonly suggestions = SUGGESTED_TOPICS;
  protected readonly maxLength = TOPIC_MAX_LENGTH;

  constructor() {
    // Stage 4: start from the saved style, if this browser has a session with memory on.
    // No session: no request (visiting the home page never creates one).
    if (this.memory?.hasSession()) {
      this.memory
        .memory()
        .pipe(takeUntilDestroyed(inject(DestroyRef)))
        .subscribe({
          next: (m) => {
            const saved = m.memoryEnabled
              ? m.preferences.find((p) => p.kind === 'style')?.value
              : undefined;
            if (!this.styleTouched && isExplanationStyle(saved)) this.style.set(saved);
          },
          error: () => {}, // memory is optional: the default style stays
        });
    }
  }

  protected pickStyle(style: ExplanationStyle): void {
    this.styleTouched = true;
    this.style.set(style);
  }

  protected onSubmit(event: Event): void {
    event.preventDefault();
    this.submitted.set(true);
    if (this.topicError()) return;
    this.go(this.topic());
  }

  protected pickSuggestion(topic: string): void {
    this.topic.set(topic);
    this.go(topic);
  }

  private go(topic: string): void {
    this.router.navigate(['/explain'], {
      queryParams: { topic: topic.trim(), style: this.style() },
    });
  }
}
