import { Component, computed, inject, signal } from '@angular/core';
import { Router, RouterLink } from '@angular/router';
import { DEFAULT_STYLE } from '../../models/explanation-styles';
import { ExplanationStyle } from '../../models/explanation.model';
import { TOPIC_MAX_LENGTH, validateTopic } from '../../models/topic-validation';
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

  protected readonly topic = signal('');
  protected readonly style = signal<ExplanationStyle>(DEFAULT_STYLE);
  /** Errors are only shown after the first submit attempt, so we don't scold people mid-typing. */
  protected readonly submitted = signal(false);

  protected readonly topicError = computed(() => validateTopic(this.topic()));
  protected readonly showError = computed(() => this.submitted() && this.topicError() !== null);

  protected readonly suggestions = SUGGESTED_TOPICS;
  protected readonly maxLength = TOPIC_MAX_LENGTH;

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
