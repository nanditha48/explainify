import { Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { Observable } from 'rxjs';
import {
  MemoryState,
  PREFERENCE_KINDS,
  Preference,
  PreferenceKind,
  preferenceLabel,
} from '../../models/memory.model';
import { MemoryApi } from '../../services/memory-api';
import { StateMessage } from '../../shared/components/state-message/state-message';

type PageState =
  | { status: 'loading' }
  | { status: 'unavailable' }
  | { status: 'error'; message: string }
  | { status: 'ready'; memory: MemoryState };

/**
 * "What Explainify remembers about me" (Phase 5, Stage 4): turn long-term memory on or off,
 * see, add, change and delete saved preferences, clear them all, or forget everything.
 */
@Component({
  selector: 'app-memory-page',
  imports: [RouterLink, StateMessage],
  templateUrl: './memory-page.html',
  styleUrl: './memory-page.scss',
})
export class MemoryPage {
  private readonly api = inject(MemoryApi, { optional: true });
  private readonly destroyRef = inject(DestroyRef);

  protected readonly state = signal<PageState>(
    this.api ? { status: 'loading' } : { status: 'unavailable' },
  );
  protected readonly busy = signal(false);
  protected readonly actionError = signal<string | null>(null);
  protected readonly notice = signal<string | null>(null);
  protected readonly kinds = PREFERENCE_KINDS;
  protected readonly label = preferenceLabel;
  protected readonly newKind = signal<PreferenceKind>('learning_preference');
  protected readonly newValue = signal('');
  protected readonly editing = signal<{ id: number; value: string } | null>(null);

  protected readonly grouped = computed(() => {
    const s = this.state();
    if (s.status !== 'ready') return [];
    return PREFERENCE_KINDS.map((k) => ({
      ...k,
      items: s.memory.preferences.filter((p) => p.kind === k.kind),
    })).filter((g) => g.items.length > 0);
  });

  constructor() {
    this.load();
  }

  protected load(): void {
    if (!this.api) return;
    this.state.set({ status: 'loading' });
    this.api
      .memory()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (memory) => this.state.set({ status: 'ready', memory }),
        error: (err: Error) => this.state.set({ status: 'error', message: err.message }),
      });
  }

  protected toggle(enabled: boolean): void {
    this.run(this.api!.setEnabled(enabled), (memory) => {
      this.state.set({ status: 'ready', memory });
      this.notice.set(
        enabled ? 'Memory is on.' : 'Memory is off. What you saved is kept but not used.',
      );
    });
  }

  protected add(event: Event): void {
    event.preventDefault();
    const value = this.newValue().trim();
    if (!value) return;
    this.run(this.api!.addPreference(this.newKind(), value), () => {
      this.newValue.set('');
      this.load();
    });
  }

  protected startEdit(p: Preference): void {
    this.editing.set({ id: p.id, value: p.value });
  }

  protected saveEdit(event: Event): void {
    event.preventDefault();
    const edit = this.editing();
    if (!edit || !edit.value.trim()) return;
    this.run(this.api!.updatePreference(edit.id, edit.value.trim()), () => {
      this.editing.set(null);
      this.load();
    });
  }

  protected remove(p: Preference): void {
    this.run(this.api!.deletePreference(p.id), () => this.load());
  }

  protected clearAll(): void {
    if (!confirm('Delete all saved preferences?')) return;
    this.run(this.api!.clearPreferences(), () => {
      this.notice.set('All preferences deleted.');
      this.load();
    });
  }

  protected forget(): void {
    if (
      !confirm(
        'Forget everything: your preferences, your conversations and this browser’s session?',
      )
    )
      return;
    this.run(this.api!.forget(), () => {
      this.state.set({ status: 'loading' });
      this.notice.set('Everything was deleted. A new, empty session has started.');
      this.load();
    });
  }

  private run<T>(call: Observable<T>, done: (value: T) => void): void {
    if (this.busy()) return;
    this.busy.set(true);
    this.actionError.set(null);
    this.notice.set(null);
    call.pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (value) => {
        this.busy.set(false);
        done(value);
      },
      error: (err: Error) => {
        this.busy.set(false);
        this.actionError.set(err.message);
      },
    });
  }
}
