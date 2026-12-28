import { Component, DestroyRef, ElementRef, computed, inject, input, linkedSignal, output, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { RecentTrace } from '../../../services/trace-registry';
import { OPERATION_LABELS } from '../../under-the-hood/stage-catalogue';

/** How long the server keeps a trace (see trace_ttl_minutes; the app says "30 minutes" everywhere). */
export const SERVER_TRACE_MINUTES = 30;

export type Availability = 'available' | 'saved' | 'expired';

export interface RecordingOption {
  id: string;
  label: string;
  time: string;
  ago: string;
  ok: boolean;
  availability: Availability;
}

/**
 * What the map shows: the architecture (everything that exists), or one of this tab's recorded
 * requests laid over it. A recording the server has forgotten, and this tab kept no copy of, is
 * listed but can't be chosen, with the reason, rather than offered and then failing.
 *
 * Only this tab's own recordings are listed (the trace registry); choosing one fetches it the usual
 * way (session-bound, 30-minute server copy, this tab's saved copy as a fallback).
 */
@Component({
  selector: 'app-view-picker',
  imports: [RouterLink],
  host: { '(document:click)': 'onOutside($event)' },
  template: `
    <div class="picker">
      <span class="lbl" id="vp-label">Show</span>
      <div class="seg" role="radiogroup" aria-labelledby="vp-label" (keydown)="onSegKey($event)">
        <button type="button" role="radio" [attr.aria-checked]="view() === 'architecture'" [attr.tabindex]="view() === 'architecture' ? 0 : -1"
                [class.on]="view() === 'architecture'" (click)="showArchitecture()">
          <span aria-hidden="true">🗺️</span> Architecture
        </button>
        <button type="button" role="radio" [attr.aria-checked]="view() === 'recorded'" [attr.tabindex]="view() === 'recorded' ? 0 : -1"
                [class.on]="view() === 'recorded'" (click)="showRecorded()">
          <span aria-hidden="true">⏺</span> Recorded request
        </button>
      </div>

      @if (view() === 'architecture') {
        <p class="hint">Every part that exists, and how they connect.</p>
      } @else if (!options().length) {
        <p class="hint">
          @if (!recordingOn()) {
            Recording is off (it’s off by default). Turn it on in <a routerLink="/under-the-hood/journey">Request journeys</a>, then ask something.
          } @else {
            Nothing recorded in this tab yet. Ask a question, then come back.
          }
        </p>
      } @else {
        <div class="dropdown">
          <button #trigger type="button" class="trigger" aria-haspopup="listbox" [attr.aria-expanded]="open()"
                  aria-controls="vp-list" (click)="toggle($event)" (keydown)="onTriggerKey($event)">
            @if (chosen(); as c) {
              <span class="dot" [class]="'dot ' + c.availability" aria-hidden="true"></span>
              <span class="what">{{ c.label }}</span><span class="when">{{ c.time }}</span>
            } @else {
              <span class="what">Choose a recording</span>
            }
            <span class="caret" aria-hidden="true">▾</span>
          </button>
          @if (open()) {
            <ul id="vp-list" class="list" role="listbox" aria-label="This tab’s recorded requests" (keydown)="onListKey($event)">
              @for (o of options(); track o.id) {
                <li role="option" [attr.id]="'vp-' + o.id" [attr.aria-selected]="o.id === selected()" [attr.aria-disabled]="o.availability === 'expired'"
                    tabindex="-1" [class.sel]="o.id === selected()" [class.off]="o.availability === 'expired'" (click)="pick(o)">
                  <span class="row1">
                    <span class="dot" [class]="'dot ' + o.availability" aria-hidden="true"></span>
                    <span class="what">{{ o.label }}</span>
                    @if (!o.ok) { <span class="tag fail">failed</span> }
                    <span class="when">{{ o.time }} · {{ o.ago }}</span>
                  </span>
                  <span class="row2">{{ availabilityText[o.availability] }}</span>
                </li>
              }
            </ul>
          }
        </div>
      }
    </div>
  `,
  styleUrl: './view-picker.scss',
})
export class ViewPicker {
  private readonly host = inject(ElementRef<HTMLElement>);

  /** This tab's recorded requests, newest first. */
  readonly recent = input<RecentTrace[]>([]);
  /** The recording laid over the map, or null for the architecture. */
  readonly selected = input<string | null>(null);
  readonly recordingOn = input(false);
  /** Whether this tab kept a copy of a trace (TracesApi.hasSavedCopy). */
  readonly hasSavedCopy = input<(id: string) => boolean>(() => false);

  readonly choose = output<string | null>();

  protected readonly availabilityText: Record<Availability, string> = {
    available: 'Ready to show.',
    saved: 'The server’s copy has expired; this tab kept its own copy.',
    expired: `Expired: the server keeps recordings for ${SERVER_TRACE_MINUTES} minutes, and this tab kept no copy.`,
  };

  protected readonly view = linkedSignal<string | null, 'architecture' | 'recorded'>({
    source: () => this.selected(),
    computation: (sel) => (sel ? 'recorded' : 'architecture'),
  });
  protected readonly open = signal(false);
  /** Re-evaluated every 30 s, so a recording turns "expired" while the page is open. */
  private readonly now = signal(Date.now());

  protected readonly options = computed<RecordingOption[]>(() => {
    const now = this.now();
    const saved = this.hasSavedCopy();
    return this.recent().map((r) => {
      const fresh = now - r.at < SERVER_TRACE_MINUTES * 60_000;
      return {
        id: r.id,
        label: OPERATION_LABELS[r.operation] ?? r.operation,
        time: new Date(r.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        ago: ago(now - r.at),
        ok: r.ok,
        availability: fresh ? 'available' : saved(r.id) ? 'saved' : 'expired',
      };
    });
  });
  protected readonly chosen = computed(() => this.options().find((o) => o.id === this.selected()) ?? null);

  constructor() {
    const timer = setInterval(() => this.now.set(Date.now()), 30_000);
    inject(DestroyRef).onDestroy(() => clearInterval(timer));
  }

  protected showArchitecture(): void {
    this.view.set('architecture');
    this.open.set(false);
    if (this.selected()) this.choose.emit(null);
  }

  protected showRecorded(): void {
    this.view.set('recorded');
    if (!this.selected() && this.options().some((o) => o.availability !== 'expired')) {
      this.open.set(true);
      this.focusOption(0);
    }
  }

  protected toggle(e: Event): void {
    e.stopPropagation();
    this.open.set(!this.open());
    if (this.open()) this.focusOption(Math.max(0, this.options().findIndex((o) => o.id === this.selected())));
  }

  protected pick(o: RecordingOption): void {
    if (o.availability === 'expired') return;
    this.open.set(false);
    this.choose.emit(o.id);
    this.focusTrigger();
  }

  protected onSegKey(e: KeyboardEvent): void {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      if (this.view() === 'architecture') this.showRecorded();
      else this.showArchitecture();
      setTimeout(() => (this.host.nativeElement as HTMLElement).querySelector<HTMLElement>('[role="radio"][aria-checked="true"]')?.focus());
    }
  }

  protected onTriggerKey(e: KeyboardEvent): void {
    if (e.key === 'ArrowDown' && !this.open()) {
      e.preventDefault();
      this.open.set(true);
      this.focusOption(0);
    }
  }

  protected onListKey(e: KeyboardEvent): void {
    const items = this.items();
    const i = items.indexOf(document.activeElement as HTMLElement);
    const enabled = (j: number) => items[j]?.getAttribute('aria-disabled') !== 'true';
    const move = (dir: number) => {
      for (let j = i + dir; j >= 0 && j < items.length; j += dir) if (enabled(j)) return items[j].focus();
    };
    if (e.key === 'ArrowDown') move(1);
    else if (e.key === 'ArrowUp') move(-1);
    else if (e.key === 'Home') items.find((_, j) => enabled(j))?.focus();
    else if (e.key === 'End') [...items].reverse().find((el) => el.getAttribute('aria-disabled') !== 'true')?.focus();
    else if (e.key === 'Enter' || e.key === ' ') {
      const o = this.options()[i];
      if (o) this.pick(o);
    } else if (e.key === 'Escape') {
      this.open.set(false);
      this.focusTrigger();
    } else return;
    e.preventDefault();
  }

  protected onOutside(e: Event): void {
    if (this.open() && !(this.host.nativeElement as HTMLElement).contains(e.target as Node)) this.open.set(false);
  }

  private items(): HTMLElement[] {
    return [...(this.host.nativeElement as HTMLElement).querySelectorAll<HTMLElement>('[role="option"]')];
  }

  private focusOption(index: number): void {
    setTimeout(() => {
      const items = this.items();
      const first = items.slice(index).find((el) => el.getAttribute('aria-disabled') !== 'true');
      first?.focus();
    });
  }

  private focusTrigger(): void {
    setTimeout(() => (this.host.nativeElement as HTMLElement).querySelector<HTMLElement>('.trigger')?.focus());
  }
}

function ago(ms: number): string {
  const m = Math.floor(ms / 60_000);
  if (m < 1) return 'just now';
  if (m < 60) return `${m} min ago`;
  const h = Math.floor(m / 60);
  return `${h} h ago`;
}
