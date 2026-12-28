import { Component, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { catchError, map, of } from 'rxjs';
import { WorkflowGraph } from '../../../../models/trace.model';
import { TracesApi } from '../../../../services/traces-api';
import { Provenance } from '../../../../shared/components/provenance/provenance';

type State = { status: 'loading' } | { status: 'error' } | { status: 'ready'; graph: WorkflowGraph };

/** The real answer workflow, as LangGraph compiled it (GET /api/workflows/answer-graph). */
@Component({
  selector: 'app-graph-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>The workflow, as a flowchart</p><app-provenance kind="code" detail="the compiled workflow" /></div>
      @switch (state().status) {
        @case ('loading') { <p class="note" role="status">Loading the workflow…</p> }
        @case ('error') { <p class="note" role="alert">The workflow couldn’t be loaded from the server.</p> }
        @case ('ready') {
          <ol class="rows">
            @for (n of steps(); track n.node) {
              <li class="row">
                <span class="rank">{{ $index + 1 }}</span>
                <code>{{ n.node }}</code>
                <span class="score">
                  @if (n.next.length > 1) { decides: } @else if (n.next.length) { then }
                  @for (x of n.next; track x.to; let last = $last) {<code>{{ x.to }}</code>{{ last ? '' : ' or ' }}}
                </span>
              </li>
            }
          </ol>
        }
      }
      <p class="note">
        These are the real steps and branches of Explainify's document-answer workflow, read from the running
        server. Where a step “decides”, a small routing function looks at what happened (was anything relevant
        found? did the check pass?) and picks the next step. A recorded request shows which path it took.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class GraphDemo {
  protected readonly state = toSignal(
    inject(TracesApi).answerGraph().pipe(
      map((graph): State => ({ status: 'ready', graph })),
      catchError(() => of<State>({ status: 'error' })),
    ),
    { initialValue: { status: 'loading' } as State },
  );
  protected readonly steps = computed(() => {
    const s = this.state();
    if (s.status !== 'ready') return [];
    return s.graph.nodes
      .filter((n) => !n.startsWith('__'))
      .map((node) => ({ node, next: s.graph.edges.filter((e) => e.source === node).map((e) => ({ to: e.target.replace(/^__end__$/, 'end') })) }));
  });
}
