import { Component, signal } from '@angular/core';
import { Provenance } from '../../../../shared/components/provenance/provenance';

/** The three tools Explainify's MCP server registers (backend/app/mcp_server/server.py). */
const TOOLS = [
  { name: 'explain_topic', does: 'Writes an explanation, like the Learn page', via: 'The Explainer' },
  { name: 'generate_quiz', does: 'Writes a quiz', via: 'The Explainer' },
  { name: 'ask_document', does: 'Answers from an uploaded PDF', via: 'The Document Answerer' },
];

@Component({
  selector: 'app-mcp-demo',
  imports: [Provenance],
  template: `
    <div class="demo">
      <div class="head"><p>Connecting AI to tools</p><app-provenance kind="illustration" detail="real tool names" /></div>
      <div class="flowline">
        <span class="box">🤖 Another AI app</span><span class="arrow">→</span>
        <span class="box">🔌 MCP</span><span class="arrow">→</span>
        <span class="box">{{ chosen().via }}</span>
      </div>
      <ul class="chips">
        @for (t of tools; track t.name) {
          <li><button type="button" class="chip pick" [class.on]="chosen() === t" (click)="chosen.set(t)"><code>{{ t.name }}</code></button></li>
        }
      </ul>
      <p class="note"><code>{{ chosen().name }}</code>: {{ chosen().does }}.</p>
      <p class="note">
        MCP (Model Context Protocol) is a standard plug between AI apps and tools. Explainify offers three tools
        through it, and each runs the same code as the web page, with the same checks and its own time limit.
      </p>
    </div>
  `,
  styleUrl: './demo.scss',
})
export class McpDemo {
  protected readonly tools = TOOLS;
  protected readonly chosen = signal(TOOLS[2]);
}
