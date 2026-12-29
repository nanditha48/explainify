import { Component, computed, signal } from '@angular/core';
import data from '../../recorded/mcp.json';
import { LabHead, stepper } from '../lab-kit';
import type { Lab } from '.';

interface Param { name: string; type: string; description: string }
interface Tool { name: string; title: string; description: string; readOnly: boolean; required: string[]; params: Param[] }
const TOOLS = (data as unknown as { tools: Tool[] }).tools;

const MESSAGES = [
  { dir: 'right', method: 'initialize', say: 'The assistant app starts Explainify’s MCP server on your machine and they agree on a protocol version.' },
  { dir: 'right', method: 'tools/list', say: 'The app asks what Explainify can do.' },
  { dir: 'left', method: 'result: 3 tools', say: `Explainify answers with its tools: ${TOOLS.map((t) => t.name).join(', ')}, each with a description and its inputs.` },
  { dir: 'right', method: 'tools/call ask_document', say: 'The assistant decides to use a tool and sends its arguments.' },
  { dir: 'down', method: 'the normal pipeline', say: 'Explainify runs the same workflow as the web app: retrieval, the local model, verification.' },
  { dir: 'left', method: 'result', say: 'The answer, its sources and its verification status go back to the assistant.' },
];

@Component({
  selector: 'app-mcp-visual',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="An AI assistant using Explainify" kind="illustration" detail="the MCP message flow" />
      <div class="lanes" aria-hidden="true">
        <span class="actor">🤖 Assistant app</span>
        <span class="wire">
          @for (m of messages; track $index; let i = $index) {
            <span class="msg" [class]="'msg ' + m.dir" [class.on]="i === play.step()" [class.past]="i < play.step()">{{ m.method }}</span>
          }
        </span>
        <span class="actor">🔌 Explainify MCP server</span>
      </div>
      <p class="say stage" aria-live="polite"><strong>{{ play.step() + 1 }}. {{ messages[play.step()].method }}</strong>: {{ messages[play.step()].say }}</p>
      <div class="play">
        <button type="button" (click)="play.toggle()" [attr.aria-pressed]="play.playing()">{{ play.playing() ? 'Pause' : 'Play' }}</button>
        <span class="dots">
          @for (m of messages; track $index; let i = $index) {
            <button type="button" [class.on]="i === play.step()" (click)="play.go(i)" [attr.aria-label]="'Message ' + (i + 1)">{{ i + 1 }}</button>
          }
        </span>
      </div>
      <p class="note">Messages are JSON-RPC over the server’s standard input and output: no network port, no account, everything stays local.</p>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `
    .lanes { display: grid; grid-template-columns: minmax(80px, 1fr) minmax(0, 3fr) minmax(80px, 1fr); gap: var(--space-2); align-items: stretch; }
    .actor { display: grid; place-items: center; padding: var(--space-2); border-radius: var(--radius-md); background: hsl(var(--hue) 70% 55% / 0.14); font-weight: 700; text-align: center; font-size: 12px; }
    .wire { display: grid; gap: 6px; padding: var(--space-2) 0; }
    .msg { padding: 4px 8px; border-radius: 6px; border: 1px dashed var(--border); font-family: ui-monospace, Menlo, monospace; font-size: 11px; opacity: 0.35; transition: opacity 0.3s, background 0.3s; overflow-wrap: anywhere; }
    .msg.right { text-align: right; } .msg.right::after { content: ' →'; }
    .msg.left::before { content: '← '; } .msg.down { text-align: center; font-style: italic; }
    .msg.past { opacity: 0.7; }
    .msg.on { opacity: 1; border-style: solid; border-color: hsl(var(--hue) 60% 50%); background: hsl(var(--hue) 70% 55% / 0.16); }
    @media (prefers-reduced-motion: reduce) { .msg { transition: none; } }
  `,
})
export class McpVisual {
  protected readonly messages = MESSAGES;
  protected readonly play = stepper(() => MESSAGES.length, 1700);
}

@Component({
  selector: 'app-mcp-experiment',
  imports: [LabHead],
  template: `
    <div class="lab">
      <app-lab-head title="Explainify’s tools, as an assistant sees them" kind="code" detail="the real tool list (list_tools)" />
      <div class="chips" role="group" aria-label="Tool">
        @for (t of tools; track t.name) {
          <button type="button" class="chip" [attr.aria-pressed]="t.name === tool().name" (click)="choose(t.name)">{{ t.name }}</button>
        }
      </div>
      <div class="stage">
        <p><strong>{{ tool().title }}</strong> @if (tool().readOnly) { <span class="pill good">read-only</span> } @else { <span class="pill">may change data</span> }</p>
        <p class="note">{{ tool().description }}</p>
      </div>
      <div class="grid2">
        <form class="stage params" (submit)="$event.preventDefault()" aria-label="Arguments">
          @for (p of tool().params; track p.name) {
            <label>
              <span><code>{{ p.name }}</code> @if (tool().required.includes(p.name)) { <span class="pill warn">required</span> } <span class="num">{{ p.type }}</span></span>
              @if (p.type === 'boolean') {
                <input type="checkbox" [checked]="args()[p.name] === true" (change)="setArg(p.name, $any($event.target).checked)" />
              } @else {
                <input type="text" [value]="args()[p.name] ?? ''" (input)="setArg(p.name, $any($event.target).value)" />
              }
              <span class="note">{{ p.description }}</span>
            </label>
          }
        </form>
        <div class="stage">
          <app-lab-head title="The message the assistant would send" kind="illustration" detail="not sent anywhere" />
          <pre aria-live="polite">{{ message() }}</pre>
          @if (missing().length) { <p><span class="pill bad">missing {{ missing().join(', ') }}</span></p> }
          @else { <p><span class="pill good">complete</span></p> }
        </div>
      </div>
    </div>
  `,
  styleUrl: '../lab.scss',
  styles: `.params { display: grid; gap: var(--space-3); } .params label { display: grid; gap: 4px; }`,
})
export class McpExperiment {
  protected readonly tools = TOOLS;
  protected readonly name = signal(TOOLS[0].name);
  protected readonly tool = computed(() => TOOLS.find((t) => t.name === this.name())!);
  protected readonly args = signal<Partial<Record<string, string | boolean>>>({ question: 'What does E-271 mean?' });
  protected readonly missing = computed(() => this.tool().required.filter((r) => this.args()[r] === undefined || this.args()[r] === ''));
  protected readonly message = computed(() => {
    const valid = new Set(this.tool().params.map((p) => p.name));
    const args = Object.fromEntries(Object.entries(this.args()).filter(([k, v]) => valid.has(k) && v !== '' && v !== false));
    for (const p of this.tool().params) if (p.type.startsWith('integer') && typeof args[p.name] === 'string' && /^\d+$/.test(args[p.name] as string)) args[p.name] = Number(args[p.name]) as unknown as string;
    return JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: this.tool().name, arguments: args } }, null, 2);
  });
  protected choose(name: string): void {
    this.name.set(name);
    this.args.set({});
  }
  protected setArg(k: string, v: string | boolean): void {
    this.args.set({ ...this.args(), [k]: v });
  }
}

export const LAB: Lab = { visual: McpVisual, experiment: McpExperiment };
