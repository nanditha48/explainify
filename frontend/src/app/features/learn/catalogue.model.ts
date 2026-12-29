/**
 * The code catalogue and system map, as backend/learning_tools/build_catalogue.py writes them to
 * ./content (generated from learning/*.toml and the committed source; never edited by hand).
 *
 * Text arrives as data, never as HTML: a Block is a paragraph or a bullet list of Parts, and a
 * Part is plain text ('t'), inline code ('c') or bold text ('b'). Highlighted code arrives as
 * lines of [token class, text] pairs, where the class is a Pygments short name such as 'k'
 * (keyword) or 'nf' (function name), or '' for plain text.
 */

export type Part = ['t' | 'c' | 'b', string];
export type Block = { type: 'p'; parts: Part[] } | { type: 'ul'; items: Part[][] };
export type Token = [string, string];

export interface CodeNote {
  /** 1, 2, … in snippet order. */
  n: number;
  /** The source line (in the file) the note points at. */
  line: number;
  anchor: string;
  beginner: Part[];
  technical: Part[];
}

export interface CallSite {
  symbol: string;
  file: string;
  line: number;
  /** Always 'static': found by reading the code, not by running it. */
  how: 'static';
  /** The catalogue entry for the caller, when there is one. */
  entry: string | null;
}

export interface CodeEntrySummary {
  id: string;
  title: string;
  language: 'python' | 'typescript' | 'sql';
  file: string;
  symbol: string;
  startLine: number;
  endLine: number;
}

export interface CodeEntry extends CodeEntrySummary {
  /** The last commit that changed this file; its blob is the one shown. */
  commit: string;
  /** The git blob hash of the file at that commit (equal to HEAD's when generated). */
  blobSha: string;
  /** One list of tokens per source line, from startLine to endLine. */
  lines: Token[][];
  notes: CodeNote[];
  inputs: Block[];
  outputs: Block[];
  calledBy: CallSite[];
  calls: { entry: string; symbol: string }[];
  /** The trace code_ref values this entry explains. */
  codeRefs: string[];
  usedBy: { components: string[]; concepts: string[] };
}

export interface EdgeEvidence {
  kind: 'identifier' | 'text';
  value: string;
  entry: string;
  file: string;
  line: number;
  matchedIn?: string;
}

export interface SystemComponent {
  id: string;
  layer: string;
  name: string;
  inProduction: boolean;
  summary: { beginner: Block[]; technical: Block[] };
  /** The trace span names this component records; empty when it isn't traced. */
  spanNames: string[];
  codeEntries: CodeEntrySummary[];
  concepts: string[];
  dependsOn: { to: string; evidence: EdgeEvidence }[];
  /** The beginner-first identity: an everyday name and picture, then what it does in plain words. */
  learn: {
    friendly: string;
    icon: string;
    what: Part[];
    why: Part[];
    takes: Part[];
    gives: Part[];
  };
}

export interface TourStep {
  components: string[];
  /** The trace spans that show this step happening (each belongs to one of its components). */
  spans: string[];
  say: Part[];
  /** Set when the step happens only in some requests. */
  when: Part[] | null;
}

/** An illustrated walkthrough of one kind of question through the real components. */
export interface Tour {
  id: string;
  title: string;
  question: string;
  steps: TourStep[];
}

export interface LearningPath {
  number: number;
  title: string;
  /** What the path teaches, in one line. */
  teaches: Part[];
  concepts: string[];
  planned: string[];
}

export type Implemented = 'yes' | 'partly' | 'experiment' | 'general';

export interface ConceptSummary {
  id: string;
  title: string;
  path: number;
  order: number;
  /** An emoji: the concept's picture. */
  icon: string;
  /** One line: what the concept is about. */
  hook: string;
  implemented: Implemented;
  /** Learn-page topics this concept teaches: lowercase words, matched whole (see ai-bridge.ts). */
  aliases: string[];
  /** The concepts this one builds on, each earlier in the reading order: guidance, never a lock. */
  buildsOn: string[];
}

export interface SystemMap {
  layers: string[];
  components: SystemComponent[];
  /** Span name → the one component that records it. */
  spanIndex: Record<string, string>;
  /** Trace code_ref → the code entry that explains it. */
  codeRefIndex: Record<string, string>;
  coverage: {
    codeRefs: number;
    explained: number;
    notYetExplained: string[];
    external: string[];
    dynamic: { file: string; expression: string; why: string }[];
  };
  paths: LearningPath[];
  concepts: ConceptSummary[];
  tours: Tour[];
}

export type Visual =
  | { kind: 'illustration'; title: string; caption: Block[]; stages: string[][] }
  | { kind: 'your-run'; title: string; caption: Block[]; spans: string[]; view: 'stations' | 'retrieval' };

export interface ConceptContent {
  id: string;
  title: string;
  path: number;
  order: number;
  implemented: Implemented;
  icon: string;
  hook: string;
  summary: { beginner: Block[]; technical: Block[] };
  understand: {
    /** Why we need it: the problem it solves. */
    why: Block[];
    /** Where the same idea turns up in everyday life. */
    everyday: Block[];
    beginner: Block[];
    technical: Block[];
    analogy: Block[];
    example: Block[];
    limits: Block[];
    check: { question: Part[]; answer: Block[] }[];
  };
  visualise: Visual[];
  /** Code entry ids, in reading order. */
  code: string[];
  decisions: { text: Block[]; source: string; heading: string }[];
  components: string[];
  /** Other concepts worth reading next. */
  related: string[];
  /** The technical deep dive (collapsed by default). */
  deep: {
    terms: { term: string; meaning: Part[] }[];
    math: Block[];
    tradeoffs: Block[];
    interview: { question: Part[]; answer: Block[] }[];
  };
  codeEntries: CodeEntrySummary[];
}
