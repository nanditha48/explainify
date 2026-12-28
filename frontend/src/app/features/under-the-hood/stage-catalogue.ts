/**
 * Plain-language and technical descriptions of the stages the backend records. These describe
 * what the CODE does at that stage in general; the values on screen (timings, counts, scores) come
 * from the trace itself. A stage name the catalogue doesn't know is shown by its raw name, never
 * given an invented description.
 */

export type ExplainMode = 'beginner' | 'technical';

export interface StageInfo {
  /** Short, friendly label (beginner mode). */
  title: string;
  /** One or two sentences for someone new to AI systems. */
  beginner: string;
  /** What actually happens, in engineering terms. */
  technical: string;
}

const NODE_INFO: Record<string, StageInfo> = {
  prepare: {
    title: 'Getting the document ready',
    beginner: 'Explainify checks the document exists and is ready to answer questions.',
    technical: 'LangGraph node: loads the document (404 if missing, 409 if still processing) and fixes the request’s limits.',
  },
  load_memory: {
    title: 'Remembering the conversation',
    beginner: 'Earlier questions in this conversation are read back, so follow-ups make sense.',
    technical: 'LangGraph node: reads the conversation’s recent turns from Postgres as rewrite history.',
  },
  classify: {
    title: 'Is this a follow-up?',
    beginner: 'A quick check (no AI) of whether the question depends on earlier ones.',
    technical: 'LangGraph node: rule-based skip_rewrite(); decides whether the rewrite node runs.',
  },
  rewrite: {
    title: 'Rewriting the follow-up',
    beginner: 'The AI turns a follow-up like “why?” into a question that stands on its own.',
    technical: 'LangGraph node: LLM query rewriting with guards against invented terms.',
  },
  retrieve: {
    title: 'Searching the document',
    beginner: 'Explainify looks for the passages most likely to answer the question.',
    technical: 'LangGraph node: RetrievalService.retrieve (dense ‖ BM25 → RRF → cross-encoder).',
  },
  select_context: {
    title: 'Choosing what the AI reads',
    beginner: 'Only relevant, non-repeated passages are kept, within a size limit.',
    technical: 'LangGraph node: relevance thresholds, near-duplicate removal and a character budget.',
  },
  check_coverage: {
    title: 'Does the document mention it?',
    beginner: 'If the question names something the document never mentions, Explainify stops here.',
    technical: 'LangGraph node: specific-term coverage check against the document’s terms.',
  },
  generate: {
    title: 'Writing the answer',
    beginner: 'The AI writes an answer using only the chosen passages, citing them.',
    technical: 'LangGraph node: structured generation (RagAnswerDraft) from the datamarked passages.',
  },
  verify: {
    title: 'Checking the answer',
    beginner: 'A second, smaller model checks each sentence is really backed by the passages.',
    technical: 'LangGraph node: claim splitting + NLI entailment/contradiction per claim.',
  },
  respond: {
    title: 'Preparing the reply',
    beginner: 'The checked answer and its sources are put together.',
    technical: 'LangGraph node: answer_fields(): removes unsupported claims, attaches cited sources.',
  },
  abstain: {
    title: 'Saying “I don’t know”',
    beginner: 'Instead of guessing, Explainify says the document doesn’t answer this.',
    technical: 'LangGraph node: abstention response with its reason.',
  },
  save_turn: {
    title: 'Saving this turn',
    beginner: 'This question and answer are saved so the next follow-up can use them.',
    technical: 'LangGraph node: persists the turn to the conversation (Postgres).',
  },
};

const STAGES: Record<string, StageInfo> = {
  request: {
    title: 'Your request',
    beginner: 'Everything that happened from the moment your request arrived until the reply left.',
    technical: 'The HTTP request as handled by FastAPI (root span).',
  },
  'mcp.tool_call': {
    title: 'A tool call',
    beginner: 'Another program asked Explainify to do something, through MCP.',
    technical: 'An in-process MCP tool call (root span), with its time limit.',
  },
  'request.validation': {
    title: 'Checking your request',
    beginner: 'The request is checked for the right fields and sensible values.',
    technical: 'Pydantic validation of the request body (fields provided are listed by name only).',
  },
  'model.selection': {
    title: 'Choosing the AI model',
    beginner: 'Which local AI model will write the reply.',
    technical: 'The configured Ollama model, and whether it is the production default.',
  },
  'prompt.construction': {
    title: 'Writing instructions for the AI',
    beginner: 'Explainify writes the instructions the AI will follow. Only their size is shown.',
    technical: 'Prompt template rendered; system/user sizes in characters and sampling options.',
  },
  'llm.generate_structured': {
    title: 'Asking the AI',
    beginner: 'The AI is asked for a reply in an exact format; an unusable reply is asked for again.',
    technical: 'Structured generation with a JSON schema; retried when the output breaks the contract.',
  },
  'llm.attempt': {
    title: 'One try',
    beginner: 'One attempt at getting a usable reply from the AI.',
    technical: 'One attempt of generate_structured (inference → parse → validate).',
  },
  'llm.inference': {
    title: 'The AI writes',
    beginner: 'The local AI model reads the instructions and writes its reply, word by word.',
    technical: 'Ollama /api/chat call; timings are Ollama’s own (load, prompt evaluation, generation).',
  },
  'response.parsing': {
    title: 'Reading the reply',
    beginner: 'The reply is read as data.',
    technical: 'JSON parsing of the model output.',
  },
  'output.validation': {
    title: 'Checking the reply’s shape',
    beginner: 'The reply must have every expected part, of the right kind.',
    technical: 'Pydantic validation against the output contract.',
  },
  'response.assembly': {
    title: 'Putting the reply together',
    beginner: 'The pieces are assembled into what you see.',
    technical: 'Response model assembly.',
  },
  'quiz.shuffle': {
    title: 'Shuffling the options',
    beginner: 'Answer options are shuffled so the right answer isn’t always in the same place.',
    technical: 'Option shuffle; correct-answer positions before and after.',
  },
  'answer.workflow': {
    title: 'Answering from your document',
    beginner: 'The whole process of answering a question from your PDF.',
    technical: 'answer_question(): runs the configured orchestrator (LangGraph or sequential).',
  },
  'graph.run': {
    title: 'The answer workflow',
    beginner: 'A series of steps, where each step decides what happens next.',
    technical: 'LangGraph ainvoke() with a recursion limit; path = the nodes that ran.',
  },
  'graph.route': {
    title: 'Deciding the next step',
    beginner: 'After a step, Explainify decides where to go next.',
    technical: 'A conditional edge’s router: the target it chose, and the state it chose from.',
  },
  retrieval: {
    title: 'Finding passages',
    beginner: 'Searching your document two ways at once, then combining and re-ordering the results.',
    technical: 'RetrievalService.retrieve: mode, fallback, candidates and relevance flags.',
  },
  'retrieval.embed_query': {
    title: 'Turning the question into numbers',
    beginner: 'The question becomes a list of numbers that captures its meaning.',
    technical: 'Sentence-transformers query embedding (bi-encoder).',
  },
  'retrieval.dense': {
    title: 'Searching by meaning',
    beginner: 'Finds passages whose meaning is close to the question, even with different words.',
    technical: 'pgvector cosine similarity search over chunk embeddings.',
  },
  'retrieval.bm25': {
    title: 'Searching by keywords',
    beginner: 'Finds passages that share the question’s important words.',
    technical: 'BM25 (Okapi) over the document’s chunks; index cached per document.',
  },
  'retrieval.fusion': {
    title: 'Combining both searches',
    beginner: 'The two result lists are merged; passages found by both rise to the top.',
    technical: 'Reciprocal Rank Fusion: score = Σ w / (k + rank).',
  },
  'retrieval.rerank': {
    title: 'Re-reading the best passages',
    beginner: 'A more careful model reads the question and each passage together and re-orders them.',
    technical: 'Cross-encoder reranking (ms-marco MiniLM); raw logits.',
  },
  'retrieval.fallback': {
    title: 'Falling back',
    beginner: 'A step wasn’t available, so Explainify used the next-best way instead.',
    technical: 'Retrieval mode fallback, with the reason.',
  },
  'retrieval.similarity_lookup': {
    title: 'Filling in missing scores',
    beginner: 'Passages found only by keywords get a meaning score too, for the relevance check.',
    technical: 'Cosine similarity lookup for BM25-only candidates.',
  },
  'model.load': {
    title: 'Loading a model',
    beginner: 'A local model is loaded into memory. This happens once; later requests skip it.',
    technical: 'Lazy model load. loaded_here=true: this request loaded it; false: it waited for another request’s load.',
  },
  'model.predict': {
    title: 'Scoring with a model',
    beginner: 'The model scores each pair of texts.',
    technical: 'Cross-encoder predict() in batches; model_was_loaded = already in memory.',
  },
  'model.encode': {
    title: 'Encoding with a model',
    beginner: 'The model turns text into numbers.',
    technical: 'Sentence-transformers encode(); model_was_loaded = already in memory.',
  },
  'context.selection': {
    title: 'Choosing what the AI reads',
    beginner: 'Each passage is kept, or dropped as irrelevant, repeated or over the size limit.',
    technical: 'select_context(): relevance, near-duplicate (Jaccard) and character-budget decisions.',
  },
  'coverage.check': {
    title: 'Checking the document mentions it',
    beginner: 'Counts the specific names in the question that the document never mentions.',
    technical: 'check_coverage(): specific terms vs. the document’s term index (counts only).',
  },
  rewrite: {
    title: 'Rewriting the follow-up',
    beginner: 'The follow-up is turned into a stand-alone question, or left as it is.',
    technical: 'rewrite_question(): decision, trigger and term-guard outcome (counts only).',
  },
  'answer.generate': {
    title: 'Writing an answer',
    beginner: 'One attempt at writing an answer from the passages.',
    technical: 'generate_draft(): prompt + structured LLM call; is_retry for a second attempt.',
  },
  'answer.verify': {
    title: 'Checking every sentence',
    beginner: 'Each sentence is checked against the passages it cites.',
    technical: 'AnswerVerifier.verify(): per-claim NLI verdicts against the thresholds shown.',
  },
  'answer.abstain': {
    title: 'Not answering',
    beginner: 'Explainify decided not to answer, rather than guess.',
    technical: 'abstention_fields(): reason, retries, whether the model was called.',
  },
  'answer.compose': {
    title: 'Putting the answer together',
    beginner: 'The checked answer is assembled with its sources and pages.',
    technical: 'answer_fields(): claim removal, citations and pages.',
  },
  'memory.preferences.read': {
    title: 'Reading your preferences',
    beginner: 'Which kinds of preference you saved (never what they say).',
    technical: 'Learner profile read; categories only, never values.',
  },
  'memory.conversation.open': {
    title: 'Opening the conversation',
    beginner: 'The conversation this question belongs to is found and checked.',
    technical: 'open_conversation(): ownership, expiry and kind checks.',
  },
  'memory.turns.read': {
    title: 'Reading earlier turns',
    beginner: 'Earlier questions in this conversation are read back.',
    technical: 'Recent turns read from Postgres (count only).',
  },
  'memory.turn.save': {
    title: 'Saving this turn',
    beginner: 'This question and answer are saved for follow-ups.',
    technical: 'Turn persisted; a failure keeps the answer and reports saved=false.',
  },
  'memory.personalisation': {
    title: 'Personalising',
    beginner: 'How many lines of your saved preferences were added to the instructions.',
    technical: 'Prompt lines added from the learner profile (count only).',
  },
  'follow_up.resolve': {
    title: 'Understanding the follow-up',
    beginner: 'What “make it simpler” or similar refers to.',
    technical: 'Follow-up intent resolution against earlier turns.',
  },
  'style.selection': {
    title: 'Choosing the style',
    beginner: 'Where the explanation style came from.',
    technical: 'Style source (request, follow-up or saved preference; saved values are not shown).',
  },
};

export function stageInfo(name: string): StageInfo | null {
  if (name.startsWith('graph.') && NODE_INFO[name.slice(6)]) return NODE_INFO[name.slice(6)];
  return STAGES[name] ?? null;
}

export function nodeInfo(node: string): StageInfo | null {
  return NODE_INFO[node] ?? null;
}

export function stageLabel(name: string, mode: ExplainMode): string {
  if (mode === 'technical') return name;
  return stageInfo(name)?.title ?? name;
}

const ERRORS: Record<string, string> = {
  invalid_output: 'The AI’s reply didn’t have the required shape.',
  llm_unavailable: 'The local AI (Ollama) couldn’t be reached.',
  llm_timeout: 'The local AI took too long to reply.',
  llm_bad_response: 'The local AI replied with something unusable.',
  llm_error: 'The local AI reported an error.',
  model_not_found: 'The configured AI model isn’t installed in Ollama.',
  reranker_unavailable: 'The re-ordering model wasn’t available.',
  verifier_unavailable: 'The checking model wasn’t available.',
  embedding_unavailable: 'The model that turns text into numbers wasn’t available.',
  database_unavailable: 'The database couldn’t be reached.',
  document_not_found: 'That document doesn’t exist (any more).',
  document_not_ready: 'That document is still being processed.',
  memory_disabled: 'Memory is switched off on this server.',
  conversation_not_found: 'That conversation wasn’t found.',
  conversation_expired: 'That conversation has expired.',
  conversation_mismatch: 'That conversation belongs to something else.',
  invalid_request: 'The request wasn’t valid.',
  workflow_error: 'The workflow ran more steps than allowed.',
  timeout: 'This took longer than allowed.',
  tool_timeout: 'The tool call took longer than allowed.',
  cancelled: 'This was stopped from outside (a time limit), so it didn’t finish.',
  internal_error: 'Something unexpected went wrong.',
};

export function errorText(code: string): string {
  return ERRORS[code] ?? code;
}

const ABSTAIN: Record<string, string> = {
  no_relevant_passages:
    'None of the passages found were relevant enough, so the AI wasn’t asked to guess.',
  not_in_document:
    'The question names something the document never mentions, so the AI wasn’t asked.',
  model_abstained: 'The AI read the passages and said they don’t answer the question.',
  failed_verification:
    'The answer couldn’t be backed by the passages, even after a second try, so it wasn’t shown.',
};

export function abstainText(reason: string): string {
  return ABSTAIN[reason] ?? reason;
}

export const OPERATION_LABELS: Record<string, string> = {
  explain: 'Explanation',
  quiz: 'Quiz',
  ask: 'Document answer',
  search: 'Retrieval comparison',
  mcp_tool: 'MCP tool call',
};
