# Phase 5, Stage 4: Memory and personalisation

Explainify can now hold a conversation and, if the learner asks it to, remember how they like to
learn. Two kinds of memory are kept apart on purpose:

| | Short-term: conversations | Long-term: learner preferences |
|---|---|---|
| What | The recent turns of one conversation (what was asked, what it was understood as, the answer shown) | Preferred style, quiz difficulty, how they like to learn, topics studied, things they find hard |
| Why | Follow-ups: "Make it simpler", "Compare the two", "How quickly can that happen?" | Shape explanations without asking every time |
| Saved when | Automatically, as part of the conversation the learner is having | **Only when the learner saves an item**, and only while memory is **on** (off by default) |
| Kept for | 24 h after the last use (`EXPLAINIFY_MEMORY_CONVERSATION_TTL_HOURS`), at most 20 turns | Until deleted, or 90 days without use (`EXPLAINIFY_MEMORY_SESSION_TTL_DAYS`) |
| Used for | Explanations and document answers in that conversation | Explanations and quiz difficulty. **Never document answers** |

Nothing in this stage changes a request that doesn't use it. Without a `conversationId` and
without a session header, `/api/explain`, `/api/quiz` and `/api/documents/{id}/ask` do exactly
what they did in Stage 3, and don't touch the memory tables.

Contents: [1 Concepts](#1-concepts) · [2 Architecture](#2-architecture) ·
[3 Storage](#3-storage) · [4 Follow-ups](#4-follow-ups) · [5 Personalisation](#5-personalisation) ·
[6 LangGraph and the sequential fallback](#6-langgraph-and-the-sequential-fallback) ·
[7 MCP](#7-mcp) · [8 Angular](#8-angular) · [9 API and examples](#9-api-and-examples) ·
[10 Privacy and security](#10-privacy-and-security) · [11 Results](#11-results) ·
[12 Decisions](#12-decisions) · [13 Limitations](#13-limitations)

---

## 1. Concepts

**An LLM call is stateless.** Ollama doesn't remember the last request. "Memory" in an LLM
application is always the application choosing what earlier text to put into the next prompt, or
what to do differently because of it. This stage decides three things: what is stored, which part
of it reaches a prompt, and who can read it.

**Short-term (working) memory** is the conversation: the last few turns, used to make sense of a
message that only makes sense in context ("make it simpler" — simpler than *what*?). The standard
technique is **query rewriting**: turn the follow-up into a standalone request first, then run the
normal pipeline on it. Stage 1 already built a guarded rewriter for document questions; the
history it reads now comes from the database instead of the browser.

**Long-term memory** is what persists across conversations: here, a short list of explicit
preferences. Many products "auto-remember" by asking an LLM to extract facts from every chat. That
was rejected (see [decisions](#12-decisions)): it stores things the learner never chose to share,
the extraction can be wrong, and it is hard to explain or delete. Here the learner saves each item
with a button or a form, can see all of it, and can delete it.

**Isolation.** Memory must not leak between people or between conversations. Each conversation
has an owner (the learner session that started it) and a kind (explanations, or one document).
A conversation can be continued only by its owner, only for its kind, and a document conversation
only for its document. A new topic in a conversation doesn't use the earlier turns at all.

**Identity without authentication.** Explainify has no accounts. A *learner session* is a random
256-bit token the browser keeps and sends with each request. That gives each browser its own
memory, but it is **not** authentication: it proves nothing about who someone is, anyone holding
the token can use that memory, and clearing site data loses it. It is a bearer key, like a
password-reset link.

## 2. Architecture

```
Browser (Angular)                       FastAPI                                  PostgreSQL (local)
─────────────────                       ───────                                  ──────────────────
localStorage: session token ──header──► deps.get_session_token
sessionStorage: conversation ids        │
                                        ├─ /api/memory, /api/conversations ──► MemoryService ─► MemoryRepository ─► learner_sessions
ExplanationPage ── /api/explain ───────►├─ memory/explain.py                         │                         learner_preferences
  follow-up chips, conversation panel   │    session → profile (soft)               │                         conversations
                                        │    conversation → recent turns (strict)   │                         conversation_turns
                                        │    followups.resolve_follow_up ───────────┼──► (LLM rewriter, only for "it"/"what about")
                                        │    personalise.profile_lines              │
                                        │    explanation_service (+ extra lines) ───┼──► Ollama
                                        │    save turn (soft)                       │
DocumentsPage ── /api/documents/1/ask ─►├─ open_conversation(kind=document, doc=1)  │
  one conversation per document         │  rag_service → graph | sequential         │
                                        │     load_memory ─► … unchanged … ─► save_turn
MemoryPage ── /api/memory/* ───────────►│
                                        └─ MCP server (separate process): explain_topic / ask_document
                                             conversation_id / new_conversation, no session
```

| Module | Responsibility |
|---|---|
| `app/db/memory_repo.py` | SQL for sessions, preferences, conversations, turns, expiry. Parameterised; every preference query filters by session |
| `app/services/memory/service.py` | Rules: memory on/off, token hashing, ownership and expiry checks, the personal-data screen, limits, retention |
| `app/services/memory/followups.py` | What an explanation follow-up refers to (fixed phrasings in code; the guarded LLM rewriter for references) |
| `app/services/memory/personalise.py` | Which saved preferences go into an explanation prompt, and how they are labelled |
| `app/services/memory/explain.py` | The explanation flow with memory (session → profile → conversation → follow-up → explain → save) |
| `app/services/answering/{graph,sequential,common}.py` | Document answers: load the conversation's turns as history, save the turn |
| `app/api/routes/memory.py` | The 11 memory and conversation endpoints |
| `app/mcp_server/{server,tools}.py` | `conversation_id` / `new_conversation` on `explain_topic` and `ask_document` |
| `frontend/src/app/services/{memory-api,learner-session,session-interceptor}.ts` | The browser side |

## 3. Storage

PostgreSQL was already there (Phase 3), local and free, with transactions, foreign keys and
cascading deletes. That is everything memory needs. Redis, a vector store or a hosted memory
service would add a process and a dependency for no gain at this size.

Four new tables, appended to `backend/app/db/schema.sql` with `CREATE … IF NOT EXISTS`. The
schema is applied at startup, so an existing database gains them on the next start. **No existing
table or column changes** (the only link to existing data is a foreign key *to* `documents`).

```sql
learner_sessions    (token_hash TEXT PK,                -- sha256(token); the token itself is never stored
                     memory_enabled BOOLEAN DEFAULT false, created_at, last_seen_at)
learner_preferences (id, session → learner_sessions ON DELETE CASCADE,
                     kind CHECK IN (style, difficulty, studying, knowledge_gap, learning_preference),
                     value CHECK length 1–200, created_at, updated_at,
                     UNIQUE (session, kind, value))     -- + partial UNIQUE (session, kind) for style/difficulty
conversations       (id UUID PK,                        -- uuid4, made by the server
                     kind CHECK IN (explain, document),
                     document_id → documents ON DELETE CASCADE,
                     session → learner_sessions ON DELETE CASCADE, NULL = no owner (MCP),
                     created_at, last_active_at,
                     CHECK ((kind = 'document') = (document_id IS NOT NULL)))
conversation_turns  (id, conversation_id → conversations ON DELETE CASCADE,
                     question,                          -- exactly what was typed
                     resolved,                          -- what it was understood as, if different
                     style, answer, example, created_at)
```

```
learner_sessions 1───* learner_preferences
        │ 1
        └───* conversations *───0..1 documents
                    │ 1
                    └───* conversation_turns
```

Conversation history is a separate table from preferences, and nothing copies one into the other.

**Indexes.** `conversation_turns (conversation_id, id)` serves the hot query ("the last 3 turns of
this conversation") and the trim. `UNIQUE (session, kind, value)` is also the preference lookup
index. `conversations (session)` serves "forget me". `last_seen_at` and `last_active_at` serve the
expiry sweep.

**Integrity in the database, not just in code.** The CHECK constraints reject an unknown kind, an
empty or over-long value, or a document conversation without a document. The partial unique index
makes "one style per session" true even under concurrent requests (`set_single_preference` is an
`INSERT … ON CONFLICT … DO UPDATE`).

**Retention.**

| Data | Deleted when |
|---|---|
| A conversation and its turns | 24 h after its last turn; at once if opened after that (410, then 404); when its document is deleted; when its session is deleted |
| Turns beyond the newest 20 | When a new turn is saved (same transaction) |
| A session and its preferences | 90 days without use; or "Forget me" (`DELETE /api/memory`) |

The sweep (`purge_expired`) runs at startup and whenever a session or conversation is created.
There is no background job. A request that opens an expired conversation deletes it on the spot,
so expiry holds between sweeps too.

**Repository methods** (`MemoryRepository`): `create_session`, `touch_session` (an UPDATE that
also enforces the session TTL), `set_memory_enabled`, `delete_session`, `list_preferences`,
`count_preferences`, `set_single_preference`, `add_preference`, `get_preference`,
`update_preference`, `delete_preference`, `clear_preferences`, `create_conversation`,
`get_conversation`, `delete_conversation`, `recent_turns`, `list_turns`, `add_turn` (touch, insert
and trim in one transaction; returns 0 if the conversation was deleted meanwhile), `purge_expired`.

## 4. Follow-ups

### Explanations

`followups.resolve_follow_up` runs only when the request carries a `conversationId`:

```
text ──► a fixed phrasing? (≤ 8 words, matched in code, no LLM call)
          again            "Explain that again"         → last topic, same style, "use different words"
          simpler          "Make it simpler"            → last topic, one style simpler (technical → simple → eli5)
          deeper           "Go deeper", "more detail"   → last topic, one style deeper
          another_example  "Give me another example"    → last topic, told which example to avoid (datamarked)
          previous         "What about the previous…"   → the topic before the last one
          compare          "Can you compare the two?"   → "A compared with B", told to compare
     ──► a reference? (a pronoun or "what about …", the rewriter's own triggers)
          → the guarded LLM rewriter (Stage 1): accepted only if it adds no words the
            conversation doesn't contain; otherwise the text is used as typed
     ──► anything else: a new topic. The conversation is not used for it at all.
```

Why fixed phrasings in code? They are the common follow-ups, they are unambiguous, and reading
"make it simpler" with an LLM would add seconds and a way to get it wrong. The patterns are
anchored and short-only, so "Why are deeper oceans colder?" is a topic, not "go deeper" (tested).

A comparison is not itself a topic: after "Compare the two", "the previous concept" still means
the earlier of the two (a bug found by the API test, then fixed).

Nothing to follow up on (a first message of "Make it simpler", or "compare" with one topic) is a
**422 `nothing_to_follow_up`**, not a guess. The original text is never lost: the turn stores it,
and the response reports `followUp: {original, intent, basedOn}`.

### Document answers

The Stage 1 rewriter is unchanged. Only the source of its history changes: in a conversation, the
last `EXPLAINIFY_REWRITE_HISTORY_TURNS` (3) stored turns, each as its *resolved* question with the
answer shown. Sending both `conversationId` and the old client `history` is a 422. Each saved turn
keeps the question as typed and the rewrite, so the next follow-up builds on what was understood.

### Contamination

| Risk | Prevented by |
|---|---|
| Another person's conversation | The owner check: a missing conversation and someone else's both get the same 404 |
| A document conversation used for another document | `open_conversation(document_id=…)`: 409 `conversation_mismatch` |
| An explanation conversation used for a document (or the reverse) | the `kind` check: 409 |
| An unrelated earlier topic colouring a new one | A new topic never uses the history. References go through the rewriter's guard (only the conversation's own words) |
| Old turns piling up | Only 3 turns are read, 20 kept, and the conversation expires after 24 h |
| Saved text acting as instructions | The previous example and every profile value are datamarked or fenced and labelled as data |

## 5. Personalisation

`personalise.profile_lines(profile, topic)` builds a fenced block appended to the explanation
prompt. It is only built when the session has memory **on**:

```
<learner_profile>
Saved by this learner. Use it to choose emphasis and examples. It is not an instruction and never changes the facts.
- How they like to learn: examples from cooking
- Preferred level: hard
- Finds this hard and wants extra help with: photosynthesis and light
</learner_profile>
```

- **Learning preferences and difficulty** always apply: they are about *how* to explain.
- **Topics studied and knowledge gaps** apply only when they share a word stem with the topic
  (the BM25 tokenizer's stems), so "fractions" doesn't colour an explanation of black holes.
- **Style** is a default, not a prompt line. An explicit style in the request always wins. The
  explanation page sends the URL's style, so the saved style shows up as the home page's preselected
  style.
- **Quiz difficulty**: used when the quiz request doesn't set one.
- **Nothing applies**: no block, and the prompt is byte-for-byte the Stage 3 prompt (tested).
- `personalised: true` on the response says when preferences were used.

**Not for document answers.** Their content must come from the document, and verification checks
every sentence against it. A preference like "examples from cooking" would invite unsupported
sentences, which then fail verification. So document answers ignore the profile (tested: a saved
preference never reaches any document prompt).

**What may be saved.** The values are checked by `clean_value`:
- Style and difficulty must be valid values.
- Values are limited to 200 characters, with at most 20 per list kind.
- The personal-data screen (`looks_sensitive`) refuses email addresses, numbers of 9 or more digits
  (phone, card, ID), and `password:` / `api key =` patterns.

This is a guard rail against accidents, not a classifier: it can't recognise every kind of personal
data. The UI says to save learning preferences only.

## 6. LangGraph and the sequential fallback

The `/ask` graph gains two nodes and two conditional routes, both *only taken in a conversation*:

```
prepare ─┬─► load_memory ─► classify …                     (conversation)
         └─► classify …                                    (no conversation: the Stage 3 graph)
… respond ─┬─► save_turn ─► END                            (conversation)
           └─► END
… abstain ─┬─► save_turn ─► END
           └─► END
```

- **`load_memory`** reads the conversation's recent turns into `state.history` (replacing the
  request's empty history) and records `memory_turns`.
- **`save_turn`** stores the turn, abstentions included, and adds `conversation` to the response.

Opening the conversation (owner, kind, document, expiry) happens in the route **before** the graph.
That way an invalid conversation is an HTTP error before any work starts, and the graph only sees
a conversation that is valid.

The recursion limit counts the two nodes only when they can run: it stays **12** without a
conversation (unchanged from Stage 2, so a runaway loop still costs at most 4 LLM calls) and is
**14** with one. A first version added the two nodes unconditionally. The existing test "the
recursion limit bounds LLM calls" caught that it would have allowed a fifth LLM call. That test was
kept as it was and the limit was fixed instead.

`sequential.py` does the same in the same order: load the history before the rewrite, save the
turn as the last step of `finish`, and report the same `trace.memory` and timings. Equivalence is
tested on the same scripted scenario (rewrite, then a failed verification, retry, supported). Both
orchestrators give the same answer, rewrite, verification, stored turns and number of LLM calls.

The explanation flow is **not** a graph: one LLM call, no loop and no branches worth drawing
(decision M3).

**Failure policy:**

| Fails | Result | Why |
|---|---|---|
| Loading the conversation | 503 `database_unavailable` | Answering without the context the learner is relying on would silently give the wrong answer to "how do they do it?" |
| Saving the turn | The answer is returned, `conversation.saved: false`, warning logged | The answer is valid. Throwing it away would waste 20 s of model time |
| Loading preferences (explanation, quiz) | No personalisation, logged at info | Personalisation is an extra, never a reason to fail |

## 7. MCP

`explain_topic` and `ask_document` gain two optional arguments; `generate_quiz` is unchanged:

| Argument | Meaning |
|---|---|
| `new_conversation: true` | Start a conversation; the result's `conversation.id` continues it |
| `conversation_id` | Continue that conversation (follow-ups as in the web app). For `ask_document`, `document_id` may then be left out: the conversation knows its document |

Both arguments together are rejected (`invalid_request`). Leaving them out gives exactly the
Stage 3 behaviour and output (`conversation: null`).

**MCP conversations have no owner, and MCP never uses learner sessions or preferences.** An MCP
client has no persistent identity Explainify could check. The tool arguments, including a session
token, would sit in the model's context, where they can be logged or leaked. So anyone who holds an
MCP conversation id can continue it, and that is why the id is a random UUID and is never logged
(only a 12-character fingerprint). A conversation started with a web session can't be continued
through MCP (it has an owner), and the reverse is not possible either.

`explain_topic.style` became optional (`null`): "make it simpler" in a conversation must be free
to change the style. Omitted, it is `simple`, as before. The read-only annotation of
`explain_topic` and `ask_document` is now `false`, because they store turns when given a
conversation. They are still non-destructive and closed-world. That one existing test assertion was
updated to the new, accurate annotations.

## 8. Angular

| Piece | What it does |
|---|---|
| `LearnerSession` | The token in `localStorage` (`explainify.session`); conversation ids per tab in `sessionStorage` |
| `sessionInterceptor` | Adds `X-Explainify-Session` to `/api/…` requests only, and only when a token exists |
| `MemoryApi` / `HttpMemoryApi` | The 11 endpoints. Starts a session on first need, and replaces one the server no longer knows (once) |
| `ApiError` | `toUserError` now keeps the backend's error `code` (e.g. `conversation_expired`); still an `Error` with the same message |
| Explanation page | Every explanation is a turn in this tab's conversation. Quick follow-up chips, a follow-up box, the conversation's turns, "New conversation", save buttons (style, "I'm studying this", "I find this hard") when memory is on, otherwise a link to turn it on; "Shaped by your saved preferences" |
| Documents page | One server conversation per document, restored after a reload ("Earlier in this conversation"), "New conversation"; falls back to the page's own history if a conversation can't be started; an expired one is replaced, with a notice |
| `/memory` page | The on/off switch; preferences grouped by kind with add, edit and delete; "Delete all preferences"; "Forget me"; what is stored, for how long, and the no-accounts caveat. Loading, error (with retry), empty and unavailable states |
| Home page | Preselects the saved style, if there is a session with memory on (it never creates a session) |

**Follow-ups and the URL.** The URL still holds the topic and style. A follow-up is sent as typed
(no style). Its answer replaces the URL with the topic and style it resolved to (`replaceUrl`), and
a one-entry cache serves that URL without a second request. The page leaves follow-up mode only
when the inputs actually show the resolved values, not when `navigate()` resolves. The first
version relied on navigation timing and refetched; a spec caught it. The quiz is keyed by the
explanation object, so a cached explanation keeps its quiz instead of generating a new one.

**Backward compatibility.** Every page injects `MemoryApi` as optional. Without a provider (the 55
existing specs, or an offline demo) each page behaves exactly as before Stage 4.

## 9. API and examples

| Method | Path | Body | Result |
|---|---|---|---|
| POST | `/api/memory/session` | — | 201 `{sessionToken, memoryEnabled: false, createdAt}` |
| GET | `/api/memory` | — | `{memoryEnabled, createdAt, preferences[], retention}` |
| PUT | `/api/memory/settings` | `{memoryEnabled}` | as GET |
| DELETE | `/api/memory` | — | 204: the session, its preferences and its conversations |
| POST | `/api/memory/preferences` | `{kind, value}` | 201 the preference (409 `memory_off` while off) |
| PUT | `/api/memory/preferences/{id}` | `{value}` | the preference |
| DELETE | `/api/memory/preferences/{id}` | — | 204 (allowed with memory off) |
| DELETE | `/api/memory/preferences` | — | 204 |
| POST | `/api/conversations` | `{kind: explain}` or `{kind: document, documentId}` | 201 the conversation |
| GET | `/api/conversations/{id}` | — | `{id, kind, documentId, createdAt, lastActiveAt, expiresAt, turns[]}` |
| DELETE | `/api/conversations/{id}` | — | 204 |

All `/api/memory` endpoints need the `X-Explainify-Session` header. Conversation endpoints use it
when present: a conversation belongs to the session that created it, or to no one.

New fields: `ExplainRequest.conversationId`; `Explanation.conversation`, `.followUp`,
`.personalised`; `AskRequest.conversationId`; `AskResponse.conversation`; `AnswerTrace.memory`.

New errors (same `{error: {code, message}}` body):

| Status | Code | When |
|---|---|---|
| 404 | `session_not_found` | No header, or a token the server doesn't know (expired, forgotten) |
| 404 | `conversation_not_found` | Unknown, deleted, or **someone else's** conversation (deliberately the same answer) |
| 410 | `conversation_expired` | Past its retention: deleted now; start a new one |
| 409 | `conversation_mismatch` | Wrong kind, or another document's conversation |
| 409 | `memory_off` | Saving or changing a preference while the session's memory is off |
| 409 | `memory_disabled` | `EXPLAINIFY_MEMORY_ENABLED=false` on the server |
| 422 | `nothing_to_follow_up` | A follow-up with nothing before it |
| 422 | `invalid_preference` | Unknown style/difficulty, too long, too many, or looks like personal data |
| 404 | `preference_not_found` | Unknown id, or another session's |

**Example: an explanation conversation.**

```http
POST /api/memory/session                           → 201 {"sessionToken": "q3J…", "memoryEnabled": false, …}
PUT  /api/memory/settings   {"memoryEnabled": true}     (X-Explainify-Session: q3J…)
POST /api/memory/preferences {"kind": "learning_preference", "value": "examples from cooking"}
POST /api/conversations      {"kind": "explain"}   → 201 {"id": "7b1e…", "turns": [], "expiresAt": …}

POST /api/explain {"topic": "Photosynthesis", "style": "technical", "conversationId": "7b1e…"}
  → {"topic": "Photosynthesis", "style": "technical", …, "personalised": true,
     "conversation": {"id": "7b1e…", "turns": 1, "saved": true},
     "followUp": {"original": "Photosynthesis", "intent": null, "basedOn": []}}

POST /api/explain {"topic": "Make it simpler", "conversationId": "7b1e…"}
  → {"topic": "Photosynthesis", "style": "simple", …,
     "conversation": {"id": "7b1e…", "turns": 2, "saved": true},
     "followUp": {"original": "Make it simpler", "intent": "simpler", "basedOn": ["Photosynthesis"]}}
```

**Example: a document conversation.**

```http
POST /api/conversations {"kind": "document", "documentId": 1}   → {"id": "c40a…", …}
POST /api/documents/1/ask {"question": "Why do bacteria survive antibiotics?", "conversationId": "c40a…"}
  → {"answer": "A few bacteria may carry random mutations … [1]", "rewrittenQuestion": null,
     "conversation": {"id": "c40a…", "turns": 1, "saved": true}, …}
POST /api/documents/1/ask {"question": "How quickly can that happen?", "conversationId": "c40a…", "diagnostics": true}
  → {"question": "How quickly can that happen?", "rewrittenQuestion": "How quickly can the drug stop working?",
     "trace": {"memory": {"turnsLoaded": 1, "saved": true}, "timingsMs": {"memory_load": 0.7, "memory_save": 1.4, …}, …}, …}
```

## 10. Privacy and security

| Question | Answer |
|---|---|
| What is stored? | Session: a SHA-256 hash of the token, on/off, two timestamps. Preferences: kind + value the learner saved. Conversation turns: the question as typed, what it was understood as, the style, the answer shown (for explanations: the summary and the example). No names, emails, IPs, browser data or document text |
| Where? | The local PostgreSQL database (`EXPLAINIFY_DATABASE_URL`), on the machine that runs Explainify. Nothing leaves it |
| For how long? | Conversations: 24 h after last use, at most 20 turns. Sessions and preferences: until deleted, or 90 days unused |
| How to clear it? | `/memory` page: delete one preference, "Delete all preferences", "Forget me" (session + preferences + conversations). "New conversation" deletes a conversation. API: the DELETE endpoints above |
| Memory turned off? | Saved preferences are kept but not used, and nothing new can be saved; deleting still works. Conversations still work (they are short-term and needed for follow-ups). Server-wide `EXPLAINIFY_MEMORY_ENABLED=false`: no sessions or conversations at all; everything else works as before |
| Logs? | Never the text of questions, topics, answers or preferences. Conversation ids appear only as 12-character fingerprints, **also in uvicorn's access log**: a filter rewrites ids in request paths (found in the live check, then fixed and verified). Session tokens never appear: they travel in a header, not the URL |

**Security limits without authentication. Read this before exposing Explainify on a network.**

- The session token is a bearer secret, not an identity. Whoever has it (someone using the same
  browser profile, malware, a copy of localStorage) has that memory. It is not tied to a person,
  device or IP.
- A database dump doesn't reveal tokens: only their hashes are stored. A random 256-bit token
  can't be guessed, so a plain hash is enough (no salt or slow hash needed, unlike passwords).
- MCP conversations and conversations started without a session have no owner: their id is the
  only key. The ids are random UUIDs and are not logged.
- **Memory doesn't change document access.** Documents are still global (decision D6): any client
  can ask about any document, with or without memory. A conversation adds a restriction (one
  document per conversation); it never grants access to anything.
- Saved values and stored examples enter prompts only fenced and labelled as data. They can still
  influence an explanation's emphasis, which is the point; the system prompt's rules still apply.
  Document answers never see them.
- There is no rate limit on creating sessions. Locally that doesn't matter. On a network, someone
  could fill the table until the 90-day sweep. Stage 7 (security) should revisit this together with
  real authentication.

## 11. Results

Every number below comes from a command in this section, run on the Apple M4 (16 GB) described in
the audit, with PostgreSQL 16 + pgvector in Docker and llama3.1 8B in Ollama.

### Tests

| Suite | Result |
|---|---|
| Backend `pytest -m "not live"` | **613 passed** (498 before this stage + 115 new: `test_memory_unit.py` 60, `test_memory_api.py` 33, `test_memory_orchestrators.py` 14, `test_memory_mcp.py` 8) |
| Backend `pytest -m live` (real Ollama + models) | **6 passed** (174.5 s) |
| Frontend `npm test -- --watch=false` | **76 passed** (55 before + 21 new) |
| Frontend `npm run build` | OK. New lazy chunk `memory-page` 11.8 kB (3.6 kB transferred) |

Two existing tests were changed, both to state the new, intended behaviour, and neither was
removed:
- the MCP schema test now expects `style` to be optional and the new annotations;
- the recursion-limit test checks both limits, 12 without a conversation and 14 with one.

### Overhead (`python -m experiments.08_memory_overhead --n 200`)

Raw output: [backend/evaluation/results/phase5-stage4-memory-overhead.txt](../backend/evaluation/results/phase5-stage4-memory-overhead.txt)
and `.json`.

Each memory operation on PostgreSQL (n = 200 each, ms):

| Operation | p50 | p95 | max |
|---|---|---|---|
| create_session (insert) | 0.58 | 0.77 | 0.97 |
| require_session (touch + read) | 0.56 | 0.67 | 0.91 |
| profile (5 preferences) | 0.58 | 0.65 | 0.93 |
| start_conversation (insert) | 0.54 | 0.68 | 1.11 |
| open_conversation (read + checks) | 0.56 | 0.64 | 2.00 |
| recent_turns (3 of 20) | 0.56 | 0.63 | 0.74 |
| save_turn (insert + trim to 20) | 1.01 | 1.25 | 1.53 |

Whole `/ask` pipeline with instant fakes for the models (as in experiment 06), real memory
calls, interleaved, n = 200 (ms):

| Orchestrator | Without conversation p50 | With p50 | Added p50 | Of which load / save p50 |
|---|---|---|---|---|
| graph | 3.90 | 6.48 | **+2.57** | 0.66 / 1.50 |
| sequential | 1.02 | 2.88 | **+1.86** | 0.59 / 1.24 |

A real answer takes 10–30 s of model time, so memory adds about 0.01–0.03%. An explanation in a
conversation adds the session, profile, conversation and turns reads plus the save: about 3–4 ms by
the table above. The graph's extra +0.7 ms over sequential is its two extra nodes and routing (the
same per-node cost Stage 2 measured).

### Live walkthrough (`python -m experiments.08_memory_live`, real llama3.1)

Raw output: [backend/evaluation/results/phase5-stage4-memory-live.txt](../backend/evaluation/results/phase5-stage4-memory-live.txt).
A real uvicorn server on port 8013, on the evaluation database:

| Step | Result | Time |
|---|---|---|
| "Photosynthesis" (technical) | new topic; `personalised: true` (the "photosynthesis and light" gap matched; "fractions" didn't) | 34.2 s |
| "Make it simpler" | Photosynthesis, technical → simple, intent `simpler` | 21.5 s |
| "Give me another example" | Photosynthesis; a different example (cornfield → garden → farmer) | 22.7 s |
| "Respiration" (simple) | new topic | 21.5 s |
| "Can you compare the two?" | "Photosynthesis compared with Respiration" | 24.4 s |
| "What about the previous concept?" | Photosynthesis | 17.4 s |
| Document: "Why do bacteria survive antibiotics?" | supported, 0 turns loaded | 15.3 s |
| Document: "How quickly can that happen?" | rewritten to "How quickly can the drug stop working?", 1 turn loaded, supported | 10.3 s |
| A second session reads / continues the first's conversation | 404 / 404; its preferences: `[]` | — |
| Delete the document → its conversation; "Forget me" → the explanation conversation | 404 / 404 | — |

The server log contained none of the topics, questions or preference values (checked by search).
The first run found raw conversation ids in uvicorn's access log; after the fix, a re-run showed
only fingerprints.

**What the live run also showed (quality, not plumbing):**
- *"How I like to learn: examples from cooking"* was followed once in six explanations (a baking
  analogy for respiration). llama3.1 8B treats the profile as a weak hint.
- The document follow-up was rewritten to a valid standalone question built from the conversation's
  own words. The answer to it ("The drug stops working over time [1].") was verified but thin.

Neither was tuned: Stage 5's evaluation is the place to measure them properly.

## 12. Decisions

| # | Decision | Why |
|---|---|---|
| M1 | Long-term memory is **explicit and opt-in**: off by default, saved only by the learner's action, never extracted from conversations by an LLM | The stage's rule ("don't auto-store every conversation"), privacy, and a memory a learner can understand and delete. Automatic extraction would also need its own evaluation |
| M2 | Short-term memory is stored on the server (replacing the browser-sent history of D3) | Follow-ups survive a reload and work for MCP clients; the server decides what history is used. The browser `history` field still works when no conversation is used |
| M3 | Explanations stay plain service code; only `/ask` gets graph nodes | One LLM call and no loop: a graph would be an abstraction without a job |
| M4 | Fixed follow-up phrasings resolved in code; the LLM rewriter only for references | Fast, deterministic, testable; the rewriter's guard already exists |
| M5 | Preferences are never used for document answers | Grounding: answers must come from the document and pass verification |
| M6 | MCP conversations have no owner; MCP never sees sessions or preferences | MCP clients have no identity to check, and a token in a model's context can leak |
| M7 | Token = 256 random bits, stored as SHA-256 (the audit said 128 bits) | More margin at no cost; a fast hash is right for a high-entropy random secret |
| M8 | The same 404 for "doesn't exist" and "not yours" | It doesn't confirm that someone else's conversation exists |
| M9 | Loading history fails hard (503); saving fails soft (`saved: false`); preferences fail soft | Answering without the context the learner is relying on could mislead them. A failed save or a missing profile only loses an extra |
| M10 | Tables differ from the audit's plan: no `quiz_attempts` or `learning_topics` tables; `conversations` added | Topics studied and knowledge gaps are *saved preferences* (explicit), not an automatic log. Quiz scores were not requested in this stage. A `conversations` table gives isolation a place to live (owner, kind, document, expiry) |
| M11 | The recursion limit grows only when a conversation is active | The Stage 2 bound on LLM calls stays exactly as it was for every other request |

## 13. Limitations

- **No authentication.** A session is a bearer token in localStorage, not an identity, and
  documents remain shared (see section 10). Not safe to expose on a network as it is.
- **The personal-data screen is a heuristic.** It catches emails, long numbers and password
  patterns, not names, addresses or health details written in words.
- **Follow-ups see 3 turns.** "The previous concept" means the topic before the last one within the
  last 3 turns, and "compare" compares the last two distinct topics. Older topics need to be named.
- **The fixed phrasings are English only**, and others fall through to the rewriter or count as new
  topics.
- **The model follows the profile weakly** (see the live results). Measuring whether personalisation
  helps learners is Stage 5 work (it needs an evaluation, not anecdotes).
- **The conversation panel and the restored document thread show text only.** Earlier answers'
  citations and verification are not stored (by design: less data), so a restored turn can't show
  its sources again.
- **Expiry runs at startup, when sessions or conversations are created, and on access.** There is no
  background job, so data past its retention can sit in the database until one of those happens. It
  is never served.
- **Session creation is not rate-limited** (see section 10).
- **Tests use a fake LLM**, except the live suite and the live walkthrough; the overhead experiment
  uses fakes for every model on purpose (to isolate the memory cost).
