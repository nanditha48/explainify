# Part 2 — Milestone 4 close-out notes

Milestone 4 (Interactive Request Journeys) was committed as `238b9ee`. This note records what the
approved specification (`docs/part2-redesign-spec.md`) describes for the journey experience but M4
does not yet deliver, and where each item will be done. None of these items changes production
behaviour or the tracing privacy guarantees: recording stays opt-in and off by default, and nothing
here sends a request or switches recording on without a click.

## 1. "Watch a recorded example" — deferred, remaining requirement

**Spec:** §2.2 and Journey A (§3, step 2) give the recording-off panel a second action, "Watch a
recorded example of this kind of request", with the *Recorded run* provenance badge (§7).

**Status in M4:** not built. The recording-off panel offers only the switch and "Switch recording on
and ask again". It does not mention recorded examples, so it promises nothing it lacks.

**Why it was deferred:** §7 defines a recorded run as a real run captured earlier with real
models, committed together with its date, commit, models and machine notes, and run "on the
sample document with synthetic questions only, never personal data". The sample document arrives
in M7, and no capture script or committed recordings exist yet. Building the button before then
would have meant either a button with nothing behind it, or recordings of non-sample data.

This deferral was my call during implementation. It should have been flagged when the work
started, not only in the completion report.

**Remaining requirement (proposed placement):**

| Part | Milestone | Notes |
|---|---|---|
| Capture script: real Ollama, the sample document, synthetic questions and topics; writes sanitised traces with date, commit, model names and machine notes; all or nothing | **M7** | Same sanitisation as live traces. Committed files only; never captured from a user's requests |
| Recorded traces committed for: explanation, quiz, document answer (supported), document answer (retry), document answer (abstain) | **M7** | Real runs only; no edited timings |
| "Watch a recorded example" in the recording-off panel, playing a committed trace on the same canvas with the *Recorded run* badge and its date, commit and model | **M9** | The Scenarios UI already plays committed traces on the canvas. It makes no request and does not enable recording |

## 2. Browser render timing — not implemented; limitation and proposal

**Spec:** §3 Journey A lists the browser stations as "submit, request sent, response received,
rendered". §6.3 says "the page marks when the result rendered", and the data shape has
`renderedAtMs: number | null`.

**Status in M4:** only send and receive are measured (`performance.now()` in the trace
interceptor, kept in this tab, never sent to the server). The journey shows "Your browser sends the
request" and "The answer arrives", plus one figure: browser round trip minus server trace
duration, labelled as not split into before and after. No "rendered" station is drawn and no
render time is shown, so nothing on screen claims a render time.

**Is accurate render timing feasible?** Partly. What can be measured honestly:

- *Angular finished updating the page* (`afterNextRender` after the result is set). This is exact,
  but it is the moment the DOM was written, not the moment pixels appeared.
- *First paint of the result.* This needs the Element Timing API (`elementtiming` attribute and a
  `PerformanceObserver`), which only Chromium-based browsers support. A double
  `requestAnimationFrame` approximates the next frame, but it is an estimate.

The pitfalls that would make a value misleading:

- If the tab is hidden, animation frames pause and the "render" would include the time the tab was
  in the background.
- A result restored from the page's cache, or re-shown after navigating back, is not the render of
  that response.
- The quiz and follow-ups render separately from the explanation.
- Content inside `@defer` blocks or behind a skeleton renders later than the response.

**Proposed approach** (needs your approval; best placed in M12 polish, or a small follow-up before M5):

1. Add `TraceRegistry.markRendered(body)`. The page that shows a traced response calls it once from
   `afterNextRender` when that exact response object first appears.
2. Discard the value if the tab was hidden at any point between response and render
   (`visibilitychange`), and for cached or restored results.
3. Draw a station "Page updated", labelled *"Angular finished updating the page; not the moment
   pixels appeared."* Where Element Timing is available, use its `renderTime` and label it "Painted"
   instead.
4. Store it only in this tab, like `browserMs`, and never send it to the server. When there is no
   valid value, draw no station.
5. Tests: a hidden tab gives no value; a cached result gives no value; and the label matches the
   kind of measurement.

## 3. Duplicate entry points — assessment

There are two entry points today:

- **`TraceLink`** (M3): "See how this was made", "See how this quiz was made" and "See what went
  wrong". It links to `/under-the-hood?trace=…`, which now redirects to the journey page.
- **"What happened behind the scenes?"** (M4): an inline panel. Once opened, it links to the same
  page ("Open the full journey →").

**Assessment:**

- **Success views** (explanation, quiz, document answer): the links are redundant. Both lead to the
  same page, and the panel is the richer entry point (inline replay, recording-off explanation, "ask
  again"). Two entry points side by side make it unclear which one to use.
- **Error views** ("See what went wrong"): `TraceLink` is the *only* entry point. The panel is shown
  only with a successful result. These links must stay.

**Recommendation:** consolidate the success views. Remove `TraceLink` from the three success
spots and let the panel's toggle, with its "recorded" pill, be the single entry point. Keep
`TraceLink` for errors, and point it straight at `/under-the-hood/journey`; the redirect stays for
old bookmarks.

This changes visible UI and three M3 test assertions (explanation and documents page specs). It does
not touch tracing, session binding or sanitisation. Not done yet; it waits for your decision.

## 4. Test added while closing M4

The M4 row in §11 asks for a unit test that unknown spans are shown as-is. M4 handled them (an
"Other step" station under the real span name) but had no test. `journey.spec.ts` now has one. It is
a test only; no production code changed.
