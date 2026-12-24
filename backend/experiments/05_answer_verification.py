"""
Experiment 05: why answers need a VERIFIER, and why relevance is not support.

    python -m experiments.05_answer_verification

Part 1  Relevance ≠ support. The reranker (Phase 4) scores how relevant a passage is to a
        question; the NLI model scores whether the passage STATES a claim. For a near-miss question
        the passage is relevant, yet the answer built from it isn't supported.
Part 2  Long premises dilute entailment. The same true claim against one paragraph, the whole
        chunk, and the best 3-sentence window.
Part 3  What the exact checks add: numbers and codes the NLI model might wave through.
Everything printed is computed here; nothing is hard-coded.
"""

import time

from app.core.config import Settings
from app.services.answering.claims import fabricated_codes
from app.services.answering.verifier import AnswerVerifier, NliModel
from app.services.retrieval.reranker import CrossEncoderReranker

RESET = ("Getting started. The FR-200 is a dual-band home router with four gigabit LAN ports. "
         "Admin console. Open a browser and go to 192.168.50.1. "
         "Factory reset. To return every setting to the state it left the factory in, hold the recessed "
         "RESET button on the back for twelve seconds with a paperclip until the STATUS light blinks amber, "
         "then release it. All Wi-Fi names, passwords and rules are erased.")
ERRORS = ("Error E-217. Error E-217 means the DHCP address pool is exhausted, so new devices cannot get an IP "
          "address. Error E-271. Error E-271 means the upstream DNS server did not answer in time, so "
          "websites fail to load even though the connection is up. To fix it, set a fallback resolver with "
          "dns.fallback, for example 9.9.9.9.")


def main() -> None:
    s = Settings()
    reranker = CrossEncoderReranker(s.reranker_model)
    nli = NliModel(s.verifier_model)
    reranker.load()
    nli.load()

    print("Part 1: relevance (reranker logit) vs support (NLI entailment probability)\n")
    rows = [
        ("How do I reset my router?", "Hold the RESET button for twelve seconds with a paperclip."),
        ("How do I reset my iPhone?", "To reset your iPhone, hold the RESET button for twelve seconds."),
        ("Does the FR-200 support Wi-Fi 7?", "The FR-200 does not support Wi-Fi 7."),
        ("What does E-271 mean?", "Error E-217 means the upstream DNS server did not answer in time."),
    ]
    print(f"{'question':36} {'relevance':>9} {'entail':>7} {'contra':>7}  claim")
    for question, claim in rows:
        relevance = float(reranker.score(question, [RESET if "reset" in question.lower() else ERRORS])[0])
        premise = RESET if "reset" in question.lower() else ERRORS
        e, _, c = nli.probabilities([(premise, claim)])[0]
        print(f"{question:36} {relevance:9.2f} {e:7.2f} {c:7.2f}  {claim}")
    print("\nThe passage is highly relevant to every question; only the NLI column tells the supported\n"
          "claim apart from the subject swap, the absence claim and the swapped code.\n")

    print("Part 2: one true claim, three premises\n")
    claim = "Error E-271 means the upstream DNS server did not answer in time."
    paragraph = ERRORS[ERRORS.index("Error E-271. "):]
    v = AnswerVerifier(nli, entailment_threshold=2, contradiction_threshold=2, premise_window=3, title_prefix=False)
    windows = v.premises(ERRORS)
    window_scores = nli.probabilities([(w, claim) for w in windows])[:, 0]
    for label, premise in [("its own paragraph", paragraph), ("the whole chunk (4 facts)", ERRORS)]:
        print(f"  {label:28} entailment {nli.probabilities([(premise, claim)])[0][0]:.2f}")
    print(f"  {'best of ' + str(len(windows)) + ' 3-sentence windows':28} entailment {window_scores.max():.2f}")

    print("\nPart 3: exact checks on numbers and codes\n")
    for claim in ["Hold the RESET button for 12 seconds.", "Hold the RESET button for 5 seconds.",
                  "The router supports Wi-Fi 7.", "Set dns.fallback to 9.9.9.9."]:
        evidence = RESET if "RESET" in claim or "Wi-Fi" in claim else ERRORS
        print(f"  {claim:42} not in evidence: {fabricated_codes(claim, evidence) or '-'}")

    print("\nCost: verification runs one NLI pass per (claim, window) pair.")
    pairs = [(w, claim) for w in windows] * 4
    start = time.perf_counter()
    nli.probabilities(pairs)
    print(f"  {len(pairs)} pairs in {(time.perf_counter() - start) * 1000:.0f} ms on {s.verifier_device}")


if __name__ == "__main__":
    main()
