"""
Follow-up chains for evaluating query rewriting (Phase 5, Stage 1). DEVELOPMENT data: written by
the same author as the rewriter, over the two Phase 4 evaluation documents. The independent test
set (user-provided documents, locked before tuning) is separate.

Each chain: an earlier question and a fixed earlier answer (fixed, so runs are comparable), then a
follow-up, the evidence phrase(s) the follow-up needs, and whether a rewrite SHOULD be attempted.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FollowUp:
    document: str
    question: str
    answer: str
    follow_up: str
    evidence: tuple[str, ...]
    should_rewrite: bool = True


CHAINS = [
    FollowUp("router", "What does error E-271 mean?",
             "Error E-271 means the upstream DNS server did not answer in time, so websites fail to load [1].",
             "How do I fix it?", ("fallback resolver with dns.fallback",)),
    FollowUp("router", "What is the guest network?", "The guest network gives visitors internet access only [1].",
             "Can those devices see my printer?", ("guest devices cannot see or reach",)),
    FollowUp("router", "How do I add mesh satellites?",
             "Press the WPS-M button on the router and then on the satellite within two minutes [1].",
             "How many can I add?", ("up to three FR-200S satellites",)),
    FollowUp("router", "What does eco mode do?",
             "Eco mode dims the front lights to ten percent and lowers the Wi-Fi transmit power [1].",
             "How do I turn it on?", ("system.eco_mode=on",)),
    FollowUp("router", "What does error E-512 mean?",
             "The 5 GHz radio detected weather radar on a DFS channel and must leave it [1].",
             "What about E-521?", ("heavy interference on the 2.4 GHz band",)),
    FollowUp("router", "How do firmware updates work?",
             "The router checks for updates every night and installs them between 03:00 and 04:00 [1].",
             "Can I change that window?", ("system.update_window",)),
    FollowUp("science", "What is compound interest?",
             "Each year's interest is added to the balance, so you earn interest on the interest [1].",
             "How long until it doubles my money?", ("rule of 72",)),
    FollowUp("science", "How do vaccines work?",
             "A vaccine trains the immune system to recognise a germ without causing the disease [1].",
             "Why does that protect other people?", ("herd immunity",)),
    FollowUp("science", "What is a black hole?",
             "A black hole forms when a very massive star runs out of fuel and its core collapses [1].",
             "How do astronomers find them?", ("astronomers detect them",)),
    FollowUp("science", "What causes earthquakes?",
             "When stress exceeds the strength of the rock, the fault slips suddenly [1].",
             "Where do they mostly happen?", ("along plate boundaries",)),
    # Controls: self-contained follow-ups that should NOT be rewritten.
    FollowUp("router", "What does error E-271 mean?",
             "Error E-271 means the upstream DNS server did not answer in time [1].",
             "What does error E-310 mean?", ("thermal throttling",), should_rewrite=False),
    FollowUp("science", "What is compound interest?",
             "Each year's interest is added to the balance [1].",
             "Why do bacteria become resistant to antibiotics?", ("resistant survivors multiply",),
             should_rewrite=False),
]
