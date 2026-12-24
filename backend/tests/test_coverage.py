"""Unit: does the document mention what the question names? (no model involved)"""

import pytest

from app.services.answering.coverage import DocumentTerms, check_coverage, specific_terms

ROUTER = DocumentTerms.build([
    "Fernhill FR-200 Router Handbook",
    "Error E-271 means the upstream DNS server did not answer. Firmware 4.2.1 added WPA3 on Wi-Fi 6. "
    "Factory reset: hold the RESET button. Set lan.dhcp.pool_end. Press the WPS-M button. Satellites.",
])


@pytest.mark.parametrize(
    ("question", "terms"),
    [
        ("How do I reset my iPhone?", ["iPhone"]),
        ("Does the FR-200 support Wi-Fi 7 on the 6 GHz band?", ["FR-200", "Wi-Fi 7", "GHz"]),
        ("What does error E-999 mean?", ["E-999"]),
        ("What does lan.dhcp.pool_end change?", ["lan.dhcp.pool_end"]),
        ("What is Sagittarius A*?", ["Sagittarius", "A*"]),
        ("Websites won't open, what now?", []),  # capital only because it starts the sentence
        ("How does an injection prepare an illness I've never had?", []),  # "I've" is not a name
        ("What does chapter 3 say? And Section 2?", []),  # structure words, not named things
        ("Is the password at least 8 characters?", []),  # plain numbers aren't checked
    ],
)
def test_specific_terms(question, terms):
    assert specific_terms(question) == terms


@pytest.mark.parametrize(
    ("question", "missing"),
    [
        ("How do I reset my iPhone?", ["iPhone"]),
        ("What does error E-999 mean?", ["E-999"]),
        ("Does the FR-200 support Wi-Fi 7?", ["Wi-Fi 7"]),  # Wi-Fi 6 is mentioned, 7 isn't
        ("What does error E-271 mean?", []),
        ("What does e271 mean?", []),  # case and hyphens ignored
        ("Does the FR-200 support Wi-Fi 6?", []),
        ("What is the WPS-M button for?", []),
        ("How many Satellites can I add?", []),  # stemmed: "Satellites" ↔ "satellites"
        ("What does lan.dhcp.pool_end change?", []),
        ("Which firmware added WPA3?", []),
        ("What is the monthly price of the subscription?", []),  # nothing specific: not this check's job
    ],
)
def test_check_coverage(question, missing):
    assert check_coverage(question, ROUTER).missing == missing


def test_the_title_counts_as_document_text():
    assert check_coverage("Who makes the Fernhill router?", ROUTER).missing == []
