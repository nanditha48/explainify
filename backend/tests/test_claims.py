"""Unit: answer → claims, citations, and the exact number/code checks (no model involved)."""

import pytest

from app.services.answering.claims import (
    cited_numbers,
    codes_in,
    fabricated_codes,
    rebuild,
    split_claims,
    strip_citations,
)


def test_sentences_become_claims_with_their_citations():
    claims = split_claims("Black holes trap light [1]. Plates cause earthquakes [2][3].")
    assert [(c.text, c.citations) for c in claims] == [
        ("Black holes trap light.", [1]),
        ("Plates cause earthquakes.", [2, 3]),
    ]


def test_comma_separated_citations_and_cited_numbers():
    assert split_claims("Both are true [1, 3].")[0].citations == [1, 3]
    assert cited_numbers("A [1]. B [2][4]. C [1; 5].") == {1, 2, 4, 5}


def test_a_citation_stranded_after_the_full_stop_belongs_to_the_sentence_before():
    claims = split_claims("Hold the button for twelve seconds. [2] Then release it [3].")
    assert [(c.text, c.citations) for c in claims] == [
        ("Hold the button for twelve seconds.", [2]),
        ("Then release it.", [3]),
    ]


def test_abbreviations_decimals_and_addresses_do_not_split_sentences():
    claims = split_claims("Use a channel, e.g. channel 36, on firmware 4.2.1 at 192.168.50.1 [1].")
    assert len(claims) == 1


def test_list_items_are_separate_claims_on_separate_lines():
    claims = split_claims("To fix it:\n1. Unplug the cable [1].\n- Wait ninety seconds [1].")
    assert [c.text for c in claims] == ["To fix it:", "Unplug the cable.", "Wait ninety seconds."]
    assert [c.line for c in claims] == [0, 1, 2]


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        ("According to the document, E-271 means DNS failed [1].", "E-271 means DNS failed."),
        ("The document states that plants make sugar [1].", "Plants make sugar."),
        ("The manual explains the router restarts [2].", "The router restarts."),
    ],
)
def test_lead_ins_are_removed_before_checking(answer, text):
    assert split_claims(answer)[0].text == text


def test_introductions_and_fragments_are_skipped_not_judged():
    claims = split_claims("Here are the steps: [1]\nYes.")
    assert [c.skip_reason for c in claims] == ["introduction", "too_short"]


def test_rebuild_keeps_lines_and_citations():
    claims = split_claims("A one two [1]. B three four [2].\nC five six [3].")
    assert rebuild([claims[0], claims[2]]) == "A one two [1].\nC five six [3]."


def test_strip_citations_tidies_spacing():
    assert strip_citations("It works [1] .") == "It works."


# --- Numbers and codes -------------------------------------------------------------------------


def test_codes_are_normalised_and_number_words_become_digits():
    found = codes_in("Error E-271 on firmware 4.2.1: hold twelve seconds, set lan.dhcp.pool_end.")
    assert {"e271", "4.2.1", "12", "lan.dhcp.pool_end"} <= found


@pytest.mark.parametrize(
    ("claim", "evidence", "missing"),
    [
        ("Hold it for 12 seconds.", "hold it for twelve seconds", []),  # number word in the source
        ("Use the 5GHz band.", "use the 5 GHz band", []),  # spacing differs
        ("Error E271 means DNS.", "Error E-271 means DNS.", []),  # hyphen differs
        ("Error E-217 means DNS.", "Error E-271 means DNS.", ["e217"]),  # swapped digits
        ("It supports Wi-Fi 7.", "It supports Wi-Fi 6.", ["7"]),  # a number the source never says
        ("Set lan.dhcp.pool_end to 250.", "raise lan.dhcp.pool_end to 250", []),
        ("Set dns.fallback.", "set lan.dhcp.pool_end", ["dns.fallback"]),  # invented identifier
        ("See page 4 and source 2 for this [1].", "nothing numeric here", []),  # locations, not facts
        ("It takes twelve seconds.", "It takes five seconds.", []),  # words aren't checked (NLI's job)
    ],
)
def test_fabricated_codes(claim, evidence, missing):
    assert fabricated_codes(claim, evidence) == missing
