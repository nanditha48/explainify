"""Unit: surface normalisation for verification (no model). Equivalent forms must meet; different
values, currencies and units must stay apart."""

import pytest

from app.services.answering.normalise import normalise_surface as n


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("A fare costs £2.40.", "A fare costs 2.40 pounds."),
        ("It costs £3.10 pounds", "It costs 3.10 pounds"),  # symbol and word: not doubled
        ("2.40 GBP", "2.40 pounds"),
        ("GBP 2.40", "2.40 pounds"),
        ("£ 7.50", "7.50 pounds"),
        ("$45", "45 dollars"),
        ("USD 480", "480 dollars"),
        ("€4.80", "4.80 euros"),
        ("7.20 EUR", "7.20 euros"),
        ("60p", "60 pence"),
        ("5km", "5 kilometres"),
        ("5 km", "5 kilometres"),
        ("5 kilometers", "5 kilometres"),
        ("33 m", "33 metres"),
        ("750 ml", "750 millilitres"),
        ("45 min", "45 minutes"),
        ("72 hrs", "72 hours"),
        ("24 km/h", "24 kilometres per hour"),
        ("8%", "8 percent"),
        ("8 per cent", "8 percent"),
        ("28°C", "28 degrees Celsius"),
        ("37 °C", "37 degrees Celsius"),
        ("09:00–20:00", "09:00 to 20:00"),
        ("2-3 hours", "2 to 3 hours"),
        ("$10,063", "10,063 dollars"),
        ("£1,250.50", "1,250.50 pounds"),
    ],
)
def test_equivalent_forms_meet(a, b):
    assert n(a) == n(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("£2.40", "2.40 dollars"),  # a different currency is a different claim
        ("€4.80", "4.80 pounds"),
        ("£2.40", "£2.41"),
        ("5 km", "5 miles"),  # no unit conversion
        ("5 km", "5 m"),
        ("750 ml", "750 litres"),
        ("45 minutes", "45 hours"),
        ("28°C", "28 degrees Fahrenheit"),
        ("09:00–20:00", "10:00–16:00"),
        ("-5 degrees C", "5 degrees C"),  # the sign survives
        ("2 to 5", "5 to 2"),  # range order survives
    ],
)
def test_different_values_stay_different(a, b):
    assert n(a) != n(b)


@pytest.mark.parametrize(
    "text",
    [
        "Error E-271 means the DNS server did not answer.",  # codes are not ranges
        "Released on 2024-05-01.",  # dates are not ranges
        "Call 0300 555 0142.",
        "Firmware version 4.2.1 added WPA3.",
        "Go to 192.168.50.1.",
        "A £5m budget and a £2bn fund.",  # million / billion, not metres
        "A 5G network.",  # not grams
        "Prices rose in the 1990s.",  # not seconds
        "Open until 5 p.m.",  # not pence
        "Wi-Fi 6E on 5 GHz.",
        "Pick 1, 6 or 11.",
        "From 1 May – 31 August.",  # a dash between words is left alone
    ],
)
def test_leaves_other_text_alone(text):
    assert n(text) == text


def test_signs_decimals_and_numbers_are_preserved():
    assert n("It fell to -5 °C, then 0.5 °C.") == "It fell to -5 degrees Celsius, then 0.5 degrees Celsius."
    assert n("Costs £0.25 per day, up to £5.") == "Costs 0.25 pounds per day, up to 5 pounds."


def test_thousands_separators_are_kept():
    # Rewriting "10,063" as "10063" lowered NLI entailment on a correct validation claim (0.92 → 0.70).
    assert n("1,000 grows to about 10,063.") == "1,000 grows to about 10,063."
    assert n("$10,063") == "10,063 dollars" and n("2,500 km") == "2,500 kilometres"


def test_empty_text():
    assert n("") == ""


@pytest.mark.parametrize(
    ("claim", "mismatch"),
    [
        ("covers 42 miles", ["42 miles"]),
        ("24 mph", ["24 miles per hour"]),
        ("750 litres", ["750 litres"]),
        ("$0.25 a day", ["0.25 dollars"]),
        ("older than 72 minutes", ["72 minutes"]),
        ("covers 42 km", []),  # same unit, other spelling
        ("£0.25 a day", []),
        ("72 hrs", []),
        ("32 rules", []),  # the evidence states it bare: not a unit question
        ("5 pounds", []),  # not in the evidence at all: the exact-number check's job
    ],
)
def test_mismatched_quantities(claim, mismatch):
    from app.services.answering.normalise import mismatched_quantities

    evidence = ("The ride covers 42 kilometres at 24 kilometres per hour with 750 millilitres of water. "
                "A late book costs 0.25 pounds. Discard samples older than 72 hours. Up to 32 rules.")
    assert mismatched_quantities(claim, evidence) == mismatch
