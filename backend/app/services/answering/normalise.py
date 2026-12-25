"""
Deterministic surface normalisation for verification: equivalent ways of WRITING the same value
become one canonical form, on both sides of the NLI pair (premise and claim), before the model
compares them.

Why: NLI models judge surface form, not only meaning. Measured in Stage 5: the guide says
"2.40 pounds", llama3.1 writes "£2.40", and both NLI models scored the correct claim as a
CONTRADICTION. Writing the amount out the document's way made 27 of 30 such rejected claims
supported (docs/phase5-stage5-evaluation-observability.md).

    "£2.40"  "2.40 GBP"  "GBP 2.40"  "2.40 pounds"      → "2.40 pounds"
    "5km"  "5 km"  "5 kilometers"  "5 kilometre"         → "5 kilometres"
    "06:30–09:30"  "06:30 - 09:30"                        → "06:30 to 09:30"
    "8%"  "8 per cent"                                    → "8 percent"

What it deliberately does NOT do:
  * convert between units or currencies: "5 miles" stays miles, "$5" becomes "5 dollars", never
    "pounds"; a different unit is a different claim;
  * touch numbers themselves: values, decimals, signs ("-5") and the order of a range are kept;
  * guess at ambiguous abbreviations: "5m" after a currency means million and is left alone, a bare
    "s" ("the 1990s") is not "seconds", "5G" is a network, not grams;
  * fuzzy-match or drop anything. Every rule is a fixed alias table entry or a fixed pattern.

The exact-number check (claims.fabricated_codes) still runs on the text as written; this only
changes what the NLI model sees.
"""

import re

# An amount: "2.40", "750", or with thousands separators, which are KEPT ("10,063"): measured on
# validation drafts, rewriting "10,063" as "10063" lowered the NLI model's entailment for a correct
# claim from 0.92 to 0.70, so separators are left as written.
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"

# Currencies: symbol or ISO code before/after the amount → "<amount> <name>". An amount already
# followed by its word ("£3.10 pounds", as llama3.1 sometimes writes) is not doubled.
_CURRENCIES = (
    ("£", "GBP", "pounds", r"pounds?|quid"),
    ("$", "USD", "dollars", r"dollars?"),
    ("€", "EUR", "euros", r"euros?"),
)
_PENCE = re.compile(rf"(?<![\w.])({_NUM})\s?p\b(?!\.\w)")  # "60p" → "60 pence" (not "5 p.m.")

# Units after a number: alias → canonical (plural, British spelling, as most documents here use).
_UNIT_ALIASES: dict[str, tuple[str, ...]] = {
    "kilometres": ("km", "kms", "kilometre", "kilometres", "kilometer", "kilometers"),
    "metres": ("m", "metre", "metres", "meter", "meters"),
    "centimetres": ("cm", "centimetre", "centimetres", "centimeter", "centimeters"),
    "millimetres": ("mm", "millimetre", "millimetres", "millimeter", "millimeters"),
    "miles": ("mi", "mile", "miles"),
    "kilograms": ("kg", "kgs", "kilogram", "kilograms"),
    "grams": ("g", "gram", "grams"),
    "litres": ("l", "litre", "litres", "liter", "liters"),
    "millilitres": ("ml", "millilitre", "millilitres", "milliliter", "milliliters"),
    "minutes": ("min", "mins", "minute", "minutes"),
    "hours": ("h", "hr", "hrs", "hour", "hours"),
    "seconds": ("sec", "secs", "second", "seconds"),
    "kilometres per hour": ("km/h", "kmh", "kph"),
    "miles per hour": ("mph",),
    "percent": ("%", "per cent", "percent"),
    "degrees Celsius": ("°C", "ºC", "degrees C", "degrees Celsius"),
}
_UNITS = {alias.lower(): canonical for canonical, aliases in _UNIT_ALIASES.items() for alias in aliases}
# Single-letter aliases count only in lower case: "5 m" is metres, but "5 M" and "5G" are not
# units here (million, a network); "°C" is matched as written.
_CASE_SENSITIVE = {"m", "g", "l", "h"}
# Longest first, so "km/h" wins over "km" and "degrees Celsius" over "degrees C".
_UNIT_RE = re.compile(
    rf"(?<![\w.,£$€])({_NUM})\s?("
    + "|".join(re.escape(a) for a in sorted(_UNITS, key=len, reverse=True))
    + r")(?![\w/])",
    re.IGNORECASE,
)
# A range between two numbers (or times): "2–5", "2 - 5", "06:30—09:30" → "2 to 5". Not a code
# (E-271), a date (2024-05-01) or a phone number: both ends must be free of letters and further dashes.
_TIME_OR_NUM = r"\d+(?:[.:]\d+)?"
_RANGE = re.compile(rf"(?<![\w\-–—.:])({_TIME_OR_NUM})\s*[–—-]\s*({_TIME_OR_NUM})(?![\w\-–—]|[.:]\d)")


def _currency(text: str) -> str:
    for symbol, code, word, word_re in _CURRENCIES:
        tail = rf"(?:\s?(?:{word_re})\b)?"
        # £2.40 / £ 2.40 (and "£2.40 pounds"); but not "£5m" / "£2bn" (million, billion).
        text = re.sub(rf"{re.escape(symbol)}\s?({_NUM})(?!\d|\.\d|\s?(?:m|bn|k)\b){tail}",
                      rf"\1 {word}", text, flags=re.IGNORECASE)
        # GBP 2.40 / 2.40 GBP
        text = re.sub(rf"\b{code}\s?({_NUM})\b{tail}", rf"\1 {word}", text)
        text = re.sub(rf"(?<![\w.])({_NUM})\s?{code}\b", rf"\1 {word}", text)
        # 2.40 pound / 2.40 quid → 2.40 pounds
        text = re.sub(rf"(?<![\w.])({_NUM})\s(?:{word_re})\b", rf"\1 {word}", text, flags=re.IGNORECASE)
    return _PENCE.sub(r"\1 pence", text)


def _unit(match: re.Match) -> str:
    number, alias = match.group(1), match.group(2)
    if alias.lower() in _CASE_SENSITIVE and alias != alias.lower():
        return match.group(0)  # "5 M", "5G", "5 H": not metres / grams / hours
    return f"{number} {_UNITS[alias.lower()]}"


def normalise_surface(text: str) -> str:
    """Canonical surface form of currencies, units and ranges (numbers themselves are untouched)."""
    if not text:
        return text
    text = _currency(text)
    text = _UNIT_RE.sub(_unit, text)
    text = _RANGE.sub(r"\1 to \2", text)
    return text


# --- Quantity consistency ------------------------------------------------------------------------

_CANONICAL_UNITS = sorted({*_UNITS.values(), "pounds", "dollars", "euros", "pence", "degrees Fahrenheit"},
                          key=len, reverse=True)
_QUANTITY = re.compile(
    rf"(?<![\w.,])(-?(?:{_NUM}))\s(" + "|".join(re.escape(u) for u in _CANONICAL_UNITS) + r")\b")


def quantities(text: str) -> set[tuple[str, str]]:
    """(number, canonical unit) pairs in already-normalised text: {("42", "kilometres"), ...}."""
    return {(m.group(1), m.group(2)) for m in _QUANTITY.finditer(text)}


def mismatched_quantities(claim: str, evidence: str) -> list[str]:
    """
    Amounts the claim gives a different unit or currency than the evidence does: "42 miles" when
    the evidence only says "42 kilometres", "$0.25" when it says "0.25 pounds". An NLI model barely
    notices the unit, and the exact-number check only sees that 42 is there, so without this a
    wrong unit passes. Only a number the evidence pairs with SOME unit, never this one, counts: a
    number the evidence states bare ("32 rules") or not at all (the exact-number check's job) is
    left alone. Both texts are normalised first, so "£0.25" and "0.25 pounds" agree.
    """
    claim_q = quantities(normalise_surface(claim))
    evidence_q = quantities(normalise_surface(evidence))
    units_of: dict[str, set[str]] = {}
    for number, unit in evidence_q:
        units_of.setdefault(number, set()).add(unit)
    return [f"{n} {u}" for n, u in sorted(claim_q) if n in units_of and u not in units_of[n]]
