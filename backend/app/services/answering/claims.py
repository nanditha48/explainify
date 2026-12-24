"""
Answer → claims, and the deterministic checks that need no model.

The verifier judges an answer one sentence at a time. A whole paragraph can be "mostly right"
while one sentence is invented; checking sentences separately is what lets it say *which* part is
unsupported, keep the supported part, or tell the retry exactly what to remove.

    "Hold the RESET button for twelve seconds [1]. The router restarts in 2 minutes."
      → Claim("Hold the RESET button for twelve seconds.", citations=[1])
      → Claim("The router restarts in 2 minutes.", citations=[])   ← no citation of its own

Numbers and codes get an exact check on top of the model's judgement: an NLI model can be lenient
about "E-217" vs "E-271" or "5" vs "12", but a string comparison never is. A claim that contains a
number or code (E-271, 4.2.1, 192.168.50.1, lan.dhcp.pool_end, "Wi-Fi 7" → 7) that its evidence
doesn't contain is treated as fabricated, whatever the model says.
"""

import re
from dataclasses import dataclass, field

# [1], [2][3], [1, 2]
_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\(?\d+[.)])\s+")
# A sentence ends at . ! ? followed by space and something that starts a new sentence (a capital,
# a digit, a quote or a citation). "e.g. the", "4.2.1" and "192.168.50.1" don't split.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9\[])")
_LEAD_IN = re.compile(
    r"^(?:according to (?:the )?(?:document|sources?|text|manual|guide|passage)s?,?\s*"
    r"|(?:the )?(?:document|source|text|manual|guide|passage)s? (?:states?|says?|explains?|mentions?|notes?|"
    r"indicates?|describes?)(?: that)?,?\s*)",
    re.IGNORECASE,
)
# References to where something is, not facts: "on page 4", "source 2", "pages 3 and 5".
_LOCATION_REF = re.compile(
    r"\b(?:pages?|p\.|sources?|sections?|steps?)\s+\d+(?:\s*(?:-|–|,|and|&)\s*\d+)*", re.IGNORECASE
)
# A "word" that may contain internal . - _ / : (4.2.1, E-271, lan.dhcp.pool_end, 192.168.50.1).
_WORD = re.compile(r"\w(?:[\w.\-/:]*\w)?")

_NUMBER_WORDS = {
    w: str(n)
    for n, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
} | {"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
     "ninety": "90", "hundred": "100", "thousand": "1000"}

MIN_CLAIM_WORDS = 3


@dataclass
class Claim:
    text: str  # without citation markers or lead-ins: what the verifier checks
    raw: str  # as the model wrote it, citations included: what a partial answer shows
    citations: list[int] = field(default_factory=list)
    line: int = 0  # which line/list item it came from, to rebuild a partial answer
    skip_reason: str | None = None  # "introduction" | "too_short": not a checkable statement


def strip_citations(text: str) -> str:
    text = _CITATION.sub("", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return " ".join(text.split())


def sentence_split(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def split_claims(answer: str) -> list[Claim]:
    claims: list[Claim] = []
    for line_no, line in enumerate(l for l in answer.splitlines() if l.strip()):
        line = _LIST_MARKER.sub("", line).strip()
        for fragment in _SENTENCE_END.split(line):
            fragment = fragment.strip()
            if not fragment:
                continue
            # "…twelve seconds. [1] Then…" splits before "[1]": the citation belongs to the
            # sentence before it.
            lead = re.match(r"^((?:\[\d+(?:\s*[,;]\s*\d+)*\]\s*)+)", fragment)
            if lead and claims and claims[-1].line == line_no:
                claims[-1].citations += _numbers(lead.group(1))
                claims[-1].raw += " " + lead.group(1).strip()
                fragment = fragment[lead.end():].strip()
                if not fragment:
                    continue
            claims.append(_claim(fragment, line_no))
    return claims


def _claim(raw: str, line: int) -> Claim:
    text = _LEAD_IN.sub("", strip_citations(raw)).strip()
    if text:
        text = text[0].upper() + text[1:]
    claim = Claim(text=text, raw=raw, citations=_numbers(raw), line=line)
    if text.endswith(":"):
        claim.skip_reason = "introduction"  # "Here are the steps:" says nothing checkable
    elif len(text.split()) < MIN_CLAIM_WORDS:
        claim.skip_reason = "too_short"
    return claim


def cited_numbers(text: str) -> set[int]:
    """Every source number cited anywhere in the text."""
    return set(_numbers(text))


def _numbers(text: str) -> list[int]:
    return [int(n) for group in _CITATION.findall(text) for n in re.split(r"\s*[,;]\s*", group)]


def rebuild(claims: list[Claim]) -> str:
    """Join kept claims back into text, one line per original line."""
    lines: dict[int, list[str]] = {}
    for c in claims:
        lines.setdefault(c.line, []).append(c.raw)
    return "\n".join(" ".join(parts) for _, parts in sorted(lines.items()))


# --- Numbers and codes --------------------------------------------------------------------------


def _norm(word: str) -> str:
    return word.lower().replace("-", "").strip(".:/")


def _is_code(word: str) -> bool:
    """Has a digit (E-271, 4.2.1, 12), or is a dotted/underscored identifier (lan.dhcp.pool_end)."""
    return any(ch.isdigit() for ch in word) or "_" in word or bool(re.search(r"[a-z]\.[a-z]", word.lower()))


def _code_words(text: str) -> list[str]:
    return [w for w in _WORD.findall(_LOCATION_REF.sub(" ", strip_citations(text))) if _is_code(w)]


def codes_in(text: str) -> set[str]:
    """Numbers and code-like tokens, normalised: 'E-271' → 'e271', 'twelve' → '12'."""
    found = {_NUMBER_WORDS[w.lower()] for w in _WORD.findall(text) if w.lower() in _NUMBER_WORDS}
    for word in _code_words(text):
        found.add(_norm(word))
        # "5GHz" / "Wi-Fi 6E": also the bare numbers, so "5 GHz" in the evidence matches "5GHz".
        found.update(re.findall(r"\d+(?:\.\d+)*", word))
    return found


def fabricated_codes(claim: str, evidence: str) -> list[str]:
    """
    Numbers/codes written in the claim that the evidence doesn't contain, in claim order.
    Numbers the claim spells as words aren't checked (paraphrase-prone: "a dozen", "twelve").
    """
    evidence_codes = codes_in(evidence)
    compact = re.sub(r"[^a-z0-9.]", "", evidence.lower())
    missing: list[str] = []
    for word in _code_words(claim):
        code = _norm(word)
        if code in evidence_codes:
            continue
        # Letters+digits written differently ("5GHz" vs "5 GHz", "E271" vs "E-271").
        if re.search(r"[a-z]", code) and re.search(r"\d", code) and len(code) >= 3 and code in compact:
            continue
        if code not in missing:
            missing.append(code)
    return missing
