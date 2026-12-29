"""
Text helpers for the learning content.

Concept text is written in a small Markdown subset and compiled here to a block structure the
frontend renders with Angular templates (never as HTML):

    paragraphs (blank-line separated) · "- " bullet items · `inline code` · **bold**

Anything else is kept as literal text.
"""

import re

_INLINE = re.compile(r"`([^`]+)`|\*\*([^*]+)\*\*")


def inline(text: str) -> list[list[str]]:
    """'Use `k` and **rank**' → [['t', 'Use '], ['c', 'k'], ['t', ' and '], ['b', 'rank']]."""
    parts: list[list[str]] = []
    pos = 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            parts.append(["t", text[pos:m.start()]])
        parts.append(["c", m.group(1)] if m.group(1) is not None else ["b", m.group(2)])
        pos = m.end()
    if pos < len(text):
        parts.append(["t", text[pos:]])
    return parts


def blocks(markdown: str) -> list[dict]:
    out: list[dict] = []
    for raw in re.split(r"\n\s*\n", markdown.strip()):
        lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
        if not lines:
            continue
        if lines[0].startswith("- "):
            # A line that doesn't start with "- " continues the item above it (a wrapped bullet).
            items: list[str] = []
            for line in lines:
                if line.startswith("- "):
                    items.append(line[2:].strip())
                else:
                    items[-1] += " " + line
            out.append({"type": "ul", "items": [inline(item) for item in items]})
        else:
            out.append({"type": "p", "parts": inline(" ".join(lines))})
    return out


def slug(heading: str) -> str:
    """GitHub's anchor for a Markdown heading."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def headings(markdown: str) -> dict[str, str]:
    """slug → heading text, for every ATX heading outside fenced code blocks."""
    found: dict[str, str] = {}
    fenced = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            fenced = not fenced
            continue
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if m and not fenced:
            found.setdefault(slug(m.group(1)), m.group(1))
    return found
