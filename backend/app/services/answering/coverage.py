"""
Coverage: does the document mention the specific things the question names?

Retrieval always returns *something*: the best passages for "How do I reset my iPhone?" in a router
manual are the router's reset steps, they score as relevant (they're about resetting), and in
Phase 4 llama3.1 answered with them in 6 of 6 runs. No relevance threshold can fix that, because
the passages really ARE relevant to most of the question. What's missing is one word: iPhone.

So before calling the LLM, we look for the question's *specific* terms in the whole document
(not just the retrieved passages: a term elsewhere in the document is a retrieval problem, not a
reason to refuse):
  * codes and identifiers   E-999, FR-200, WPA3, lan.dhcp.pool_end
  * name + number           Wi-Fi 7, Windows 11, iPhone 15
  * proper nouns, acronyms  iPhone, Einstein, SBIR (a capital letter not at the start of a sentence)
If any is absent from the document, we answer "not enough information" and say which term was
missing, without an LLM call.

Deliberately NOT checked, because they cause false refusals:
  * plain numbers ("at least 8 characters?" is answerable when the document says twelve)
  * ordinary words (synonyms: the question says "phone", the document says "handset")
  * document-structure words ("chapter 3", "section 2", "page 4")
Known false refusal: a question that uses an acronym the document only spells out (SBIR vs
"Small Business Innovation Research"), or the reverse. The answer then says which term was
missing, so the learner can rephrase.
"""

import re
from dataclasses import dataclass, field

from app.core import tracing
from app.services.retrieval.tokenizer import tokenize

# Words before a number that describe the document's structure or quantities, not named things.
_STRUCTURE = frozenset(
    "chapter chapters section sections page pages part parts figure fig table tables step steps "
    "appendix item items question questions version rule level grade class year years day days "
    "hour hours minute minutes second seconds week weeks month months percent point points "
    "number lesson unit module exercise example line paragraph slide".split()
)
_QUESTION_WORDS = frozenset("i what which who whom whose how why when where is are does do can could "
                            "would should will was were did has have may might".split())
_WORD = re.compile(r"[^\W_](?:[\w.\-'*]*[^\W_]|\*)?")


@dataclass
class Coverage:
    terms: list[str] = field(default_factory=list)  # the specific terms found in the question
    missing: list[str] = field(default_factory=list)  # those the document never mentions


@dataclass
class DocumentTerms:
    tokens: set[str]  # stemmed tokens (the BM25 tokenizer), for names and acronyms
    text: str  # lower-cased, hyphens removed, single spaces: for codes and "name number" pairs

    @classmethod
    def build(cls, texts: list[str]) -> "DocumentTerms":
        tokens: set[str] = set()
        for t in texts:
            tokens.update(tokenize(t))
        return cls(tokens, " " + normalise_term(" ".join(texts)) + " ")


def normalise_term(text: str) -> str:
    """Lower-case, hyphens removed, punctuation to spaces: "Wi-Fi 7" → "wifi 7", "E-271" → "e271"."""
    text = text.lower().replace("-", "")
    text = re.sub(r"[^\w.*]+", " ", text)
    return " ".join(w.strip(".") for w in text.split())


def _is_code(word: str) -> bool:
    has_digit = any(ch.isdigit() for ch in word)
    has_alpha = any(ch.isalpha() for ch in word)
    return (has_digit and has_alpha) or "_" in word or bool(re.search(r"[a-z]\.[a-z]", word.lower()))


def _is_name(word: str, sentence_start: bool) -> bool:
    if word.split("'")[0].lower() in _QUESTION_WORDS | _STRUCTURE or not any(ch.isalpha() for ch in word):
        return False
    if any(ch.isupper() for ch in word[1:]):  # iPhone, WPA, McDonald, Wi-Fi
        return True
    return word[0].isupper() and not sentence_start


def specific_terms(question: str) -> list[str]:
    """The question's codes, name+number pairs and proper nouns, in order, without duplicates."""
    words = [(m.group(), m.start()) for m in _WORD.finditer(question)]
    terms: list[str] = []
    i = 0
    while i < len(words):
        word, start = words[i]
        before = question[:start].rstrip()
        sentence_start = not before or before[-1] in ".?!:"
        is_name = _is_name(word, sentence_start)
        if i + 1 < len(words):
            nxt, nxt_start = words[i + 1]
            gap = question[start + len(word):nxt_start].strip()
            if is_name and nxt.isdigit() and gap in ("", "-") and word.lower() not in _STRUCTURE:
                terms.append(f"{word} {nxt}")  # "Wi-Fi 7", "Windows 11", "iPhone 15"
                i += 2
                continue
        if _is_code(word) or is_name:
            terms.append(word)
        i += 1
    return list(dict.fromkeys(terms))


def _mentioned(term: str, document: DocumentTerms) -> bool:
    norm = normalise_term(term)
    if " " in norm or _is_code(term):
        # Codes and pairs must appear as written (ignoring case, hyphens and spacing):
        # "E-999" needs "e999", "Wi-Fi 7" needs "wifi 7" (or "wifi7").
        return f" {norm} " in document.text or f" {norm.replace(' ', '')} " in document.text
    terms = tokenize(term)
    # A term made only of stopwords or symbols ("A*" in "Sagittarius A*") can't be checked: let it pass.
    return all(t in document.tokens for t in terms)


def check_coverage(question: str, document: DocumentTerms) -> Coverage:
    with tracing.span("coverage.check", code_ref=f"{__name__}:check_coverage") as stage:
        terms = specific_terms(question)
        coverage = Coverage(terms, [t for t in terms if not _mentioned(t, document)])
        # Counts only: the terms are words from the question.
        stage.annotate(specific_terms=len(coverage.terms), missing_terms=len(coverage.missing))
        return coverage
