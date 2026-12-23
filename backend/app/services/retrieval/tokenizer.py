"""
Text → terms for BM25 (lexical search).

The SAME function must process both the chunks (at indexing time) and the question (at query
time): if the index stores "vaccin" but the query looks up "vaccines", nothing matches. That is the
lexical-search version of "use the same embedding model for chunks and queries".

Steps, with an example ("Error E-271: the DHCP leases were exhausted"):
  1. Unicode-normalise and lowercase      → "error e-271: the dhcp leases were exhausted"
  2. Split into letter runs and digit runs → error, e, 271, the, dhcp, leases, were, exhausted
     ("E-271", "E271" and "e 271" all become e + 271, so they match each other)
  3. Drop stopwords (very common words that say nothing about the topic) → error, e, 271, dhcp,
     leases, exhausted
  4. Stem (strip endings so word forms match) → error, e, 271, dhcp, leas, exhaust
     ("vaccines", "vaccination" → "vaccin"; "studied", "studies" → "studi")

Stems aren't real words, and that's fine: they're only ever compared with other stems.
"""

import re
import threading
import unicodedata

import snowballstemmer

# Runs of letters (any alphabet: "café", "naïve" stay whole) or runs of digits.
_TOKEN = re.compile(r"[^\W\d_]+|\d+")

STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been being do does "
    "did i my me we our you your it its this that these those what which who whom how why when where "
    "there their they them can could would should will just so than too very into out up down over "
    "some any all get gets got have has had not no about also only then such s t".split()
)

# Snowball stemmer objects keep internal state, so each thread gets its own.
_local = threading.local()


def _stemmer() -> snowballstemmer.stemmer:
    if not hasattr(_local, "stemmer"):
        _local.stemmer = snowballstemmer.stemmer("english")
    return _local.stemmer


def tokenize(text: str, *, stem: bool = True) -> list[str]:
    """Terms for BM25, in order, duplicates kept (BM25 counts how often each term occurs)."""
    text = unicodedata.normalize("NFKC", text).lower()
    words = [w for w in _TOKEN.findall(text) if w not in STOPWORDS]
    return _stemmer().stemWords(words) if stem else words
