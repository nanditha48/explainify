"""BM25 tokenisation, scoring and the per-document index cache (no database, no models)."""

import math

import pytest

from app.db.documents_repo import ChunkRow
from app.services.retrieval.bm25_retriever import BM25Index, BM25IndexCache, BM25Retriever, LuceneBM25
from app.services.retrieval.tokenizer import tokenize
from app.services.retrieval.types import Method

pytestmark = pytest.mark.anyio

CHUNKS = [
    ChunkRow(101, 0, 1, "Error E-271 means the upstream DNS server did not answer in time."),
    ChunkRow(102, 1, 1, "Error E-217 means the DHCP address pool is exhausted."),
    ChunkRow(103, 2, 2, "Vaccines train the immune system. Vaccination creates memory cells."),
    ChunkRow(104, 3, 3, "Bananas are rich in potassium."),
]


# --- Tokenizer ----------------------------------------------------------------------------------


def test_tokenize_lowercases_drops_stopwords_and_stems():
    assert tokenize("The Vaccines were STUDIED") == ["vaccin", "studi"]


def test_tokenize_splits_codes_so_spelling_variants_match():
    assert tokenize("E-271") == tokenize("E271") == tokenize("e 271") == ["e", "271"]
    assert tokenize("lan.dhcp.pool_end") == ["lan", "dhcp", "pool", "end"]


def test_tokenize_normalises_unicode_and_handles_empty_text():
    assert tokenize("ＥＲＲＯＲ ２７１") == ["error", "271"]  # NFKC folds full-width characters
    assert tokenize("Café naïve", stem=False) == ["café", "naïve"]  # accented letters aren't split off
    assert tokenize("") == [] and tokenize("what is the?") == []


def test_tokenize_without_stemming_keeps_word_forms():
    assert tokenize("vaccines vaccination", stem=False) == ["vaccines", "vaccination"]


# --- Scoring ------------------------------------------------------------------------------------


def test_lucene_idf_is_always_positive_and_rarer_is_higher():
    model = LuceneBM25([["a", "x"], ["a", "y"], ["a", "z"], ["b"]])
    assert all(v > 0 for v in model.idf.values())  # classic IDF would be negative for "a" (3 of 4)
    assert model.idf["x"] > model.idf["a"]
    assert model.idf["a"] == pytest.approx(math.log(1 + (4 - 3 + 0.5) / (3 + 0.5)))


def test_exact_code_ranks_the_right_section_first():
    hits = BM25Index.build(CHUNKS).search("What does error E-271 mean?", top_k=4)
    assert hits[0].chunk_id == 101
    assert hits[0].scores[Method.BM25] > hits[1].scores[Method.BM25] > 0
    assert [h.ranks[Method.BM25] for h in hits] == list(range(1, len(hits) + 1))


def test_stemming_matches_word_forms():
    hits = BM25Index.build(CHUNKS).search("how does vaccination work", top_k=4)
    assert hits[0].chunk_id == 103


def test_results_keep_chunk_metadata():
    hit = BM25Index.build(CHUNKS).search("potassium", top_k=1)[0]
    assert (hit.chunk_id, hit.chunk_index, hit.page_number) == (104, 3, 3)
    assert hit.content.startswith("Bananas")


def test_no_shared_terms_means_no_results_not_random_ones():
    index = BM25Index.build(CHUNKS)
    assert index.search("vehicle motor problems", top_k=4) == []
    assert index.search("what is it?", top_k=4) == []  # only stopwords


def test_top_k_limits_results_and_empty_document_is_handled():
    assert len(BM25Index.build(CHUNKS).search("error means", top_k=1)) == 1
    assert BM25Index.build([]).search("anything", top_k=3) == []


def test_length_normalisation_prefers_the_shorter_match():
    short = ChunkRow(1, 0, 1, "potassium facts")
    long = ChunkRow(2, 1, 1, "potassium " + "filler words about many other subjects " * 20)
    hits = BM25Index.build([long, short]).search("potassium", top_k=2)
    assert [h.chunk_id for h in hits] == [1, 2]
    no_norm = BM25Index.build([long, short], b=0.0).search("potassium", top_k=2)
    assert no_norm[0].scores[Method.BM25] == pytest.approx(no_norm[1].scores[Method.BM25])


# --- Cache --------------------------------------------------------------------------------------


class ChunkRepo:
    def __init__(self):
        self.loads = 0

    async def list_chunks(self, document_id):
        self.loads += 1
        return CHUNKS


async def test_index_is_built_once_per_document_and_evicted_on_delete():
    repo, cache = ChunkRepo(), BM25IndexCache(max_documents=2)
    retriever = BM25Retriever(repo, cache)
    await retriever.retrieve(1, "E-271", 3)
    await retriever.retrieve(1, "E-217", 3)
    assert repo.loads == 1 and 1 in cache
    cache.evict(1)
    assert 1 not in cache
    await retriever.retrieve(1, "E-271", 3)
    assert repo.loads == 2


async def test_cache_keeps_only_the_most_recent_documents():
    repo, cache = ChunkRepo(), BM25IndexCache(max_documents=2)
    for doc in (1, 2, 1, 3):
        await cache.get(repo, doc)
    assert 1 in cache and 3 in cache and 2 not in cache  # 2 was least recently used
