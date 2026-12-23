import pytest

from app.services.chunking import MIN_CHUNK_CHARS, chunk_pages, split_text
from app.services.pdf_service import PageText
from evaluation.corpus import PAGES

TEXT = " ".join(PAGES[:3])  # ~2,200 characters of real prose


def test_short_text_is_one_chunk():
    assert split_text("A short sentence.", size=800, overlap=100) == ["A short sentence."]


@pytest.mark.parametrize("size, overlap", [(200, 0), (300, 50), (800, 120)])
def test_chunks_respect_the_size_limit(size, overlap):
    pieces = split_text(TEXT, size, overlap)
    assert len(pieces) > 1
    assert all(len(p) <= size for p in pieces)


def test_no_text_is_lost_without_overlap():
    pieces = split_text(TEXT, 300, 0)
    assert " ".join(pieces).split() == TEXT.split()


def test_overlap_repeats_the_end_of_the_previous_chunk():
    pieces = split_text(TEXT, 300, 80)
    for previous, current in zip(pieces, pieces[1:]):
        first_words = " ".join(current.split()[:3])
        assert first_words in previous  # the next chunk starts inside the previous one


def test_more_overlap_means_more_chunks():
    assert len(split_text(TEXT, 300, 100)) > len(split_text(TEXT, 300, 0))


def test_cuts_fall_on_word_boundaries():
    words = set(TEXT.split())
    for piece in split_text(TEXT, 250, 40):
        assert piece.split()[0] in words and piece.split()[-1] in words


def test_prefers_sentence_boundaries():
    pieces = split_text(TEXT, 400, 0)
    assert sum(p.endswith(".") for p in pieces[:-1]) >= len(pieces[:-1]) - 1


@pytest.mark.parametrize("size, overlap", [(100, 100), (100, 150), (100, -1)])
def test_invalid_overlap_is_rejected(size, overlap):
    with pytest.raises(ValueError):
        split_text(TEXT, size, overlap)


def test_chunk_pages_keeps_page_numbers_and_global_indexes():
    pages = [PageText(1, PAGES[0]), PageText(2, ""), PageText(3, PAGES[2])]
    chunks = chunk_pages(pages, size=300, overlap=50)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert {c.page_number for c in chunks} == {1, 3}  # never crosses or invents pages
    for c in chunks:
        assert c.text in PAGES[c.page_number - 1]


def test_tiny_fragments_are_dropped():
    chunks = chunk_pages([PageText(1, "12"), PageText(2, PAGES[0])], size=800, overlap=0)
    assert all(len(c.text) >= MIN_CHUNK_CHARS for c in chunks)
    assert [c.page_number for c in chunks] == [2]
