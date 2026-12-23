import io
from pathlib import Path

import pymupdf
import pytest
from starlette.datastructures import UploadFile

from app.core.errors import FileTooLargeError, InvalidPdfError, UnsupportedFileTypeError
from app.services.pdf_service import clean_text, extract_pages, inspect_pdf, save_upload
from evaluation.corpus import PAGES, build_pdf


def blank_pdf(path: Path, pages: int = 1) -> Path:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    doc.save(path)
    return path


def image_only_pdf(path: Path) -> Path:
    """Simulates a scanned page: a picture, no text layer."""
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    pix.clear_with(200)
    page.insert_image(page.rect, pixmap=pix)
    doc.save(path)
    return path


class TestExtraction:
    def test_extracts_every_page_with_page_numbers(self, tmp_path):
        pages = extract_pages(build_pdf(tmp_path / "guide.pdf"))
        assert [p.page_number for p in pages] == list(range(1, len(PAGES) + 1))
        assert pages[0].text.startswith("Photosynthesis.")
        assert "event horizon" in pages[3].text

    def test_blank_and_image_only_pages_have_no_text(self, tmp_path):
        assert [p.text for p in extract_pages(blank_pdf(tmp_path / "b.pdf", 2))] == ["", ""]
        assert extract_pages(image_only_pdf(tmp_path / "scan.pdf"))[0].text == ""

    def test_inspect_reads_page_count_and_title(self, tmp_path):
        info = inspect_pdf(build_pdf(tmp_path / "guide.pdf"), max_pages=100)
        assert info.page_count == len(PAGES)
        assert info.title == "A Learner's Guide to Everyday Science"


class TestInvalidPdfs:
    def test_corrupted_pdf(self, tmp_path):
        path = tmp_path / "broken.pdf"
        path.write_bytes(b"%PDF-1.7\nthis is not really a pdf at all")
        with pytest.raises(InvalidPdfError, match="damaged"):
            inspect_pdf(path, max_pages=100)

    def test_password_protected_pdf(self, tmp_path):
        path = tmp_path / "locked.pdf"
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), "secret")
        doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
        with pytest.raises(InvalidPdfError, match="password"):
            inspect_pdf(path, max_pages=100)

    def test_too_many_pages(self, tmp_path):
        with pytest.raises(InvalidPdfError, match="limit is 2"):
            inspect_pdf(blank_pdf(tmp_path / "long.pdf", 3), max_pages=2)


class TestCleanText:
    def test_joins_hyphenated_words_and_wrapped_lines(self):
        assert clean_text("The photo-\nsynthesis of\nplants.") == "The photosynthesis of plants."

    def test_keeps_real_paragraphs_but_joins_mid_sentence_breaks(self):
        raw = "First paragraph ends here.\n\nSecond one starts\n\nand continues."
        assert clean_text(raw) == "First paragraph ends here.\n\nSecond one starts and continues."

    def test_collapses_whitespace(self):
        assert clean_text("  lots   of\t\tspace  ") == "lots of space"


@pytest.mark.anyio
class TestSaveUpload:
    @pytest.fixture
    def anyio_backend(self):
        return "asyncio"

    async def test_streams_valid_pdf_to_disk(self, tmp_path):
        data = build_pdf(tmp_path / "src.pdf").read_bytes()
        dest = tmp_path / "out" / "saved.pdf"
        size = await save_upload(UploadFile(io.BytesIO(data), filename="x.pdf"), dest, max_bytes=10_000_000)
        assert size == len(data) and dest.read_bytes() == data

    async def test_rejects_non_pdf_bytes_and_cleans_up(self, tmp_path):
        dest = tmp_path / "saved.pdf"
        with pytest.raises(UnsupportedFileTypeError):
            await save_upload(UploadFile(io.BytesIO(b"PK\x03\x04 zip"), filename="x.pdf"), dest, 1000)
        assert not dest.exists()

    async def test_rejects_oversized_file_and_cleans_up(self, tmp_path):
        dest = tmp_path / "saved.pdf"
        big = b"%PDF-" + b"0" * 5000
        with pytest.raises(FileTooLargeError):
            await save_upload(UploadFile(io.BytesIO(big), filename="x.pdf"), dest, max_bytes=1000)
        assert not dest.exists()

    async def test_rejects_empty_file(self, tmp_path):
        with pytest.raises(InvalidPdfError, match="empty"):
            await save_upload(UploadFile(io.BytesIO(b""), filename="x.pdf"), tmp_path / "e.pdf", 1000)
