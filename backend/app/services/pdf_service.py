"""
PDF handling: save an upload safely, check it is a real PDF, and extract its text page by page.

PyMuPDF (imported as `pymupdf`) reads the PDF's text layer: the actual characters a PDF stores for
each page. A scanned PDF is just pictures of pages and has no text layer; reading those would need
OCR (optical character recognition), which Explainify does not do yet. We detect that case and say
so, rather than pretending the document was processed.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from fastapi import UploadFile

from app.core.errors import FileTooLargeError, InvalidPdfError, UnsupportedFileTypeError

PDF_MAGIC = b"%PDF-"  # every PDF file starts with these bytes, whatever its name or claimed type
_READ_CHUNK = 1024 * 1024  # stream uploads in 1 MiB pieces instead of reading them whole


@dataclass(frozen=True)
class PdfInfo:
    page_count: int
    title: str | None


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based, as people count pages
    text: str


async def save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> int:
    """
    Copy an upload to disk piece by piece, checking the size as we go and the file signature at the
    start. Returns the number of bytes written. On any failure the partial file is removed.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with destination.open("wb") as out:
            while piece := await upload.read(_READ_CHUNK):
                if size == 0 and not piece.startswith(PDF_MAGIC):
                    raise UnsupportedFileTypeError(
                        "That file isn't a PDF (its contents don't start like one)."
                    )
                size += len(piece)
                if size > max_bytes:
                    raise FileTooLargeError(
                        f"The PDF is larger than {max_bytes // (1024 * 1024)} MB."
                    )
                out.write(piece)
        if size == 0:
            raise InvalidPdfError("The uploaded file is empty.")
        return size
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def inspect_pdf(path: Path, max_pages: int) -> PdfInfo:
    """Open the PDF once to reject corrupt, encrypted, empty or huge files before accepting them."""
    try:
        with pymupdf.open(path, filetype="pdf") as doc:
            if doc.needs_pass:
                raise InvalidPdfError("This PDF is password-protected. Remove the password and try again.")
            if doc.page_count == 0:
                raise InvalidPdfError("This PDF has no pages.")
            if doc.page_count > max_pages:
                raise InvalidPdfError(f"This PDF has {doc.page_count} pages; the limit is {max_pages}.")
            title = (doc.metadata or {}).get("title") or None
            return PdfInfo(page_count=doc.page_count, title=title)
    except InvalidPdfError:
        raise
    except Exception as exc:  # pymupdf raises FileDataError / RuntimeError for damaged files
        raise InvalidPdfError("This PDF is damaged or not a valid PDF, so it can't be read.") from exc


def extract_pages(path: Path) -> list[PageText]:
    """
    Extract cleaned text for every page. Pages are loaded one at a time, so memory use depends on
    the largest page, not the whole document. Pages without text come back with text "".
    """
    pages = []
    with pymupdf.open(path, filetype="pdf") as doc:
        for index in range(doc.page_count):
            page = doc.load_page(index)
            # sort=True orders text blocks top-to-bottom, left-to-right, which fixes most
            # multi-column and out-of-order layouts.
            pages.append(PageText(page_number=index + 1, text=clean_text(page.get_text("text", sort=True))))
    return pages


def clean_text(raw: str) -> str:
    """
    Undo PDF layout artefacts so chunks read like normal prose:
      * "exam-\\nple"            → "example"     (words hyphenated across lines)
      * single line breaks       → spaces        (PDFs break every visual line)
      * blank lines              → paragraph breaks, but only where a sentence ends
      * runs of spaces/tabs      → one space
    """
    text = raw.replace("\r", "\n").replace("\u00ad", "")  # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    # PDF text blocks often break mid-sentence; only keep a paragraph break after a sentence ends.
    merged: list[str] = []
    for p in filter(None, paragraphs):
        if merged and not merged[-1].endswith((".", "!", "?", ":", '"', "”")):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return "\n\n".join(merged)
