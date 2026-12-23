"""
Document ingestion: upload → validate → (background) extract → chunk → embed → store.

The upload request does only the fast, must-fail-now checks (type, size, readable PDF) and returns
202 Accepted with status "processing". The slow part runs afterwards as a background task, so the
browser isn't left waiting and can poll GET /api/documents/{id} for the status.

CPU-heavy steps (PDF parsing, embedding) run in a worker thread via asyncio.to_thread, so the
event loop stays free to serve other requests (including explanations) meanwhile.
"""

import asyncio
import logging
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings
from app.core.errors import AppError, UnsupportedFileTypeError
from app.db.documents_repo import DocumentRow, DocumentsRepository
from app.services.chunking import chunk_pages
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import extract_pages, inspect_pdf, save_upload

logger = logging.getLogger(__name__)

_ALLOWED_CONTENT_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", ""}

NO_TEXT_MESSAGE = (
    "No extractable text was found. This looks like a scanned or image-only PDF, and Explainify "
    "doesn't do OCR (reading text from images) yet. Try a PDF with selectable text."
)


async def accept_upload(
    upload: UploadFile, repo: DocumentsRepository, settings: Settings
) -> tuple[DocumentRow, Path]:
    """Validate and store the upload. Returns the new document row and the temp file to process."""
    filename = Path(upload.filename or "document.pdf").name  # drop any client-supplied path
    if not filename.lower().endswith(".pdf") or (upload.content_type or "") not in _ALLOWED_CONTENT_TYPES:
        raise UnsupportedFileTypeError("Only PDF files are supported.")

    path = Path(settings.upload_dir) / f"{uuid.uuid4().hex}.pdf"  # never trust the name for paths
    size = await save_upload(upload, path, settings.max_upload_mb * 1024 * 1024)
    try:
        info = await asyncio.to_thread(inspect_pdf, path, settings.max_pdf_pages)
        document = await repo.create(
            filename=filename,
            size_bytes=size,
            page_count=info.page_count,
            title=info.title,
            embedding_model=settings.embedding_model,
        )
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return document, path


async def process_document(
    document_id: int,
    path: Path,
    repo: DocumentsRepository,
    embedder: EmbeddingService,
    settings: Settings,
) -> None:
    """The background job. Never raises: every outcome ends as status 'ready' or 'failed'."""
    try:
        pages = await asyncio.to_thread(extract_pages, path)
        pages_with_text = [p for p in pages if p.text]
        if not pages_with_text:
            await repo.mark_failed(document_id, NO_TEXT_MESSAGE)
            return

        chunks = chunk_pages(pages_with_text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            await repo.mark_failed(document_id, NO_TEXT_MESSAGE)
            return

        embeddings = await asyncio.to_thread(embedder.embed_documents, [c.text for c in chunks])
        stored = await repo.save_chunks(document_id, chunks, embeddings, len(pages_with_text))
        if stored:
            logger.info(
                "Document %d ready: %d/%d pages with text, %d chunks.",
                document_id, len(pages_with_text), len(pages), len(chunks),
            )
    except AppError as exc:
        logger.warning("Document %d failed: %s", document_id, exc.message)
        await _try_mark_failed(repo, document_id, exc.message)
    except Exception:
        logger.exception("Document %d failed unexpectedly", document_id)
        await _try_mark_failed(repo, document_id, "Something went wrong while processing this PDF.")
    finally:
        path.unlink(missing_ok=True)  # the text and vectors are in the database; the PDF isn't kept


async def _try_mark_failed(repo: DocumentsRepository, document_id: int, message: str) -> None:
    try:
        await repo.mark_failed(document_id, message)
    except Exception:  # e.g. the database itself went away
        logger.exception("Could not record failure for document %d", document_id)
