"""
Chunking: split each page's text into overlapping, roughly fixed-size pieces.

Why chunk at all?
  * Precision: a question is usually answered by one or two paragraphs. One embedding for a whole
    page or document blurs many topics into a single average direction, so nothing matches strongly.
  * Model limit: the embedding model reads at most ~256 tokens; anything longer is ignored.
  * Prompt size: we send only the few best chunks to the LLM, not the whole document.

Why overlap? A sentence that straddles a boundary would otherwise be split in half, and neither
half might match the question. Repeating the last ~`overlap` characters at the start of the next
chunk keeps every sentence whole in at least one chunk.

Strategy (fixed-size with gentle boundaries):
  * Chunks never cross a page, so every chunk has exactly one page number to cite.
  * A window of `size` characters is cut at the last sentence end (". ") in its second half if
    there is one, else at the last space, so words and, usually, sentences stay intact.
"""

from dataclasses import dataclass

from app.services.pdf_service import PageText

MIN_CHUNK_CHARS = 20  # drop fragments like a lone page number or running header


@dataclass(frozen=True)
class Chunk:
    chunk_index: int  # position within the whole document, 0-based
    page_number: int
    text: str


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    text = text.strip()
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = _best_cut(text, start, end)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        # Step back by `overlap`, then forward to the start of a word, so the next chunk never
        # begins mid-word. max(...) guarantees progress even with odd inputs.
        next_start = end - overlap
        space = text.find(" ", next_start, end)
        if overlap and space != -1:
            next_start = space + 1
        start = max(next_start, start + 1)
    return pieces


def _best_cut(text: str, start: int, end: int) -> int:
    halfway = start + (end - start) // 2
    for boundary in (". ", "? ", "! ", "\n"):
        cut = text.rfind(boundary, halfway, end)
        if cut != -1:
            return cut + 1  # keep the punctuation with its sentence
    cut = text.rfind(" ", halfway, end)
    return cut if cut != -1 else end  # one enormous "word": hard cut


def chunk_pages(pages: list[PageText], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_text(page.text, size, overlap):
            if len(piece) >= MIN_CHUNK_CHARS:
                chunks.append(Chunk(chunk_index=len(chunks), page_number=page.page_number, text=piece))
    return chunks
