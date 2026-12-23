"""
Experiment 2: how chunk size and overlap change retrieval.

Run from backend/:
    python -m experiments.02_chunking        (or: python experiments/02_chunking.py)

Learning only; not imported by the application.

----------------------------------------------------------------------------------------------------
CHUNKING STRATEGIES
* Fixed-size (what Explainify uses): cut every N characters, with an overlap so sentences on a
  boundary survive whole in one of the two chunks. Simple, predictable, easy to reason about.
  Explainify softens the cuts to sentence or word boundaries and never crosses a page.
* Recursive: try to split on the biggest natural separator first (sections → paragraphs →
  sentences → words) and only go smaller when a piece is still too long. Keeps paragraphs intact
  more often. Worth it for long, well-structured documents.
* Semantic: embed each sentence and start a new chunk where the meaning shifts (similarity between
  neighbouring sentences drops). Produces topic-coherent chunks, but costs an embedding per sentence
  and adds tuning. Useful for documents with no reliable structure, such as transcripts.
----------------------------------------------------------------------------------------------------
"""

import tempfile
from pathlib import Path

from app.core.config import get_settings
from app.services.chunking import split_text
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import PageText, extract_pages
from evaluation import retrieval_eval
from evaluation.corpus import build_pdf


def show_boundaries(text: str, size: int, overlap: int) -> None:
    pieces = split_text(text, size, overlap)
    print(f"\n  size={size}, overlap={overlap} → {len(pieces)} chunks")
    for i, piece in enumerate(pieces):
        print(f"   [{i}] {len(piece):4d} chars  “{piece[:60]}…{piece[-40:]}”")


def main() -> None:
    settings = get_settings()
    embedder = EmbeddingService(settings.embedding_model, settings.embedding_dimension)
    with tempfile.TemporaryDirectory() as tmp:
        pages = extract_pages(build_pdf(Path(tmp) / "corpus.pdf"))

    print("1) WHERE THE CUTS FALL (page 3, compound interest)")
    print("   Cuts land after a sentence when possible; overlap repeats the end of the previous chunk.")
    for size, overlap in [(250, 0), (250, 60), (500, 80)]:
        show_boundaries(pages[2].text, size, overlap)

    print("\n2) THE MODEL'S INPUT LIMIT")
    embedder.load()
    tokenizer = embedder._model.tokenizer  # experiment only: peek at the tokenizer
    limit = embedder._model.max_seq_length
    whole_doc = " ".join(p.text for p in pages)
    for chars in (400, 800, 1100, 1500, 3000):
        n = len(tokenizer(whole_doc[:chars])["input_ids"])
        note = "✓ fully read" if n <= limit else f"✗ only the first {limit} tokens are embedded; the rest is ignored"
        print(f"   {chars:5d} chars ≈ {n:4d} tokens  {note}")

    print("\n3) RETRIEVAL QUALITY BY CHUNK SIZE (chunks stay within a page)")
    print(f"   {'size':>5} {'overlap':>7} {'chunks':>6}   R@1    R@3    MRR")
    for size, overlap in [(150, 30), (300, 60), (500, 80), (800, 120), (800, 0)]:
        r = retrieval_eval.run(size, overlap, embedder, verbose=False)["semantic"]
        n = len(retrieval_eval.chunk_pages(pages, size, overlap))
        print(f"   {size:5d} {overlap:7d} {n:6d}   {r.recall[1]:.2f}   {r.recall[3]:.2f}   {r.mrr:.2f}")

    print("\n4) WHAT IF CHUNKS IGNORE PAGE/TOPIC BOUNDARIES? (whole document as one text)")
    print("   Large chunks now mix several topics, so each vector is a blurry average of them.")
    print(f"   {'size':>5} {'chunks':>6} {'pages/chunk':>11}   P@1    R@1    R@3")
    for size in (300, 800, 1600, 3200):
        print(f"   {size:5d} " + _mixed_topic_eval(pages, size, embedder))
    print("   → bigger chunks = fewer, broader vectors. Recall can look fine (the right page is *somewhere*")
    print("     in the chunk) while precision drops and the LLM gets lots of irrelevant text. Very small")
    print("     chunks are sharp but may cut an answer in half and give the LLM too little context.")


def _mixed_topic_eval(pages: list[PageText], size: int, embedder: EmbeddingService) -> str:
    """Chunk the concatenated document and judge each chunk by the pages it overlaps."""
    import numpy as np

    from evaluation.corpus import QUESTIONS

    text, spans, pos = "", [], 0
    for p in pages:
        spans.append((pos, pos + len(p.text), p.page_number))
        text += p.text + " "
        pos = len(text)
    pieces = split_text(text, size, 0)
    chunk_pages, cursor = [], 0
    for piece in pieces:
        begin = text.find(piece, cursor)
        cursor = begin + 1
        end = begin + len(piece)
        chunk_pages.append({n for a, b, n in spans if a < end and begin < b})
    vectors = embedder.embed_documents(pieces)
    queries = embedder.embed_documents([q for q, _ in QUESTIONS])
    share = r1 = r3 = 0.0
    for qv, (_, relevant) in zip(queries, QUESTIONS):
        order = list(np.argsort(-(vectors @ qv)))
        top = chunk_pages[order[0]]
        share += len(top & relevant) / len(top)  # how much of the top chunk is on-topic
        r1 += len(top & relevant) / len(relevant)
        r3 += len(set().union(*(chunk_pages[i] for i in order[:3])) & relevant) / len(relevant)
    n = len(QUESTIONS)
    avg_pages = sum(len(c) for c in chunk_pages) / len(chunk_pages)
    return f"{len(pieces):6d} {avg_pages:11.1f}   {share / n:.2f}   {r1 / n:.2f}   {r3 / n:.2f}"

if __name__ == "__main__":
    main()
