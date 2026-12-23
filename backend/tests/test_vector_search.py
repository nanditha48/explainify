"""
Database + pgvector tests against the real test database (explainify_test in docker compose).
Uses the REAL embedding model, so these also demonstrate semantic retrieval end to end:
PDF → chunks → embeddings → INSERT → cosine search in PostgreSQL.
"""

import numpy as np
import psycopg
import pytest

from app.core.config import Settings
from app.core.errors import DatabaseUnavailableError, EmbeddingModelError, SchemaMismatchError
from app.db.database import Database
from app.db.documents_repo import DocumentsRepository
from app.services.chunking import Chunk, chunk_pages
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import extract_pages
from evaluation.corpus import build_pdf

pytestmark = pytest.mark.anyio
settings = Settings()


@pytest.fixture(scope="module")
def embedder() -> EmbeddingService:
    service = EmbeddingService(settings.embedding_model, settings.embedding_dimension)
    try:
        service.load()
    except EmbeddingModelError as exc:
        pytest.skip(exc.message)
    return service


@pytest.fixture
async def repo(clean_test_db):
    db = Database(clean_test_db, settings.embedding_dimension)
    yield DocumentsRepository(db)
    await db.close()


@pytest.fixture
async def guide(repo, embedder, tmp_path):
    """The 12-page science guide, fully ingested."""
    pages = extract_pages(build_pdf(tmp_path / "guide.pdf"))
    chunks = chunk_pages(pages, 800, 120)
    doc = await repo.create(filename="guide.pdf", size_bytes=1, page_count=12, title=None, embedding_model="m")
    assert await repo.save_chunks(doc.id, chunks, embedder.embed_documents([c.text for c in chunks]), 12)
    return doc, chunks


async def test_insert_marks_document_ready(repo, guide):
    doc, chunks = guide
    stored = await repo.get(doc.id)
    assert stored.status == "ready" and stored.chunk_count == len(chunks) and stored.pages_with_text == 12


@pytest.mark.parametrize(
    "question, expected_page",
    [
        ("How do plants turn sunshine into something they can eat?", 1),  # no "photosynthesis"
        ("What happens to light near a collapsed star?", 4),  # no "black hole"
        ("Why do some germs survive the medicine meant to kill them?", 9),  # no "antibiotic"
        ("How does a computer model get better by correcting its errors?", 10),  # no "neural"
    ],
)
async def test_semantic_search_finds_paraphrased_questions(repo, embedder, guide, question, expected_page):
    results = await repo.search(guide[0].id, embedder.embed_query(question), top_k=3)
    assert results[0].page_number == expected_page
    assert [r.similarity for r in results] == sorted((r.similarity for r in results), reverse=True)


async def test_pgvector_ranking_matches_numpy_cosine(repo, embedder, guide):
    doc, chunks = guide
    query = embedder.embed_query("Why is the planet getting warmer?")
    results = await repo.search(doc.id, query, top_k=len(chunks))
    vectors = embedder.embed_documents([c.text for c in chunks])
    expected = np.sort(vectors @ query)[::-1]  # cosine == dot product for unit vectors
    assert np.allclose([r.similarity for r in results], expected, atol=1e-4)


async def test_search_is_scoped_to_one_document(repo, embedder, guide):
    other = await repo.create(filename="other.pdf", size_bytes=1, page_count=1, title=None, embedding_model="m")
    chunk = Chunk(0, 1, "Black holes swallow light completely.")
    await repo.save_chunks(other.id, [chunk], embedder.embed_documents([chunk.text]), 1)
    results = await repo.search(guide[0].id, embedder.embed_query("black hole light"), top_k=20)
    assert chunk.text not in {r.content for r in results}


async def test_delete_removes_document_and_its_chunks(repo, guide, clean_test_db):
    doc, _ = guide
    assert await repo.delete(doc.id) is True
    assert await repo.get(doc.id) is None
    with psycopg.connect(clean_test_db) as conn:
        assert conn.execute("SELECT count(*) FROM document_chunks WHERE document_id = %s", (doc.id,)).fetchone()[0] == 0
    assert await repo.delete(doc.id) is False


async def test_saving_chunks_for_a_deleted_document_is_a_no_op(repo, embedder):
    doc = await repo.create(filename="gone.pdf", size_bytes=1, page_count=1, title=None, embedding_model="m")
    await repo.delete(doc.id)
    chunk = Chunk(0, 1, "Some text that was being processed.")
    assert await repo.save_chunks(doc.id, [chunk], embedder.embed_documents([chunk.text]), 1) is False


async def test_parameterised_queries_store_hostile_filenames_as_data(repo):
    name = "x'); DROP TABLE documents; --.pdf"
    doc = await repo.create(filename=name, size_bytes=1, page_count=1, title=None, embedding_model="m")
    assert (await repo.get(doc.id)).filename == name
    assert len(await repo.list_all()) == 1


async def test_database_rejects_wrong_dimension_vectors(repo, clean_test_db):
    doc = await repo.create(filename="d.pdf", size_bytes=1, page_count=1, title=None, embedding_model="m")
    with pytest.raises(psycopg.errors.DataException, match="expected 384 dimensions"):
        await repo.save_chunks(doc.id, [Chunk(0, 1, "text")], np.ones((1, 10), dtype=np.float32), 1)


async def test_interrupted_processing_is_marked_failed_on_restart(repo, clean_test_db):
    doc = await repo.create(filename="p.pdf", size_bytes=1, page_count=1, title=None, embedding_model="m")
    restarted = Database(clean_test_db, settings.embedding_dimension)
    await restarted.ensure_ready()
    await restarted.close()
    stored = await repo.get(doc.id)
    assert stored.status == "failed" and "interrupted" in stored.error


async def test_schema_dimension_mismatch_is_detected(repo, clean_test_db):
    await repo.list_all()  # make sure the 384-d schema exists
    with pytest.raises(SchemaMismatchError, match="vector\\(384\\)"):
        await Database(clean_test_db, 768).ensure_ready()


async def test_unreachable_database_raises_clear_error():
    db = Database("postgresql://nobody:x@127.0.0.1:9/none", 384)
    with pytest.raises(DatabaseUnavailableError, match="docker compose up"):
        await DocumentsRepository(db).list_all()


# --- Phase 4: the new repository queries and every retrieval mode on real data --------------------


async def test_list_chunks_returns_reading_order_with_metadata(repo, guide):
    doc, chunks = guide
    rows = await repo.list_chunks(doc.id)
    assert [r.chunk_index for r in rows] == [c.chunk_index for c in chunks]
    assert [r.page_number for r in rows] == [c.page_number for c in chunks]


async def test_similarities_match_the_search_scores(repo, embedder, guide):
    doc, _ = guide
    q = embedder.embed_query("Where does rain come from?")
    hits = await repo.search(doc.id, q, 3)
    looked_up = await repo.similarities(doc.id, q, [h.chunk_id for h in hits])
    assert all(abs(looked_up[h.chunk_id] - h.similarity) < 1e-6 for h in hits)
    assert await repo.similarities(doc.id, q, []) == {}


@pytest.fixture
async def router_doc(repo, embedder, tmp_path):
    from evaluation import router_manual

    pages = extract_pages(build_pdf(tmp_path / "router.pdf", router_manual.PAGES, router_manual.TITLE))
    chunks = chunk_pages(pages, 800, 120)
    doc = await repo.create(filename="router.pdf", size_bytes=1, page_count=len(pages), title=None, embedding_model="m")
    await repo.save_chunks(doc.id, chunks, embedder.embed_documents([c.text for c in chunks]), len(pages))
    return doc


@pytest.mark.parametrize("mode", ["bm25", "hybrid", "hybrid_with_reranking"])
async def test_exact_error_code_is_found_by_lexical_and_hybrid_modes(repo, embedder, router_doc, mode):
    from app.services.retrieval.bm25_retriever import BM25IndexCache
    from app.services.retrieval.reranker import CrossEncoderReranker
    from app.services.retrieval.retrieval_service import RetrievalService
    from app.services.retrieval.types import RetrievalMode

    reranker = CrossEncoderReranker(settings.reranker_model)
    svc = RetrievalService(repo, embedder, BM25IndexCache(), reranker, settings)
    result = await svc.retrieve(router_doc.id, "What does error E-140 mean?", RetrievalMode(mode), 3)
    texts = [c.content for c in result.candidates]
    assert any("Error E-140 means PPPoE" in t for t in texts[:2]), (mode, [t[:60] for t in texts])
    assert result.relevant[0]
