"""HTTP tests for /api/documents: real test database, fake embedder, scripted fake LLM."""

import pymupdf
import pytest
from fastapi.testclient import TestClient

from evaluation.corpus import build_pdf
from tests.conftest import FakeOllama, chat_reply


def upload(client: TestClient, data: bytes, name: str = "guide.pdf", content_type: str = "application/pdf"):
    return client.post("/api/documents/upload", files={"file": (name, data, content_type)})


@pytest.fixture
def guide_bytes(tmp_path) -> bytes:
    return build_pdf(tmp_path / "guide.pdf").read_bytes()


@pytest.fixture
def ready_doc(documents_client, guide_bytes) -> dict:
    r = upload(documents_client, guide_bytes)
    assert r.status_code == 202, r.text
    return documents_client.get(f"/api/documents/{r.json()['id']}").json()


def test_upload_returns_202_then_document_becomes_ready(documents_client, guide_bytes):
    r = upload(documents_client, guide_bytes)
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "processing" and body["filename"] == "guide.pdf" and body["pageCount"] == 12

    # TestClient has already run the background task by the time upload() returned.
    doc = documents_client.get(f"/api/documents/{body['id']}").json()
    assert doc["status"] == "ready" and doc["chunkCount"] == 12 and doc["pagesWithText"] == 12
    assert [d["id"] for d in documents_client.get("/api/documents").json()] == [body["id"]]


@pytest.mark.parametrize(
    "data, name, content_type, status, code",
    [
        (b"hello", "notes.txt", "text/plain", 415, "unsupported_file_type"),
        (b"PK\x03\x04 a zip file", "sneaky.pdf", "application/pdf", 415, "unsupported_file_type"),
        (b"%PDF-1.7 garbage", "broken.pdf", "application/pdf", 422, "invalid_pdf"),
        (b"", "empty.pdf", "application/pdf", 422, "invalid_pdf"),
        (b"%PDF-" + b"0" * (2 * 1024 * 1024), "big.pdf", "application/pdf", 413, "file_too_large"),
    ],
    ids=["txt", "fake-extension", "corrupt", "empty", "too-large"],
)
def test_upload_validation(documents_client, data, name, content_type, status, code):
    r = upload(documents_client, data, name, content_type)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code
    assert documents_client.get("/api/documents").json() == []  # nothing stored


def test_scanned_pdf_fails_with_honest_ocr_message(documents_client, tmp_path):
    doc = pymupdf.open()
    doc.new_page()  # no text layer at all, like a scan
    doc.save(tmp_path / "scan.pdf")
    r = upload(documents_client, (tmp_path / "scan.pdf").read_bytes(), "scan.pdf")
    assert r.status_code == 202
    stored = documents_client.get(f"/api/documents/{r.json()['id']}").json()
    assert stored["status"] == "failed" and "OCR" in stored["error"] and stored["chunkCount"] == 0

    ask = documents_client.post(f"/api/documents/{stored['id']}/ask", json={"question": "What is it about?"})
    assert ask.status_code == 409 and ask.json()["error"]["code"] == "document_not_ready"


def test_ask_returns_answer_with_sources(documents_client, ready_doc):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(
        {"answer": "Bacteria with mutations survive and multiply [1].", "cited_sources": [1],
         "supported": True, "general_knowledge": None}
    ))
    r = documents_client.post(
        f"/api/documents/{ready_doc['id']}/ask", json={"question": "  Why do bacteria survive antibiotics?  "}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["question"] == "Why do bacteria survive antibiotics?"
    assert body["supported"] is True and body["documentName"] == "guide.pdf"
    assert body["sources"][0]["pageNumber"] == 9 and body["sources"][0]["cited"] is True
    assert body["pages"] == [9]
    assert "Antibiotic resistance" in body["sources"][0]["excerpt"]


@pytest.mark.parametrize("question", ["", "  ", "ok", "x" * 501])
def test_ask_validates_the_question(documents_client, ready_doc, question):
    r = documents_client.post(f"/api/documents/{ready_doc['id']}/ask", json={"question": question})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


def test_unknown_document_is_404(documents_client):
    assert documents_client.get("/api/documents/999").status_code == 404
    r = documents_client.post("/api/documents/999/ask", json={"question": "Anything?"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "document_not_found"
    assert documents_client.delete("/api/documents/999").status_code == 404


def test_delete_document(documents_client, ready_doc):
    assert documents_client.delete(f"/api/documents/{ready_doc['id']}").status_code == 204
    assert documents_client.get(f"/api/documents/{ready_doc['id']}").status_code == 404
    assert documents_client.get("/api/documents").json() == []


def test_llm_failure_during_ask_maps_to_503(documents_client, ready_doc):
    import httpx

    documents_client.app.state.fake_ollama = FakeOllama(httpx.ConnectError)
    r = documents_client.post(f"/api/documents/{ready_doc['id']}/ask", json={"question": "Why do bacteria survive?"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "llm_unavailable"


def test_documents_endpoints_report_database_down(make_client):
    # make_client points the database at a closed port, like a stopped `docker compose`.
    client = make_client(FakeOllama(chat_reply({})))
    r = client.get("/api/documents")
    assert r.status_code == 503 and r.json()["error"]["code"] == "database_unavailable"
    assert "docker compose up" in r.json()["error"]["message"]


# --- Phase 4: retrieval modes and the comparison endpoint ----------------------------------------


def test_ask_accepts_a_retrieval_mode_and_reports_it(documents_client, ready_doc):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(
        {"answer": "Resistant survivors multiply [1].", "cited_sources": [1], "supported": True}
    ))
    r = documents_client.post(f"/api/documents/{ready_doc['id']}/ask",
                              json={"question": "Why do bacteria survive antibiotics?", "retrievalMode": "bm25"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["retrieval"]["mode"] == "bm25" and body["retrieval"]["requestedMode"] == "bm25"
    assert body["sources"][0]["pageNumber"] == 9 and body["sources"][0]["scores"]["bm25"] > 0
    assert body["sources"][0]["similarity"] is None


def test_ask_uses_the_server_default_mode(documents_client, ready_doc):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply(
        {"answer": "A [1].", "cited_sources": [1], "supported": True}
    ))
    body = documents_client.post(f"/api/documents/{ready_doc['id']}/ask",
                                 json={"question": "Why do bacteria survive antibiotics?"}).json()
    assert body["retrieval"]["mode"] == "hybrid_with_reranking"
    assert body["sources"][0]["scores"]["rerank"] is not None
    assert documents_client.app.state.fake_reranker.calls  # the (fake) cross-encoder was used


def test_unknown_retrieval_mode_is_rejected(documents_client, ready_doc):
    r = documents_client.post(f"/api/documents/{ready_doc['id']}/ask",
                              json={"question": "Why?", "retrievalMode": "magic"})
    assert r.status_code == 422


def test_search_compares_all_modes_without_calling_the_llm(documents_client, ready_doc):
    documents_client.app.state.fake_ollama = FakeOllama(chat_reply({}))
    r = documents_client.post(f"/api/documents/{ready_doc['id']}/search",
                              json={"question": "Why do bacteria survive antibiotics?", "topK": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [m["requestedMode"] for m in body["results"]] == ["dense", "bm25", "hybrid", "hybrid_with_reranking"]
    for m in body["results"]:
        assert len(m["hits"]) <= 3 and m["latencyMs"] >= 0
        hit = m["hits"][0]
        assert hit["rank"] == 1 and hit["pageNumber"] == 9 and "Antibiotic" in hit["excerpt"]
        assert set(hit["scores"]) == {"dense", "bm25", "fusion", "rerank"}
    assert body["results"][2]["hits"][0]["ranks"]["fusion"] == 1
    assert documents_client.app.state.fake_ollama.chat_requests == []


def test_search_validates_modes_and_top_k(documents_client, ready_doc):
    url = f"/api/documents/{ready_doc['id']}/search"
    assert documents_client.post(url, json={"question": "Why?", "modes": []}).status_code == 422
    assert documents_client.post(url, json={"question": "Why?", "topK": 50}).status_code == 422
    assert documents_client.post("/api/documents/999/search", json={"question": "Why?"}).status_code == 404


def test_delete_evicts_the_bm25_index(documents_client, ready_doc):
    doc_id = ready_doc["id"]
    documents_client.post(f"/api/documents/{doc_id}/search", json={"question": "bacteria?", "modes": ["bm25"]})
    cache = documents_client.app.state.bm25_cache
    assert doc_id in cache
    assert documents_client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert doc_id not in cache
