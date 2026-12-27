"""
Document endpoints. Routes only translate HTTP ↔ services; all processing and retrieval logic
lives in app/services.
"""

from fastapi import APIRouter, BackgroundTasks, File, Request, UploadFile, status

from app.api.deps import LLM, AppSettings, BM25Cache, Embedder, Memory, Repo, Retrieval, SessionToken, Verifier
from app.core import tracing
from app.core.errors import DocumentNotFoundError, FileTooLargeError
from app.schemas.common import ErrorResponse
from app.schemas.documents import AskRequest, AskResponse, DocumentOut, SearchRequest, SearchResponse
from app.services.document_service import accept_upload, process_document
from app.services.rag_service import answer_question, compare_retrieval

router = APIRouter(prefix="/documents", tags=["documents"])


def _errors(*codes: int) -> dict:
    return {code: {"model": ErrorResponse} for code in codes}


@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,  # accepted; processing continues in the background
    response_model=DocumentOut,
    responses=_errors(413, 415, 422, 503),
)
async def upload_document(
    request: Request,
    background: BackgroundTasks,
    repo: Repo,
    embedder: Embedder,
    settings: AppSettings,
    file: UploadFile = File(description="A PDF with selectable text"),
) -> DocumentOut:
    # Cheap early rejection when the browser declares a size: no need to receive it all first.
    declared = int(request.headers.get("content-length") or 0)
    if declared > settings.max_upload_mb * 1024 * 1024 + 64 * 1024:  # + room for multipart headers
        raise FileTooLargeError(f"The PDF is larger than {settings.max_upload_mb} MB.")

    document, path = await accept_upload(file, repo, settings)
    # Runs after the response has been sent.
    background.add_task(process_document, document.id, path, repo, embedder, settings)
    return DocumentOut.model_validate(document, from_attributes=True)


@router.get("", response_model=list[DocumentOut], responses=_errors(503))
async def list_documents(repo: Repo) -> list[DocumentOut]:
    return [DocumentOut.model_validate(d, from_attributes=True) for d in await repo.list_all()]


@router.get("/{document_id}", response_model=DocumentOut, responses=_errors(404, 503))
async def get_document(document_id: int, repo: Repo) -> DocumentOut:
    document = await repo.get(document_id)
    if document is None:
        raise DocumentNotFoundError("That document doesn't exist (it may have been deleted).")
    return DocumentOut.model_validate(document, from_attributes=True)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, responses=_errors(404, 503))
async def delete_document(document_id: int, repo: Repo, bm25_cache: BM25Cache) -> None:
    deleted = await repo.delete(document_id)
    bm25_cache.evict(document_id)
    if not deleted:
        raise DocumentNotFoundError("That document doesn't exist (it may have been deleted).")


@router.post(
    "/{document_id}/ask", response_model=AskResponse, responses=_errors(404, 409, 410, 422, 502, 503, 504)
)
async def ask_document(
    document_id: int, body: AskRequest, repo: Repo, retrieval: Retrieval, llm: LLM, settings: AppSettings,
    verifier: Verifier, memory: Memory, session_token: SessionToken,
) -> AskResponse:
    """Answer a question using only this document: retrieval, generation, then verification of
    every statement against its cited passages. Follow-ups are rewritten from `conversationId`'s
    stored turns (Stage 4) or, as before, from `history` sent by the client; `diagnostics` adds
    the full trace (for the retrieval lab)."""
    tracing.record_since_start("request.validation", code_ref="app.schemas.documents:AskRequest",
                               fields_provided=sorted(body.model_fields_set))
    conversation = None
    if body.conversation_id is not None:
        with tracing.span("memory.conversation.open",
                          code_ref="app.services.memory.service:MemoryService.open_conversation"):
            session = await memory.optional_session(session_token)
            conversation = await memory.open_conversation(
                body.conversation_id, session, kind="document", document_id=document_id)
    return await answer_question(
        repo=repo, retrieval=retrieval, llm=llm, settings=settings,
        document_id=document_id, question=body.question, mode=body.retrieval_mode,
        history=body.history, verifier=verifier, diagnostics=body.diagnostics,
        memory=memory if conversation else None, conversation=conversation,
    )


@router.post(
    "/{document_id}/search", response_model=SearchResponse, responses=_errors(404, 409, 422, 503)
)
async def search_document(
    document_id: int, body: SearchRequest, repo: Repo, retrieval: Retrieval, settings: AppSettings
) -> SearchResponse:
    """Retrieval only (no LLM): compare what each retrieval mode finds for a question."""
    tracing.record_since_start("request.validation", code_ref="app.schemas.documents:SearchRequest",
                               fields_provided=sorted(body.model_fields_set))
    return await compare_retrieval(
        repo=repo, retrieval=retrieval, settings=settings, document_id=document_id,
        question=body.question, modes=body.modes, top_k=body.top_k,
    )
