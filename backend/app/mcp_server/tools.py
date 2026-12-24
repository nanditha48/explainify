"""
What each MCP tool does, as plain async functions over AppServices. No MCP types here: the
protocol layer (server.py) validates nothing itself, adds no content logic, and only turns these
results and errors into tool results. That keeps one implementation of every feature:

    explain_topic  → ExplainRequest validation → memory.explain.explain_with_memory
                     (→ explanation_service.generate_explanation; no conversation: exactly as before)
    generate_quiz  → (explanation_service.generate_explanation, if no text is given)
                   → QuizRequest validation → explanation_service.generate_quiz
    ask_document   → AskRequest validation → rag_service.answer_question (graph or sequential,
                     whichever EXPLAINIFY_ANSWER_ORCHESTRATOR selects, exactly as for the REST API)

Conversations (Stage 4): `new_conversation=true` starts one and returns its id; passing that id
back as `conversation_id` continues it. MCP conversations have no owner: an MCP client has no
learner session, and a session token placed in a model's context could leak. So anyone who holds
a conversation id can continue it, and MCP tools never read or write long-term preferences.
"""

from typing import Literal

from pydantic import Field

from app.core.errors import AppError
from app.schemas.common import ApiModel
from app.schemas.documents import AskRequest, AskResponse, DocumentStatus
from app.schemas.explanation import ExplainRequest, Explanation, ExplanationStyle
from app.schemas.quiz import Quiz, QuizDifficulty, QuizOptions, QuizRequest
from app.services import explanation_service
from app.services.container import AppServices
from app.services.memory.explain import explain_with_memory
from app.services.rag_service import answer_question, get_ready_document

# Documents named in a "which document?" error: enough to choose, never the whole library.
DOCUMENT_CHOICES_SHOWN = 10


class NoDocumentsError(AppError):
    status_code = 404
    code = "no_documents"


class DocumentChoiceRequiredError(AppError):
    status_code = 422
    code = "document_id_required"


class ConversationChoiceError(AppError):
    status_code = 422
    code = "invalid_request"


def _conversation_args(conversation_id: str | None, new_conversation: bool) -> None:
    if conversation_id and new_conversation:
        raise ConversationChoiceError("Pass conversation_id to continue a conversation, or "
                                      "new_conversation to start one, not both.")


class QuizResult(ApiModel):
    quiz: Quiz
    difficulty: QuizDifficulty | None = Field(description="The difficulty asked for, if any.")
    explanation_source: Literal["provided", "generated"] = Field(
        description="Whether the quiz tests the text the caller gave, or an explanation generated first."
    )
    explanation: Explanation | None = Field(
        default=None, description="The explanation the quiz was written from, when one was generated."
    )


class DocumentAnswer(ApiModel):
    document_id: int
    document_title: str = Field(description="The document's title, or its file name.")
    orchestrator: Literal["graph", "sequential"] = Field(
        description="The answer workflow the server is configured to run."
    )
    answer: AskResponse


async def explain_topic(
    services: AppServices, topic: str, style: str | None = None, *,
    conversation_id: str | None = None, new_conversation: bool = False,
) -> Explanation:
    _conversation_args(conversation_id, new_conversation)
    fields = {"topic": topic, "conversation_id": conversation_id}
    if style is not None:  # left out: simple, or in a conversation the style it was using
        fields["style"] = style
    request = ExplainRequest(**fields)
    memory = services.memory()
    if new_conversation:
        conversation = await memory.start_conversation("explain", None, None)
        request = request.model_copy(update={"conversation_id": conversation.id})
    return await explain_with_memory(services.llm(), request, memory, services.settings, None)


async def generate_quiz(
    services: AppServices,
    topic: str,
    *,
    difficulty: str | None = None,
    number_of_questions: int | None = None,
    explanation: str | None = None,
) -> QuizResult:
    llm = services.llm()
    generated = None
    if explanation is None:
        # The web app's flow: explain the topic, then quiz on what was explained. Validating the
        # quiz options first means a bad count or difficulty costs no LLM call.
        QuizOptions(difficulty=difficulty, question_count=number_of_questions)
        generated = await explanation_service.generate_explanation(llm, ExplainRequest(topic=topic))
        explanation = explanation_service.quiz_source_text(generated)
    request = QuizRequest(
        topic=topic, explanation=explanation, difficulty=difficulty, question_count=number_of_questions
    )
    quiz = await explanation_service.generate_quiz(llm, request)
    return QuizResult(
        quiz=quiz,
        difficulty=request.difficulty,
        explanation_source="generated" if generated else "provided",
        explanation=generated,
    )


async def ask_document(
    services: AppServices, question: str, *, document_id: int | None = None, diagnostics: bool = False,
    conversation_id: str | None = None, new_conversation: bool = False,
) -> DocumentAnswer:
    _conversation_args(conversation_id, new_conversation)
    request = AskRequest(question=question, diagnostics=diagnostics, conversation_id=conversation_id)
    repo = services.repo()
    memory = services.memory()
    conversation = None
    if request.conversation_id is not None:
        # Continuing: the conversation names its document, so document_id may be left out.
        conversation = await memory.open_conversation(request.conversation_id, None, kind="document",
                                                      document_id=document_id)
        document_id = conversation.document_id
    if document_id is None:
        document_id = await _only_ready_document(services)
    if new_conversation:
        await get_ready_document(repo, document_id)  # don't start a conversation about nothing
        conversation = await memory.start_conversation("document", document_id, None)
    response = await answer_question(
        repo=repo, retrieval=services.retrieval(), llm=services.llm(), settings=services.settings,
        document_id=document_id, question=request.question, mode=None, history=[],
        verifier=services.verifier(), diagnostics=request.diagnostics,
        memory=memory if conversation else None, conversation=conversation,
    )
    document = await repo.get(document_id)  # answer_question has already checked it exists
    return DocumentAnswer(
        document_id=document_id,
        document_title=(document.title or document.filename) if document else "",
        orchestrator=services.settings.answer_orchestrator,
        answer=response,
    )


async def _only_ready_document(services: AppServices) -> int:
    ready = [d for d in await services.repo().list_all() if d.status == DocumentStatus.READY]
    if len(ready) == 1:
        return ready[0].id
    if not ready:
        raise NoDocumentsError("No document is ready to answer questions. Upload a PDF in Explainify first.")
    choices = "; ".join(f"{d.id}: {d.title or d.filename}" for d in ready[:DOCUMENT_CHOICES_SHOWN])
    more = f" (and {len(ready) - DOCUMENT_CHOICES_SHOWN} more)" if len(ready) > DOCUMENT_CHOICES_SHOWN else ""
    raise DocumentChoiceRequiredError(
        f"{len(ready)} documents are ready; pass document_id to choose one. {choices}{more}."
    )


STYLES = tuple(style.value for style in ExplanationStyle)
DIFFICULTIES = tuple(level.value for level in QuizDifficulty)
