"""
What each MCP tool does, as plain async functions over AppServices. No MCP types here: the
protocol layer (server.py) validates nothing itself, adds no content logic, and only turns these
results and errors into tool results. That keeps one implementation of every feature:

    explain_topic  → ExplainRequest validation → explanation_service.generate_explanation
    generate_quiz  → (explanation_service.generate_explanation, if no text is given)
                   → QuizRequest validation → explanation_service.generate_quiz
    ask_document   → AskRequest validation → rag_service.answer_question (graph or sequential,
                     whichever EXPLAINIFY_ANSWER_ORCHESTRATOR selects, exactly as for the REST API)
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
from app.services.rag_service import answer_question

# Documents named in a "which document?" error: enough to choose, never the whole library.
DOCUMENT_CHOICES_SHOWN = 10


class NoDocumentsError(AppError):
    status_code = 404
    code = "no_documents"


class DocumentChoiceRequiredError(AppError):
    status_code = 422
    code = "document_id_required"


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


async def explain_topic(services: AppServices, topic: str, style: str) -> Explanation:
    request = ExplainRequest(topic=topic, style=style)
    return await explanation_service.generate_explanation(services.llm(), request)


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
    services: AppServices, question: str, *, document_id: int | None = None, diagnostics: bool = False
) -> DocumentAnswer:
    request = AskRequest(question=question, diagnostics=diagnostics)
    repo = services.repo()
    if document_id is None:
        document_id = await _only_ready_document(services)
    response = await answer_question(
        repo=repo, retrieval=services.retrieval(), llm=services.llm(), settings=services.settings,
        document_id=document_id, question=request.question, mode=None, history=[],
        verifier=services.verifier(), diagnostics=request.diagnostics,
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
