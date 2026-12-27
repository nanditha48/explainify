"""
Business logic: turn a validated request into a validated response.

Routes stay thin (HTTP in, HTTP out); prompts stay declarative; the LLM client stays generic.
This module is where they meet.
"""

import random
from collections.abc import Sequence

from app.core import tracing
from app.core.config import Settings
from app.prompts.explanation_prompts import build_explanation_prompt
from app.prompts.quiz_prompts import QUIZ_QUESTION_COUNT, build_quiz_prompt
from app.schemas.explanation import ExplainRequest, Explanation, ExplanationDraft
from app.schemas.quiz import Quiz, QuizDraft, QuizQuestion, QuizRequest, quiz_draft_with
from app.services.llm_service import OllamaClient


async def generate_explanation(
    llm: OllamaClient, request: ExplainRequest, extra: Sequence[str] = ()
) -> Explanation:
    """`extra`: prompt lines added by memory (a follow-up instruction, the learner profile).
    Empty, the prompt is exactly what it was before Stage 4."""
    with tracing.span("prompt.construction", code_ref="app.prompts.explanation_prompts:build_explanation_prompt",
                      template="explanation", extra_lines=len(extra)) as built:
        # No style or difficulty values here: they can come from saved preferences, which traces
        # never contain. style.selection records the style when it wasn't a saved one.
        prompt = build_explanation_prompt(request.topic, request.style, extra)
        built.annotate(**_prompt_sizes(prompt))
    _mark_model(llm)
    draft = await llm.generate_structured(prompt, ExplanationDraft)
    # Facts we already know come from the request, not from the model.
    with tracing.span("response.assembly", code_ref=f"{__name__}:generate_explanation",
                      paragraphs=len(draft.explanation), key_takeaways=len(draft.key_takeaways),
                      follow_up_questions=len(draft.follow_up_questions)):
        return Explanation(
            topic=request.topic,
            style=request.style,
            model=llm.model,
            **draft.model_dump(),
        )


async def generate_quiz(
    llm: OllamaClient, request: QuizRequest, rng: random.Random | None = None
) -> Quiz:
    # With neither option set (the web app), this is the prompt and contract quizzes always had.
    count = request.question_count or QUIZ_QUESTION_COUNT
    with tracing.span("prompt.construction", code_ref="app.prompts.quiz_prompts:build_quiz_prompt",
                      template="quiz", question_count=count,
                      difficulty_set=request.difficulty is not None,
                      source_chars=len(request.explanation)) as built:
        prompt = build_quiz_prompt(request.topic, request.explanation, count, request.difficulty)
        built.annotate(**_prompt_sizes(prompt))
    contract = quiz_draft_with(request.question_count) if request.question_count else QuizDraft
    _mark_model(llm)
    draft = await llm.generate_structured(prompt, contract)
    rng = rng or random.Random()
    with tracing.span("quiz.shuffle", code_ref=f"{__name__}:_shuffled", questions=len(draft.questions)) as shuffle:
        questions = [_shuffled(q.question, q.options, q.correct_index, q.rationale, rng) for q in draft.questions]
        # Where the model put the right answer, and where it is now: the reason shuffling exists.
        shuffle.annotate(correct_before=[q.correct_index for q in draft.questions],
                         correct_after=[q.correct_index for q in questions])
    with tracing.span("response.assembly", code_ref=f"{__name__}:generate_quiz", questions=len(questions)):
        return Quiz(topic=request.topic, model=llm.model, questions=questions)


def _prompt_sizes(prompt) -> dict:
    """Sizes only: the prompt text itself is never put in a trace."""
    return {"system_chars": len(prompt.system), "user_chars": len(prompt.user),
            "temperature": prompt.options.temperature, "top_p": prompt.options.top_p}


def _mark_model(llm: OllamaClient) -> None:
    """Which model answers, and whether it is the production default (EXPLAINIFY_MODEL)."""
    tracing.mark("model.selection", code_ref="app.services.container:build_llm", model=llm.model,
                 production_default=Settings.model_fields["model"].default,
                 is_production_default=llm.model == Settings.model_fields["model"].default)


def quiz_source_text(explanation: Explanation) -> str:
    """The text a quiz is written from: the same text the web app sends (quizSourceText in
    explanation-page.ts), so an MCP quiz tests what a learner would have read."""
    return "\n\n".join(
        [explanation.summary, *explanation.explanation, f"Key takeaways: {' '.join(explanation.key_takeaways)}"]
    )


def _shuffled(
    question: str, options: list[str], correct_index: int, rationale: str, rng: random.Random
) -> QuizQuestion:
    """
    LLMs have a strong position bias: left alone, the correct answer is very often option A or B.
    Shuffling on the server makes every position equally likely, and keeps track of where the
    correct answer moved to.
    """
    order = list(range(len(options)))
    rng.shuffle(order)
    return QuizQuestion(
        question=question,
        options=[options[i] for i in order],
        correct_index=order.index(correct_index),
        rationale=rationale,
    )
