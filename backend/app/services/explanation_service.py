"""
Business logic: turn a validated request into a validated response.

Routes stay thin (HTTP in, HTTP out); prompts stay declarative; the LLM client stays generic.
This module is where they meet.
"""

import random
from collections.abc import Sequence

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
    prompt = build_explanation_prompt(request.topic, request.style, extra)
    draft = await llm.generate_structured(prompt, ExplanationDraft)
    # Facts we already know come from the request, not from the model.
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
    prompt = build_quiz_prompt(request.topic, request.explanation, count, request.difficulty)
    contract = quiz_draft_with(request.question_count) if request.question_count else QuizDraft
    draft = await llm.generate_structured(prompt, contract)
    rng = rng or random.Random()
    return Quiz(
        topic=request.topic,
        model=llm.model,
        questions=[_shuffled(q.question, q.options, q.correct_index, q.rationale, rng) for q in draft.questions],
    )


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
