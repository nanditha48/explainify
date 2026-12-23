"""
Schemas for POST /api/quiz. Same split as explanation.py: an API contract and an LLM contract.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.schemas.common import ApiModel, NonEmptyStr
from app.schemas.explanation import clean_topic

OPTIONS_PER_QUESTION = 4
EXPLANATION_MAX_LENGTH = 12_000  # characters; keeps the prompt well inside the context window


class QuizRequest(ApiModel):
    topic: str
    # The text the quiz should test, so questions match what the learner actually just read.
    explanation: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=20, max_length=EXPLANATION_MAX_LENGTH)
    ]

    _check_topic = field_validator("topic", mode="before")(clean_topic)


class QuizQuestionDraft(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: NonEmptyStr
    options: list[NonEmptyStr] = Field(
        min_length=OPTIONS_PER_QUESTION,
        max_length=OPTIONS_PER_QUESTION,
        description="Exactly four answer options. Exactly one is correct.",
    )
    correct_index: int = Field(
        ge=0, lt=OPTIONS_PER_QUESTION, description="0-based index of the correct option."
    )
    rationale: NonEmptyStr = Field(description="One sentence on why the correct option is right.")

    @model_validator(mode="after")
    def _options_are_distinct(self) -> "QuizQuestionDraft":
        if len({o.casefold() for o in self.options}) != len(self.options):
            raise ValueError("quiz options must be distinct")
        return self


class QuizDraft(BaseModel):
    """What the LLM must produce."""

    questions: list[QuizQuestionDraft] = Field(min_length=3, max_length=7)


class QuizQuestion(ApiModel):
    question: str
    options: list[str]
    correct_index: int
    rationale: str


class Quiz(ApiModel):
    topic: str
    questions: list[QuizQuestion]
    model: str
