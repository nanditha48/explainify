"""
Schemas for POST /api/explain.

There are two kinds of model here, on purpose:

* `ExplainRequest` / `Explanation` are the **API contract** with the Angular app.
* `ExplanationDraft` is the **LLM contract**: only the fields the model should write. Its JSON
  Schema is sent to Ollama to constrain generation, and the model's reply is validated against it.
  The server, not the model, fills in `topic`, `style`, `source` and `model`, because those are
  facts we already know and should never let the model get wrong.
"""

import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

from app.schemas.common import ApiModel, NonEmptyStr
from app.schemas.memory import ConversationRef, FollowUpInfo

TOPIC_MIN_LENGTH = 2  # Same limits as the frontend's topic-validation.ts.
TOPIC_MAX_LENGTH = 200


class ExplanationStyle(StrEnum):
    """The wire values match the Angular `ExplanationStyle` type exactly."""

    SIMPLE = "simple"
    ELI5 = "eli5"
    BOLLYWOOD = "bollywood"
    GOSSIP = "gossip"
    TECHNICAL = "technical"


# Friendlier spellings accepted from API clients, mapped onto the canonical values.
_STYLE_ALIASES = {"like_im_five": "eli5", "like-im-five": "eli5"}


def clean_topic(value: Any) -> Any:
    """Shared with the quiz request. Trim the topic and reject empty / too-short / too-long values with a human message."""
    if not isinstance(value, str):
        return value  # let Pydantic's own type check report it
    topic = " ".join(value.split())  # trim and collapse internal whitespace
    if not topic:
        raise PydanticCustomError("topic_empty", "Enter a topic you'd like explained.")
    if len(topic) < TOPIC_MIN_LENGTH:
        raise PydanticCustomError(
            "topic_too_short", f"Use at least {TOPIC_MIN_LENGTH} characters."
        )
    if len(topic) > TOPIC_MAX_LENGTH:
        raise PydanticCustomError(
            "topic_too_long", f"Keep the topic under {TOPIC_MAX_LENGTH} characters."
        )
    return topic


class ExplainRequest(ApiModel):
    topic: str
    # Left out: the learner's saved style if memory is on, otherwise simple.
    style: ExplanationStyle = ExplanationStyle.SIMPLE
    conversation_id: uuid.UUID | None = Field(
        default=None, description="Continue this conversation: follow-ups like 'make it simpler' refer to it.")

    _check_topic = field_validator("topic", mode="before")(clean_topic)

    @field_validator("style", mode="before")
    @classmethod
    def _normalise_style(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip().lower()
            value = _STYLE_ALIASES.get(value, value)
            if value not in ExplanationStyle._value2member_map_:
                raise PydanticCustomError(
                    "style_unsupported",
                    "Unsupported style '{style}'. Choose one of: {choices}.",
                    {"style": value, "choices": ", ".join(s.value for s in ExplanationStyle)},
                )
        return value


class ExplanationDraft(BaseModel):
    """What the LLM must produce. Field descriptions are part of the JSON Schema the model sees."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: NonEmptyStr = Field(
        max_length=120, description="A short, engaging title for the explanation."
    )
    summary: NonEmptyStr = Field(description="One or two sentences giving the core idea.")
    explanation: list[NonEmptyStr] = Field(
        min_length=2, max_length=6, description="The main explanation as 2-4 short paragraphs."
    )
    analogy: NonEmptyStr = Field(description="One analogy linking the topic to something familiar.")
    example: NonEmptyStr = Field(description="One concrete real-world example of the topic.")
    key_takeaways: list[NonEmptyStr] = Field(
        min_length=2, max_length=6, description="3-5 short key takeaways."
    )
    follow_up_questions: list[NonEmptyStr] = Field(
        min_length=2, max_length=5, description="3 follow-up questions a curious learner might ask."
    )


class Explanation(ApiModel):
    """The response body. Serialised in camelCase to match the Angular `Explanation` interface."""

    topic: str
    style: ExplanationStyle
    title: str
    summary: str
    explanation: list[str]
    analogy: str
    example: str
    key_takeaways: list[str]
    follow_up_questions: list[str]
    source: Literal["llm"] = "llm"
    model: str = Field(description="The local Ollama model that wrote this.")
    # Phase 5, Stage 4 (absent/null/false unless memory was used)
    conversation: ConversationRef | None = None
    follow_up: FollowUpInfo | None = None
    personalised: bool = Field(default=False, description="Whether saved learner preferences shaped it.")
