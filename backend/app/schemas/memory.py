"""Schemas for /api/memory and /api/conversations (Phase 5, Stage 4), and the memory fields that
explanation and answer responses carry."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import ApiModel

PreferenceKind = Literal["style", "difficulty", "studying", "knowledge_gap", "learning_preference"]
ConversationKind = Literal["explain", "document"]


class SessionCreated(ApiModel):
    session_token: str = Field(description="Keep this: send it as the X-Explainify-Session header. "
                                           "It is shown once and stored on the server only as a hash.")
    memory_enabled: bool
    created_at: datetime


class PreferenceIn(ApiModel):
    kind: PreferenceKind
    value: str = Field(min_length=1, max_length=400)  # cleaned and limited to 200 by the service


class PreferenceUpdate(ApiModel):
    value: str = Field(min_length=1, max_length=400)


class PreferenceOut(ApiModel):
    id: int
    kind: PreferenceKind
    value: str
    created_at: datetime
    updated_at: datetime


class MemorySettings(ApiModel):
    memory_enabled: bool


class MemoryOut(ApiModel):
    memory_enabled: bool = Field(description="Whether saved preferences are used and new ones can be saved.")
    created_at: datetime
    preferences: list[PreferenceOut]
    retention: dict[str, float] = Field(description="conversationHours, sessionDays: idle time before deletion.")


class ConversationIn(ApiModel):
    kind: ConversationKind
    document_id: int | None = Field(default=None, ge=1, description="Required for kind=document.")

    @model_validator(mode="after")
    def _document_for_documents(self) -> "ConversationIn":
        if (self.kind == "document") != (self.document_id is not None):
            raise ValueError("documentId is required for a document conversation, and only for one")
        return self


class TurnOut(ApiModel):
    question: str = Field(description="Exactly what was asked.")
    resolved: str | None = Field(default=None, description="The standalone question or topic used, if different.")
    style: str | None = None
    answer: str
    created_at: datetime


class ConversationOut(ApiModel):
    id: uuid.UUID
    kind: ConversationKind
    document_id: int | None = None
    created_at: datetime
    last_active_at: datetime
    expires_at: datetime
    turns: list[TurnOut] = Field(default_factory=list)


class ConversationRef(ApiModel):
    """On an explanation or answer that is part of a conversation."""
    id: uuid.UUID
    turns: int = Field(description="Turns stored in the conversation after this one.")
    saved: bool = Field(description="False if this turn couldn't be stored (the answer is still valid).")


class FollowUpInfo(ApiModel):
    """How an explanation request was understood in the context of its conversation."""
    original: str = Field(description="Exactly what the learner typed.")
    intent: str | None = Field(
        description="again | simpler | deeper | another_example | previous | compare | reference; "
                    "null = a new topic (the conversation was not used)")
    based_on: list[str] = Field(default_factory=list, description="The earlier topics it refers to.")
