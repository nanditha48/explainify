"""Shared building blocks for the API schemas."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints
from pydantic.alias_generators import to_camel

# A string that is trimmed and must not be empty after trimming.
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ApiModel(BaseModel):
    """
    Base for everything that crosses the HTTP boundary.

    Python code uses snake_case (`key_takeaways`); the JSON uses camelCase (`keyTakeaways`), which is
    what the Angular models already expect. `populate_by_name` means requests may use either.
    """

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    """Every error the API returns has this shape, so the frontend needs only one error parser."""

    error: ErrorBody
