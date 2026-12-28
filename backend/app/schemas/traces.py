"""The public, sanitised shape of an execution trace (GET /api/traces/{trace_id}).

Field names are camelCase like the rest of the API. `meta` is a flat map of safe values whose keys
stay snake_case: they are measurement names (prompt_tokens, attempt), written by the code that
recorded the stage, not API fields."""

from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel

MetaValue = int | float | bool | str | None | list[int | float | bool | str | None]


class SpanError(ApiModel):
    code: str = Field(description="A stable error code (llm_timeout, invalid_output, ...); never a message.")


class SpanOut(ApiModel):
    id: str
    parent_id: str | None = Field(description="The enclosing stage; null for the request itself.")
    name: str = Field(description="What ran, e.g. prompt.construction, llm.attempt, llm.inference.")
    status: Literal["ok", "error", "incomplete"]
    started_at: str = Field(description="ISO 8601, UTC, milliseconds.")
    start_ms: float = Field(description="Milliseconds since the trace started.")
    end_ms: float
    duration_ms: float
    meta: dict[str, MetaValue] = Field(default_factory=dict, description="Safe measurements only.")
    error: SpanError | None = None
    code_ref: str | None = Field(default=None, description="module:qualname of the code that ran.")


class TraceOutcome(ApiModel):
    status: Literal["ok", "error"]
    http_status: int | None
    error_code: str | None = None


class TraceOut(ApiModel):
    trace_id: str
    request_id: str
    operation: str = Field(description="explain | quiz | ask | search | mcp_tool")
    started_at: str
    duration_ms: float
    outcome: TraceOutcome
    spans: list[SpanOut] = Field(description="Only stages that ran, in the order they started.")


class WorkflowEdge(ApiModel):
    source: str
    target: str
    conditional: bool = Field(description="True when a router chooses this edge at run time.")


class WorkflowGraph(ApiModel):
    """The answer workflow's structure, read from the compiled LangGraph graph (not a drawing)."""

    nodes: list[str] = Field(description="Node names, including __start__ and __end__.")
    edges: list[WorkflowEdge]
