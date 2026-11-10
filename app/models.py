"""Pydantic models shared across modules and used as API request/response bodies.

Keeping them in one module means the API contract is easy to find and review,
and FastAPI generates accurate OpenAPI docs (http://localhost:8000/docs) from them.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class ColumnProfile(BaseModel):
    """Summary statistics for one column (computed with DuckDB's SUMMARIZE)."""

    name: str
    dtype: str
    null_percent: float | None = None
    approx_unique: int | None = None
    min: str | None = None
    max: str | None = None


class DatasetInfo(BaseModel):
    """Metadata about an uploaded dataset. Returned by the upload endpoint."""

    dataset_id: str
    filename: str
    n_rows: int
    n_columns: int
    columns: list[ColumnProfile]
    # A few rows as JSON-safe records, for the UI preview and the LLM prompt.
    preview: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Execution results
#
# A "discriminated union": the `kind` field tells the client (and Pydantic)
# which shape the result has, so the UI can render each kind appropriately.
# ---------------------------------------------------------------------------


class TableResult(BaseModel):
    kind: Literal["table"] = "table"
    columns: list[str]
    rows: list[list[Any]]
    total_rows: int
    truncated: bool


class ScalarResult(BaseModel):
    kind: Literal["scalar"] = "scalar"
    value: Any


class TextResult(BaseModel):
    kind: Literal["text"] = "text"
    value: str


class EmptyResult(BaseModel):
    kind: Literal["empty"] = "empty"


ResultPayload = Annotated[
    TableResult | ScalarResult | TextResult | EmptyResult,
    Field(discriminator="kind"),
]


class ExecutionResult(BaseModel):
    """Outcome of running generated code in the sandbox."""

    success: bool
    result: ResultPayload | None = None
    # Plotly figure serialised with fig.to_json(); None if no chart was made.
    chart_json: str | None = None
    stdout: str = ""
    error: str | None = None
    duration_ms: float


# ---------------------------------------------------------------------------
# Ask endpoint
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    dataset_id: str
    question: str = Field(min_length=1, max_length=2000)


class TokenUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class AskResponse(BaseModel):
    """Everything the UI needs to show an answer, plus data for debugging and evaluation."""

    question: str
    code: str
    execution: ExecutionResult
    provider: str
    model: str
    usage: TokenUsage
    llm_latency_ms: float
    total_latency_ms: float
