"""Pydantic models shared across modules and used as API request/response bodies.

Keeping them in one module means the API contract is easy to find and review,
and FastAPI generates accurate OpenAPI docs (http://localhost:8000/docs) from them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, SecretStr, model_validator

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
    # All values of a low-cardinality text column (most frequent first), so
    # generated filters use the exact spelling and case. None for other columns.
    top_values: list[str] | None = None


class DatasetInfo(BaseModel):
    """Metadata about an uploaded dataset. Returned by the upload endpoint."""

    dataset_id: str
    filename: str
    n_rows: int
    n_columns: int
    columns: list[ColumnProfile]
    # A few rows as JSON-safe records, for the UI preview and the LLM prompt.
    preview: list[dict[str, Any]]
    # Security warnings found at upload, e.g. text that looks like prompt injection.
    warnings: list[str] = Field(default_factory=list)
    # When it was uploaded (UTC); uploads are deleted UPLOAD_TTL_HOURS after this.
    created_at: datetime | None = None


# ---------------------------------------------------------------------------
# Execution results
#
# A "discriminated union": the `kind` field tells the client (and Pydantic)
# which shape the result has, so the UI can render each kind appropriately.
# ---------------------------------------------------------------------------


class TableResult(BaseModel):
    kind: Literal["table"] = "table"
    columns: list[str]
    # pandas dtype of each column, e.g. "float64"; shown to the LLM for saved results.
    dtypes: list[str] = Field(default_factory=list)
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
    # True if the full result table was written to Parquet (Phase 2 artifacts).
    result_saved: bool = False
    # True if the code was rejected by the safety policy and never ran (Phase 3).
    blocked: bool = False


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


# ---------------------------------------------------------------------------
# Agent (Phase 2): the step trace returned to the UI
#
#   AgentResponse
#     plan: [PlanStep, ...]            what the agent decided to do
#     steps: [StepTrace, ...]          one per plan step
#       attempts: [Attempt, ...]       each code try: code + execution result
#     summary                          plain-language answer
# ---------------------------------------------------------------------------


class PlanStep(BaseModel):
    goal: str = Field(min_length=1, max_length=500)
    needs_chart: bool = False


class Attempt(BaseModel):
    """One try at writing and running code for a step."""

    number: int
    code: str
    execution: ExecutionResult
    # Why this attempt was retried: "error" (it crashed), "soft" (it ran but the
    # result looks wrong, e.g. empty), or None (accepted).
    problem: Literal["error", "soft"] | None = None
    feedback: str | None = None  # what we told the LLM before the next attempt


class StepTrace(BaseModel):
    index: int
    goal: str
    needs_chart: bool
    status: Literal["succeeded", "failed"]
    attempts: list[Attempt]
    # Which attempt's result is used (1-based), None if the step failed.
    chosen_attempt: int | None = None
    # Name of the saved result (e.g. "r3") that later steps and turns can use.
    artifact: str | None = None


class AgentResponse(BaseModel):
    conversation_id: str
    question: str
    plan: list[PlanStep]
    plan_source: Literal["llm", "fallback", "disabled"]
    steps: list[StepTrace]
    summary: str
    # Set when the summary still mentions numbers not found in the results
    # after one rewrite (see app/agent/grounding.py).
    summary_warning: str | None = None
    success: bool  # at least one step succeeded
    provider: str
    model: str
    usage: TokenUsage
    llm_calls: int
    llm_latency_ms: float
    total_latency_ms: float


class AgentAskRequest(BaseModel):
    dataset_id: str
    question: str = Field(min_length=1, max_length=2000)
    # Omit to start a new conversation; pass the id from the previous response
    # to ask a follow-up question.
    conversation_id: str | None = None


class ConversationTurnView(BaseModel):
    question: str
    summary: str


class ConversationView(BaseModel):
    """What GET /conversations/{id} returns (code and previews stay server-side)."""

    conversation_id: str
    dataset_id: str
    turns: list[ConversationTurnView]
    saved_results: list[str]  # e.g. ["r3", "r4"]


class SqlImportRequest(BaseModel):
    """Import a database table or SELECT query as a dataset (POST /datasets/from-sql)."""

    # SecretStr: the password inside never appears in logs, errors or repr().
    connection_url: SecretStr
    table: str | None = Field(default=None, max_length=200)
    query: str | None = Field(default=None, max_length=20_000)
    name: str | None = Field(default=None, max_length=100)  # display name for the dataset

    @model_validator(mode="after")
    def _exactly_one_source(self) -> SqlImportRequest:
        if bool(self.table) == bool(self.query):
            raise ValueError("Give either a table name or a SELECT query (not both).")
        return self
