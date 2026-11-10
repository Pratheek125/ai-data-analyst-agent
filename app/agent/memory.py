"""Conversation state: what the agent remembers between questions.

What is stored per conversation:
- turns: for each past question, the final summary and, per successful step,
  its goal, final code and result handle (artifact name).
- artifacts: metadata about saved result tables (r1, r2, ...): columns, dtypes,
  row count and a 3-row preview. The data itself is on disk (see artifacts.py).

Deliberately NOT stored: failed attempts and tracebacks (noise that would
mislead later turns) and full result tables (too large for a prompt; the
agent's code can load them as r1, r2, ...).

`ConversationStore` keeps conversations in a dict guarded by a lock. Its
methods (create/get/save/delete) map one-to-one onto the PostgreSQL tables
planned for later, so swapping the storage won't touch the agent loop.
Limitation: memory is lost when the server restarts.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any

from pydantic import BaseModel, Field


class ArtifactRef(BaseModel):
    """A saved result table that later code can use as a variable (e.g. `r3`)."""

    name: str
    source: str  # e.g. 'turn 2, step 1: Total revenue by region'
    columns: list[str]
    dtypes: list[str]
    n_rows: int
    preview_rows: list[list[Any]]


class StepRecord(BaseModel):
    goal: str
    code: str
    artifact: str | None = None
    result_text: str  # short preview, e.g. "value: 42" or "table, 4 rows × 2 columns: ..."


class Turn(BaseModel):
    question: str
    summary: str
    steps: list[StepRecord] = Field(default_factory=list)  # successful steps only


class Conversation(BaseModel):
    id: str
    dataset_id: str
    turns: list[Turn] = Field(default_factory=list)
    # Insertion-ordered (oldest first), which eviction relies on.
    artifacts: dict[str, ArtifactRef] = Field(default_factory=dict)
    next_artifact: int = 1

    def new_artifact_name(self) -> str:
        name = f"r{self.next_artifact}"
        self.next_artifact += 1
        return name


class ConversationNotFoundError(LookupError):
    pass


class ConversationStore:
    def __init__(self) -> None:
        self._conversations: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def create(self, dataset_id: str) -> Conversation:
        conversation = Conversation(id=uuid.uuid4().hex, dataset_id=dataset_id)
        self.save(conversation)
        return conversation

    def get(self, conversation_id: str, dataset_id: str | None = None) -> Conversation:
        """Return a copy, so a request that fails halfway can't leave partial state.

        Raises ConversationNotFoundError if unknown or tied to another dataset.
        """
        with self._lock:
            conversation = self._conversations.get(conversation_id)
        if conversation is None or (dataset_id and conversation.dataset_id != dataset_id):
            raise ConversationNotFoundError(conversation_id)
        return conversation.model_copy(deep=True)

    def save(self, conversation: Conversation) -> None:
        with self._lock:
            self._conversations[conversation.id] = conversation.model_copy(deep=True)

    def delete(self, conversation_id: str) -> Conversation:
        with self._lock:
            conversation = self._conversations.pop(conversation_id, None)
        if conversation is None:
            raise ConversationNotFoundError(conversation_id)
        return conversation


def render_saved_results(conversation: Conversation) -> str:
    """Prompt section listing the preloaded result variables (r1, r2, ...)."""
    if not conversation.artifacts:
        return ""
    lines = ["## Saved results (preloaded as DataFrames)"]
    for ref in conversation.artifacts.values():
        cols = ", ".join(f"{c} ({t})" for c, t in zip(ref.columns, ref.dtypes, strict=False))
        lines.append(f"- {ref.name}: from {ref.source}. {ref.n_rows} rows; columns: {cols}")
        for row in ref.preview_rows:
            lines.append(f"    {row}")
    return "\n".join(lines)
