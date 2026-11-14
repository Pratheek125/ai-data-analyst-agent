"""Conversation state: what the agent remembers between questions.

What is stored per conversation:
- turns: for each past question, the final summary and, per successful step,
  its goal, final code and result handle (artifact name).
- artifacts: metadata about saved result tables (r1, r2, ...): columns, dtypes,
  row count and a 3-row preview. The data itself is on disk (see artifacts.py).

Deliberately NOT stored: failed attempts and tracebacks (noise that would
mislead later turns) and full result tables (too large for a prompt; the
agent's code can load them as r1, r2, ...).

`ConversationStore` keeps conversations in a dict guarded by a lock (lost
on restart; fine for local use and tests). `SqlConversationStore`
(sql_store.py) has the same methods and persists to PostgreSQL when
DATABASE_URL is set, so the storage can change without touching the agent.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any

from pydantic import BaseModel, Field

from app.security.injection import wrap_untrusted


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

    def delete_for_dataset(self, dataset_id: str) -> int:
        """Forget every conversation about a dataset (when the dataset is deleted)."""
        with self._lock:
            ids = [cid for cid, c in self._conversations.items() if c.dataset_id == dataset_id]
            for cid in ids:
                del self._conversations[cid]
        return len(ids)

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
    lines = []
    for ref in conversation.artifacts.values():
        cols = ", ".join(f"{c} ({t})" for c, t in zip(ref.columns, ref.dtypes, strict=False))
        lines.append(f"- {ref.name}: from {ref.source}. {ref.n_rows} rows; columns: {cols}")
        for row in ref.preview_rows:
            lines.append(f"    {row}")
    # Names and preview values come from the data: untrusted.
    return "## Saved results (preloaded as DataFrames)\n" + wrap_untrusted("\n".join(lines))


# ---------------------------------------------------------------------------
# Rendering the history into the prompt, within a token budget
# ---------------------------------------------------------------------------

# Rough rule of thumb for English + code: ~4 characters per token. Exact counts
# need each provider's tokenizer; an estimate is enough for a safety budget.
CHARS_PER_TOKEN = 4
MAX_SUMMARY_CHARS = 600
MAX_CODE_CHARS = 800


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _first_sentence(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split()).lstrip("*# ")
    for end in (". ", "! ", "? "):
        if end in flat:
            flat = flat[: flat.index(end) + 1]
            break
    return _clip(flat, limit)


def _render_full(number: int, turn: Turn, live_artifacts: set[str]) -> str:
    lines = [
        f"Turn {number}",
        f"Q: {turn.question}",
        f"Answer: {_clip(turn.summary, MAX_SUMMARY_CHARS)}",
    ]
    if turn.steps:
        lines.append("Steps:")
    for step in turn.steps:
        if step.artifact and step.artifact in live_artifacts:
            outcome = f"saved as {step.artifact}"
        elif step.artifact:
            outcome = "result no longer saved"
        else:
            outcome = step.result_text.splitlines()[0]
        lines.append(f"- {step.goal} → {outcome}")
        lines.append(f"```python\n{_clip(step.code, MAX_CODE_CHARS)}\n```")
    return "\n".join(lines)


def _compose(conversation: Conversation, first: int, n_full: int) -> str:
    turns = conversation.turns
    live = set(conversation.artifacts)
    split = len(turns) - n_full  # turns[first:split] condensed, turns[split:] in full
    parts: list[str] = []
    if first > 0:
        parts.append(f"({first} earlier turn(s) omitted)")
    condensed = [
        f"- Turn {i + 1}: Q: {_clip(turns[i].question, 160)} "
        f"→ A: {_first_sentence(turns[i].summary)}"
        for i in range(first, split)
    ]
    if condensed:
        parts.append("Earlier turns (condensed):\n" + "\n".join(condensed))
    parts += [_render_full(i + 1, turns[i], live) for i in range(split, len(turns))]
    # Summaries were written from data and could carry injected text forward.
    return "## Conversation so far (oldest first)\n" + wrap_untrusted("\n\n".join(parts))


def render_history(conversation: Conversation, full_turns: int, token_budget: int) -> str:
    """Conversation history for prompts, trimmed to fit `token_budget`.

    Strategy (cheapest information loss first):
    1. The last `full_turns` turns are shown in full (question, summary, final
       code, saved-result names); older turns get one line each.
    2. While over budget, show fewer turns in full (down to just the latest).
    3. Then drop the oldest condensed turns.
    The latest turn is always kept, because follow-ups mostly refer to it.
    """
    turns = conversation.turns
    if not turns:
        return ""
    first, n_full = 0, min(full_turns, len(turns))
    while True:
        text = _compose(conversation, first, n_full)
        if estimate_tokens(text) <= token_budget:
            return text
        if n_full > 1:
            n_full -= 1
        elif first < len(turns) - n_full:
            first += 1
        else:
            return text  # just the latest turn; its fields are already clipped
