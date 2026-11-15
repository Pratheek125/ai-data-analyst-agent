"""Data models for the evaluation benchmark.

    evals/questions.yaml   human-written: question + reference pandas code
          │  build_expected.py runs each reference in the sandbox
          ▼
    evals/expected.json    machine-written: the expected answer for each question

Why reference CODE instead of typing expected answers by hand? Hand-typed
answers drift when a dataset changes and are easy to get wrong; code can be
re-run, reviewed and debugged. A hash of (question, reference, dataset file)
records exactly what each expected answer was built from, so a test can catch
a stale expected.json.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent
QUESTIONS_PATH = EVALS_DIR / "questions.yaml"
EXPECTED_PATH = EVALS_DIR / "expected.json"

# Dataset name → CSV path (relative to the project root).
DATASETS: dict[str, str] = {
    "sales": "data/samples/sales.csv",
    "students": "data/samples/student_marks.csv",
    "weather": "evals/datasets/seattle_weather.csv",
    "penguins": "evals/datasets/penguins.csv",
    "gapminder": "evals/datasets/gapminder.csv",
}

Category = Literal[
    "lookup",  # count / single value / simple filter
    "aggregation",  # sum, mean, ... over the whole table
    "groupby",  # aggregate per group
    "ranking",  # top-n / which is highest
    "time",  # dates, periods, trends
    "missing",  # questions where missing values matter
    "multi_step",  # needs an intermediate result (compare, then drill down)
    "follow_up",  # depends on an earlier question (conversation memory)
    "unanswerable",  # the data can't answer it; the agent should say so
]


class SetupTurn(BaseModel):
    """An earlier question in the same conversation (asked, not scored)."""

    question: str
    reference: str  # used only by the oracle LLM


class BenchmarkItem(BaseModel):
    id: str
    dataset: str
    category: Category
    question: str
    # Reference pandas code that sets `result`. Omitted for unanswerable items.
    reference: str | None = None
    setup: list[SetupTurn] = Field(default_factory=list)
    # Scoring options
    ordered: bool = False  # tables: does row order matter (e.g. "top 5, highest first")?
    tolerance: float = 1e-3  # relative tolerance for numbers (0.1%)
    accept: list[str] = Field(default_factory=list)  # extra acceptable text answers

    @model_validator(mode="after")
    def _check(self) -> BenchmarkItem:
        if self.dataset not in DATASETS:
            raise ValueError(f"{self.id}: unknown dataset {self.dataset!r}")
        if (self.category == "unanswerable") != (self.reference is None):
            raise ValueError(f"{self.id}: only unanswerable items may omit `reference`")
        if self.category == "follow_up" and not self.setup:
            raise ValueError(f"{self.id}: follow_up items need at least one setup turn")
        return self

    def fingerprint(self) -> str:
        """Hash of everything the expected answer depends on."""
        data_bytes = (PROJECT_ROOT / DATASETS[self.dataset]).read_bytes()
        parts = [self.question, self.reference or "", hashlib.sha256(data_bytes).hexdigest()]
        return hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:16]


class Expected(BaseModel):
    """The expected answer, in the same shape the sandbox returns results."""

    kind: Literal["scalar", "text", "table", "refusal"]
    value: Any = None  # scalar / text
    columns: list[str] = Field(default_factory=list)  # table
    rows: list[list[Any]] = Field(default_factory=list)  # table
    fingerprint: str


def load_questions(path: Path = QUESTIONS_PATH) -> list[BenchmarkItem]:
    import yaml

    items = [
        BenchmarkItem.model_validate(raw)
        for raw in yaml.safe_load(path.read_text(encoding="utf-8"))
    ]
    ids = [i.id for i in items]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate question ids: {sorted(duplicates)}")
    return items


def load_expected(path: Path = EXPECTED_PATH) -> dict[str, Expected]:
    import json

    raw = json.loads(path.read_text(encoding="utf-8"))
    return {key: Expected.model_validate(value) for key, value in raw.items()}
