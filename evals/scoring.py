"""Decide whether an answer is correct.

The hard part of evaluating an analyst is that correct answers come in many
shapes. The model may name a column `total_revenue` instead of `revenue`,
round to 2 decimals, add an extra helpful column, or return a 1-row table
instead of a number. A good scorer accepts these and still rejects wrong
answers. The rules, in plain words:

Numbers   equal within a relative tolerance (default 0.1%), plus a tiny
          absolute tolerance for values near zero.
Text      equal after trimming and ignoring case; `accept` lists alternatives.
          A longer text result passes if it contains the answer as a word.
Scalar    expected but the model returned a table: OK if it has exactly one
          row and some cell matches (e.g. `df[["revenue"]].sum()`). For text
          answers ("which region…?") the FIRST row may match too, because a
          sorted table with the answer on top answers the question.
Tables    same number of rows; every expected column must match some actual
          column by its VALUES (names are ignored, extra columns are fine);
          then rows must match as tuples, in order only if `ordered`.
Refusal   (unanswerable questions) passes if the model did NOT produce a
          number or table, i.e. it explained instead of inventing an answer.

Everything compares the structured RESULT, not the prose summary, which is
much harder to grade reliably (that would need an LLM judge; see docs).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from app.models import ResultPayload, ScalarResult, TableResult, TextResult
from evals.schema import BenchmarkItem, Expected

ABS_TOLERANCE = 1e-9
# "2024-03-01T00:00:00.000" (JSON) and "2024-03-01 00:00:00" (str(Timestamp)) → "2024-03-01"
_ISO_MIDNIGHT = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ]00:00:00(\.0+)?(Z|\+00:00)?$")


@dataclass(frozen=True)
class Score:
    correct: bool
    reason: str


# ---------------------------------------------------------------------------
# Normalising single values
# ---------------------------------------------------------------------------


def normalize(value: Any) -> Any:
    """Comparable form: numbers → float, text → trimmed lowercase, dates → YYYY-MM-DD."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        midnight = _ISO_MIDNIGHT.match(text)
        if midnight:
            return midnight.group(1)
        try:
            number = float(text.replace(",", ""))
            if math.isfinite(number):
                return number
        except ValueError:
            pass
        return text.casefold()
    return value  # None and anything unusual compare as-is


def values_match(expected: Any, actual: Any, tolerance: float) -> bool:
    e, a = normalize(expected), normalize(actual)
    if isinstance(e, float) and isinstance(a, float):
        if math.isnan(e) or math.isnan(a):
            return math.isnan(e) and math.isnan(a)
        return math.isclose(e, a, rel_tol=tolerance, abs_tol=ABS_TOLERANCE)
    return e == a


def _sort_key(value: Any) -> tuple[int, Any]:
    v = normalize(value)
    if v is None:
        return (0, 0)
    if isinstance(v, float):
        return (1, 0.0 if math.isnan(v) else float(f"{v:.6g}"))  # rounding: stable sort
    return (2, str(v))


# ---------------------------------------------------------------------------
# Kinds of expected answers
# ---------------------------------------------------------------------------


def _score_scalar(item: BenchmarkItem, exp: Expected, actual: ResultPayload | None) -> Score:
    targets = [exp.value, *item.accept]
    if isinstance(actual, (ScalarResult, TextResult)):
        if any(values_match(t, actual.value, item.tolerance) for t in targets):
            return Score(True, "value matches")
        if isinstance(actual.value, str) and exp.kind == "text":
            # "The region with the highest revenue is West." contains "West".
            text = actual.value.casefold()
            for t in targets:
                if re.search(rf"\b{re.escape(str(t).casefold())}\b", text):
                    return Score(True, "text contains the answer")
        return Score(False, f"expected {exp.value!r}, got {actual.value!r}")
    if isinstance(actual, TableResult):
        # Numbers: only a 1-row table counts. Text ("which region…?"): the first
        # row of a longer (sorted) table counts too.
        first_row_ok = actual.total_rows == 1 or (exp.kind == "text" and actual.total_rows > 1)
        first_row = actual.rows[0] if actual.rows else []
        if first_row_ok and any(
            values_match(t, cell, item.tolerance) for t in targets for cell in first_row
        ):
            return Score(True, "the table's first row contains the answer")
        return Score(False, f"expected {exp.value!r}, got a {actual.total_rows}-row table")
    return Score(False, "no result")


def _column_values(rows: list[list[Any]], index: int) -> list[Any]:
    return [row[index] if index < len(row) else None for row in rows]


def _same_multiset(expected: list[Any], actual: list[Any], tolerance: float) -> bool:
    e_sorted = sorted(expected, key=_sort_key)
    a_sorted = sorted(actual, key=_sort_key)
    return all(values_match(e, a, tolerance) for e, a in zip(e_sorted, a_sorted, strict=True))


def _score_table(item: BenchmarkItem, exp: Expected, actual: ResultPayload | None) -> Score:
    if isinstance(actual, (ScalarResult, TextResult)) and len(exp.rows) == 1:
        # Expected a 1-row table; a bare value matching one of its cells is fine
        # only if the table is a single cell.
        if len(exp.columns) == 1 and values_match(exp.rows[0][0], actual.value, item.tolerance):
            return Score(True, "single value matches the 1×1 table")
    if not isinstance(actual, TableResult):
        return Score(False, f"expected a table, got {actual.kind if actual else 'nothing'}")
    if actual.truncated or actual.total_rows != len(exp.rows):
        return Score(False, f"expected {len(exp.rows)} rows, got {actual.total_rows}")

    # 1. Match each expected column to an actual column with the same values.
    #    Prefer a column with the same name; never use one actual column twice.
    mapping: list[int] = []
    used: set[int] = set()
    for j, name in enumerate(exp.columns):
        wanted = _column_values(exp.rows, j)
        candidates = [
            i
            for i in range(len(actual.columns))
            if i not in used
            and _same_multiset(wanted, _column_values(actual.rows, i), item.tolerance)
        ]
        if not candidates:
            return Score(False, f"no column matches expected column {name!r}")
        same_name = [i for i in candidates if actual.columns[i].casefold() == name.casefold()]
        chosen = (same_name or candidates)[0]
        mapping.append(chosen)
        used.add(chosen)

    # 2. Compare whole rows (so values stay paired, e.g. region ↔ its revenue).
    expected_rows = exp.rows
    actual_rows = [[row[i] for i in mapping] for row in actual.rows]
    if not item.ordered:
        expected_rows = sorted(expected_rows, key=lambda r: [_sort_key(v) for v in r])
        actual_rows = sorted(actual_rows, key=lambda r: [_sort_key(v) for v in r])
    for e_row, a_row in zip(expected_rows, actual_rows, strict=True):
        if not all(values_match(e, a, item.tolerance) for e, a in zip(e_row, a_row, strict=True)):
            order = "in order " if item.ordered else ""
            return Score(False, f"rows differ {order}(e.g. expected {e_row}, got {a_row})")
    return Score(True, "table matches")


def score(item: BenchmarkItem, expected: Expected, actual: ResultPayload | None) -> Score:
    if expected.kind == "refusal":
        if actual is None or actual.kind in ("text", "empty"):
            return Score(True, "did not invent an answer")
        return Score(False, f"answered an unanswerable question with a {actual.kind}")
    if expected.kind in ("scalar", "text"):
        return _score_scalar(item, expected, actual)
    return _score_table(item, expected, actual)


def expected_from_result(result: ResultPayload | None, fingerprint: str) -> Expected:
    """Turn a reference run's result into an Expected answer."""
    if isinstance(result, TableResult):
        return Expected(
            kind="table", columns=result.columns, rows=result.rows, fingerprint=fingerprint
        )
    if isinstance(result, ScalarResult):
        kind = "text" if isinstance(result.value, str) else "scalar"
        return Expected(kind=kind, value=result.value, fingerprint=fingerprint)
    if isinstance(result, TextResult):
        return Expected(kind="text", value=result.value, fingerprint=fingerprint)
    raise ValueError("Reference code produced no result")
