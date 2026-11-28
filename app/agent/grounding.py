"""Check that every number in a summary comes from the computed results.

Why: the summary is written by the LLM, and small models in particular
sometimes invent plausible numbers. A real example from testing with a 7B
local model: the code correctly returned "Mumbai Indians" as the team with
the most IPL wins, and the summary added "10 wins, 9 wins, 8 wins..." that
appear nowhere in the results (the real counts are well over 100).

A prompt rule ("use only numbers from the results") reduces this; this
module VERIFIES it. Every number written in the summary must match a number
in the results (or the question, or the dataset's size), within the summary's
own rounding. If not, the agent asks for a rewrite once, then shows a warning.

It's a heuristic, and deliberately conservative:
- It can miss an invented number that happens to equal some number in the
  results (e.g. a small count that also appears in a table).
- Derived numbers the results don't contain (a difference of two results, a
  ratio) are flagged; the rewrite then avoids them or the user sees a warning.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from app.models import ResultPayload, ScalarResult, TableResult, TextResult

# 1,234.56 / 1234.56 / -3 / 45% ... but not digits inside words like r1, S2021, x2.
_NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])(%?)")


def numbers_in_text(text: str) -> list[tuple[float, int, bool]]:
    """(value, decimals written, is_percent) for each number in `text`."""
    found = []
    for match in _NUMBER_RE.finditer(text):
        written = match.group(0).rstrip("%")
        decimals = len(written.split(".")[1]) if "." in written else 0
        found.append((float(written.replace(",", "")), decimals, match.group(1) == "%"))
    return found


def numbers_in_values(values: Iterable[Any]) -> set[float]:
    """Every number in a collection of result values, including inside strings
    (e.g. "2024-11" contributes 2024 and 11)."""
    out: set[float] = set()
    for value in values:
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            if math.isfinite(value):
                out.add(float(value))
        else:
            out.update(n for n, _, _ in numbers_in_text(str(value)))
    return out


def result_numbers(result: ResultPayload | None) -> set[float]:
    if isinstance(result, TableResult):
        cells = [cell for row in result.rows for cell in row]
        return numbers_in_values([*cells, *result.columns, result.total_rows, len(result.columns)])
    if isinstance(result, (ScalarResult, TextResult)):
        value = result.value
        if isinstance(value, (list, tuple)):
            return numbers_in_values(value)
        if isinstance(value, dict):
            return numbers_in_values([*value.keys(), *value.values()])
        return numbers_in_values([value])
    return set()


def _matches(written: float, decimals: int, percent: bool, known: set[float]) -> bool:
    # A number written with d decimals stands for anything that rounds to it,
    # plus a small relative slack for "about 430,800"-style rounding.
    tolerance = max(0.5 * 10**-decimals, 0.005 * abs(written))
    pool = known | ({100 * k for k in known} if percent else set())  # "45%" ↔ 0.45
    return any(abs(written - k) <= tolerance for k in pool)


def ungrounded_numbers(summary: str, known: set[float]) -> list[str]:
    """Numbers written in `summary` that don't match any known number."""
    bad = []
    for match, (value, decimals, percent) in zip(
        _NUMBER_RE.finditer(summary), numbers_in_text(summary), strict=True
    ):
        if not _matches(value, decimals, percent, known):
            bad.append(match.group(0))
    return list(dict.fromkeys(bad))  # unique, in order


def feedback(bad: list[str]) -> str:
    return (
        "Your summary contains numbers that do not appear in the step results: "
        + ", ".join(bad)
        + ". Rewrite the summary using ONLY numbers that appear in the results. "
        "If the results don't contain a number (for example a count), don't state one."
    )
