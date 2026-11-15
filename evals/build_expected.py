"""Generate evals/expected.json by running every reference solution.

    python -m evals.build_expected            # (re)build, print a review table
    python -m evals.build_expected --check    # only verify expected.json is up to date

Reference code runs through the SAME CodeExecutor (policy + sandbox
serialisation) as the agent's code, so expected and actual answers have
exactly the same shape. That removes a whole class of "the scorer and the
app disagree about formatting" bugs.

Every reference must succeed, produce a result, and (for tables) stay small
(≤ 50 rows), so answers can be compared reliably and reviewed by eye.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from app.data.store import DatasetStore
from app.executor.sandbox import CodeExecutor
from app.models import TableResult
from evals.schema import (
    DATASETS,
    EXPECTED_PATH,
    PROJECT_ROOT,
    Expected,
    load_expected,
    load_questions,
)
from evals.scoring import expected_from_result

MAX_EXPECTED_ROWS = 50


def stale_items() -> list[str]:
    """Ids whose expected answer is missing or out of date."""
    try:
        expected = load_expected()
    except FileNotFoundError:
        expected = {}
    return [
        item.id
        for item in load_questions()
        if item.id not in expected or expected[item.id].fingerprint != item.fingerprint()
    ]


def build() -> dict[str, Expected]:
    items = load_questions()
    with tempfile.TemporaryDirectory() as tmp:
        store = DatasetStore(Path(tmp))
        data_paths = {
            name: store.data_path(
                store.save_csv(Path(rel).name, (PROJECT_ROOT / rel).read_bytes()).dataset_id
            )
            for name, rel in DATASETS.items()
        }
        executor = CodeExecutor(timeout_seconds=30, max_result_rows=MAX_EXPECTED_ROWS + 1)

        expected: dict[str, Expected] = {}
        problems: list[str] = []
        for item in items:
            if item.reference is None:
                expected[item.id] = Expected(kind="refusal", fingerprint=item.fingerprint())
                continue
            # Setup turns must run too (the oracle replays them).
            for turn in item.setup:
                out = executor.run(turn.reference, data_paths[item.dataset])
                if not out.success:
                    problems.append(f"{item.id} (setup): {out.error}")
            out = executor.run(item.reference, data_paths[item.dataset])
            if not out.success or out.result is None or out.result.kind == "empty":
                problems.append(f"{item.id}: {out.error or 'no result'}")
                continue
            if isinstance(out.result, TableResult) and out.result.total_rows > MAX_EXPECTED_ROWS:
                problems.append(
                    f"{item.id}: {out.result.total_rows} rows (max {MAX_EXPECTED_ROWS})"
                )
                continue
            expected[item.id] = expected_from_result(out.result, item.fingerprint())

    if problems:
        raise SystemExit("Reference solutions failed:\n" + "\n".join(problems))
    return expected


def preview(exp: Expected) -> str:
    if exp.kind == "table":
        head = ", ".join(str(r) for r in exp.rows[:3])
        more = f" … ({len(exp.rows)} rows)" if len(exp.rows) > 3 else ""
        return f"table {exp.columns}: {head}{more}"
    return f"{exp.kind}: {exp.value!r}" if exp.kind != "refusal" else "refusal"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only verify freshness")
    args = parser.parse_args(argv)

    if args.check:
        stale = stale_items()
        if stale:
            print(f"expected.json is stale for: {', '.join(stale)}")
            print("Rebuild with: python -m evals.build_expected")
            return 1
        print("expected.json is up to date.")
        return 0

    expected = build()
    EXPECTED_PATH.write_text(
        json.dumps({k: v.model_dump() for k, v in expected.items()}, indent=1, default=str) + "\n",
        encoding="utf-8",
    )
    for item_id, exp in expected.items():
        print(f"{item_id:14} {preview(exp)[:150]}")
    print(f"\nWrote {len(expected)} expected answers to {EXPECTED_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
