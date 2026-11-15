"""Statistics and the Markdown report."""

import pytest

from evals.report import build_report, cost_usd
from evals.run import EvalRecord
from evals.stats import mcnemar_exact, percentile, wilson_interval


def test_wilson_interval_known_values() -> None:
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)


def test_wilson_interval_stays_inside_0_and_1() -> None:
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(10, 10)[0] < 1.0  # 10/10 doesn't prove 100%
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)  # very lopsided: significant
    assert mcnemar_exact(5, 4) == 1.0  # balanced: no evidence
    assert mcnemar_exact(3, 9) == mcnemar_exact(9, 3)  # symmetric
    assert mcnemar_exact(2, 10) < 0.05 < mcnemar_exact(4, 9)


def test_percentile() -> None:
    assert percentile([], 50) is None
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5.0], 95) == 5.0


def record(id, correct, strategy="agent", category="lookup", **kw) -> EvalRecord:
    base = dict(
        id=id,
        dataset="sales",
        category=category,
        strategy=strategy,
        provider="p",
        model="m",
        prompt_version="v",
        git_commit="abc",
        correct=correct,
        reason="ok" if correct else "expected 1, got 2",
        result_kind="scalar",
        ran_ok=True,
        steps=1,
        attempts=1,
        blocked=0,
        llm_calls=3,
        input_tokens=1000,
        output_tokens=100,
        latency_ms=2000,
    )
    return EvalRecord(**{**base, **kw})


def write(path, records):
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8")
    return path


def test_cost_needs_pricing_for_the_model() -> None:
    recs = [record("a", True), record("b", True)]
    assert cost_usd(recs, {}) is None
    assert cost_usd(recs, {"m": {"input": 1.0, "output": 10.0}}) == pytest.approx(0.004)


def test_report_sections_and_numbers(tmp_path) -> None:
    base = write(
        tmp_path / "a.jsonl",
        [
            record("q1", True),
            record("q2", True, category="time", attempts=2),
            record("q3", False, category="time"),
        ],
    )
    other = write(
        tmp_path / "b.jsonl",
        [
            record("q1", False, strategy="single"),
            record("q2", False, strategy="single", category="time"),
            record("q3", False, strategy="single", category="time"),
        ],
    )
    report = build_report([base, other], pricing={})
    assert "| agent (m) | 3 | **67%**" in report
    assert "| single (m) | 3 | **0%**" in report
    assert "| time | 50% (1/2) | 0% (0/2) |" in report
    # q1 and q2: only the baseline right; q3: both wrong.
    assert "| single (m) | 3 | 0 | 2 | 0 | 1 | 0.500 |" in report
    assert "| q3 | time | expected 1, got 2 |" in report
    assert "| 33% |" in report  # self-corrected: q2 needed 2 attempts for 1 step
