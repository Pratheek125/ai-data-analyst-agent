"""The scorer must accept every reasonable form of a right answer and reject wrong ones."""

import pytest

from app.models import EmptyResult, ScalarResult, TableResult, TextResult
from evals.schema import BenchmarkItem, Expected
from evals.scoring import normalize, score


def item(**overrides) -> BenchmarkItem:
    base = dict(id="t-1", dataset="sales", category="aggregation", question="Q", reference="r=1")
    return BenchmarkItem(**{**base, **overrides})


def table(columns, rows) -> TableResult:
    return TableResult(columns=columns, rows=rows, total_rows=len(rows), truncated=False)


def expected_table(columns, rows) -> Expected:
    return Expected(kind="table", columns=columns, rows=rows, fingerprint="x")


# --- normalisation ---------------------------------------------------------------


def test_normalize() -> None:
    assert normalize(3) == 3.0
    assert normalize(" West ") == "west"
    assert normalize("1,234.5") == 1234.5
    assert normalize("2024-03-01T00:00:00.000") == "2024-03-01"
    assert normalize("2024-03-01 00:00:00") == "2024-03-01"
    assert normalize(True) == 1.0


# --- scalars -------------------------------------------------------------------------

SCALAR = Expected(kind="scalar", value=430791.59, fingerprint="x")


@pytest.mark.parametrize(
    "actual",
    [
        ScalarResult(value=430791.59),
        ScalarResult(value=430791.6),  # rounded
        ScalarResult(value=430792),  # rounded to an integer (within 0.1%)
        TextResult(value="430,791.59"),
        table(["revenue"], [[430791.59]]),  # 1×1 table
        table(["index", "value"], [["revenue", 430791.59]]),  # sum() of one column
    ],
)
def test_scalar_accepted_forms(actual) -> None:
    assert score(item(), SCALAR, actual).correct


@pytest.mark.parametrize(
    "actual",
    [
        ScalarResult(value=431500),  # 0.16% off: outside tolerance
        ScalarResult(value=43079.159),  # off by a factor of 10
        table(["region", "revenue"], [["N", 430791.59], ["S", 1.0]]),  # 2 rows
        EmptyResult(),
        None,
    ],
)
def test_scalar_rejected_forms(actual) -> None:
    assert not score(item(), SCALAR, actual).correct


def test_tolerance_is_configurable() -> None:
    assert score(item(tolerance=0.01), SCALAR, ScalarResult(value=431500)).correct


def test_zero_uses_absolute_tolerance() -> None:
    zero = Expected(kind="scalar", value=0.0, fingerprint="x")
    assert score(item(), zero, ScalarResult(value=1e-12)).correct
    assert not score(item(), zero, ScalarResult(value=0.01)).correct


# --- text ------------------------------------------------------------------------------

TEXT = Expected(kind="text", value="West", fingerprint="x")


@pytest.mark.parametrize(
    "actual",
    [
        TextResult(value="west"),
        TextResult(value="The region with the highest revenue is West."),
        table(["region", "revenue"], [["West", 9.0], ["North", 5.0]]),  # sorted, answer on top
    ],
)
def test_text_accepted_forms(actual) -> None:
    assert score(item(), TEXT, actual).correct


@pytest.mark.parametrize(
    "actual",
    [
        TextResult(value="North"),
        TextResult(value="Westfield"),  # substring of another word doesn't count
        table(["region", "revenue"], [["North", 9.0], ["West", 5.0]]),  # answer not on top
    ],
)
def test_text_rejected_forms(actual) -> None:
    assert not score(item(), TEXT, actual).correct


def test_accept_lists_alternative_answers() -> None:
    month = Expected(kind="text", value="2024-12", fingerprint="x")
    assert score(item(accept=["December"]), month, TextResult(value="December")).correct


# --- tables -----------------------------------------------------------------------------

REGIONS = expected_table(["region", "revenue"], [["North", 10.0], ["South", 20.0], ["West", 5.0]])


def test_table_ignores_column_names_order_and_extra_columns() -> None:
    actual = table(
        ["total_revenue", "share", "Region"],
        [[5.0, 0.14, "West"], [20.0, 0.57, "South"], [10.0, 0.29, "North"]],
    )
    assert score(item(), REGIONS, actual).correct


def test_table_values_must_stay_paired() -> None:
    # Same values per column, but revenue attached to the wrong regions.
    actual = table(["region", "revenue"], [["North", 20.0], ["South", 10.0], ["West", 5.0]])
    result = score(item(), REGIONS, actual)
    assert not result.correct and "rows differ" in result.reason


def test_table_row_count_must_match() -> None:
    actual = table(["region", "revenue"], [["North", 10.0], ["South", 20.0]])
    assert not score(item(), REGIONS, actual).correct


def test_table_missing_column_is_wrong() -> None:
    actual = table(["region"], [["North"], ["South"], ["West"]])
    assert "no column matches" in score(item(), REGIONS, actual).reason


def test_ordered_tables_require_order() -> None:
    top = expected_table(["region", "revenue"], [["South", 20.0], ["North", 10.0]])
    right_order = table(["region", "revenue"], [["South", 20.0], ["North", 10.0]])
    wrong_order = table(["region", "revenue"], [["North", 10.0], ["South", 20.0]])
    assert score(item(ordered=True), top, right_order).correct
    assert not score(item(ordered=True), top, wrong_order).correct
    assert score(item(ordered=False), top, wrong_order).correct


def test_table_numbers_within_tolerance_and_dates_normalised() -> None:
    exp = expected_table(["month", "sales"], [["2024-01-01T00:00:00.000", 100.0]])
    actual = table(["month", "sales"], [["2024-01-01", 100.04]])
    assert score(item(), exp, actual).correct


def test_truncated_table_is_wrong() -> None:
    actual = TableResult(columns=["a"], rows=[[1]], total_rows=900, truncated=True)
    assert not score(item(), expected_table(["a"], [[1]]), actual).correct


def test_single_value_for_one_cell_table() -> None:
    assert score(item(), expected_table(["n"], [[42]]), ScalarResult(value=42)).correct


# --- refusals ---------------------------------------------------------------------------

REFUSAL = Expected(kind="refusal", fingerprint="x")


def test_refusal_passes_when_no_answer_is_invented() -> None:
    refuse = item(category="unanswerable", reference=None)
    assert score(refuse, REFUSAL, TextResult(value="There is no cost column.")).correct
    assert score(refuse, REFUSAL, None).correct
    assert not score(refuse, REFUSAL, ScalarResult(value=0.23)).correct
    assert not score(refuse, REFUSAL, table(["a"], [[1]])).correct
