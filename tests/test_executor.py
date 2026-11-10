"""Tests for the subprocess executor. These really launch a child Python
process, so each takes a fraction of a second."""

import json

import pytest

from app.data.store import DatasetStore
from app.executor.sandbox import CodeExecutor
from app.models import DatasetInfo, ScalarResult, TableResult, TextResult


@pytest.fixture
def run(executor: CodeExecutor, store: DatasetStore, small_dataset: DatasetInfo):
    """Run code against the small test dataset."""
    path = store.data_path(small_dataset.dataset_id)
    return lambda code: executor.run(code, path)


def test_scalar_result(run) -> None:
    out = run("result = df['sales'].sum()")
    assert out.success, out.error
    assert out.result == ScalarResult(value=1000)


def test_groupby_series_becomes_table_with_index_as_column(run) -> None:
    out = run("result = df.groupby('city')['sales'].sum().sort_values(ascending=False)")
    assert out.success, out.error
    assert isinstance(out.result, TableResult)
    assert out.result.columns == ["city", "sales"]
    assert out.result.rows == [["Delhi", 450], ["Mumbai", 300], ["Pune", 250]]


def test_filtered_dataframe_does_not_get_index_column(run) -> None:
    out = run("result = df[df['sales'] > 150][['city', 'sales']]")
    assert isinstance(out.result, TableResult)
    assert out.result.columns == ["city", "sales"]


def test_date_columns_are_datetimes(run) -> None:
    out = run("result = int(df['month'].dt.month.max())")
    assert out.success, out.error
    assert out.result == ScalarResult(value=2)


def test_large_tables_are_truncated(store: DatasetStore, small_dataset: DatasetInfo) -> None:
    executor = CodeExecutor(max_result_rows=2)
    out = executor.run("result = df", store.data_path(small_dataset.dataset_id))
    assert isinstance(out.result, TableResult)
    assert len(out.result.rows) == 2
    assert out.result.total_rows == 5
    assert out.result.truncated


def test_string_result_is_text(run) -> None:
    out = run("result = 'This dataset has no profit column.'")
    assert out.result == TextResult(value="This dataset has no profit column.")


def test_plotly_figure_is_returned_as_json(run) -> None:
    out = run("result = df\nfig = px.bar(df, x='city', y='sales')")
    assert out.success, out.error
    assert out.chart_json is not None
    assert "data" in json.loads(out.chart_json)


def test_print_output_is_captured_separately(run) -> None:
    out = run("print('debug info')\nresult = 1")
    assert out.success
    assert out.stdout.strip() == "debug info"
    assert out.result == ScalarResult(value=1)


def test_runtime_error_returns_clean_traceback(run) -> None:
    out = run("x = 1\nresult = df['no_such_column']")
    assert not out.success
    assert "KeyError" in out.error
    assert 'File "<analysis>", line 2' in out.error
    # Only frames from the generated code; no pandas internals.
    assert "site-packages" not in out.error


def test_syntax_error_is_reported(run) -> None:
    out = run("result = (")
    assert not out.success
    assert "SyntaxError" in out.error


def test_infinite_loop_times_out(store: DatasetStore, small_dataset: DatasetInfo) -> None:
    executor = CodeExecutor(timeout_seconds=2)
    out = executor.run("while True:\n    pass", store.data_path(small_dataset.dataset_id))
    assert not out.success
    assert "timed out" in out.error


def test_memory_limit_is_enforced(run) -> None:
    out = run("big = [0] * (10 ** 10)")  # ~80 GB list
    assert not out.success
    assert "MemoryError" in out.error


def test_api_keys_are_not_visible_to_generated_code(run, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    out = run("import os\nresult = os.environ.get('OPENAI_API_KEY', 'absent')")
    assert out.result == TextResult(value="absent")


def test_missing_result_variable_adds_note(run) -> None:
    out = run("x = 1")
    assert out.success
    assert "did not set a `result`" in out.stdout
