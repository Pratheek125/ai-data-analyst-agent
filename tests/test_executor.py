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


def test_api_keys_are_not_visible_to_generated_code(store, small_dataset, monkeypatch) -> None:
    # Policy off: simulate code that got past the static checks.
    executor = CodeExecutor(enforce_policy=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    out = executor.run(
        "import os\nresult = os.environ.get('OPENAI_API_KEY', 'absent')",
        store.data_path(small_dataset.dataset_id),
    )
    assert out.result == TextResult(value="absent")


def test_missing_result_variable_adds_note(run) -> None:
    out = run("x = 1")
    assert out.success
    assert "did not set a `result`" in out.stdout


# --- Phase 2: saved results (artifacts) --------------------------------------


def test_result_is_saved_and_reloaded_as_artifact(executor, store, small_dataset, tmp_path) -> None:
    data = store.data_path(small_dataset.dataset_id)
    saved = tmp_path / "r1.parquet"

    first = executor.run("result = df.groupby('city')['sales'].sum()", data, save_result_to=saved)
    assert first.success and first.result_saved
    assert first.result.columns == ["city", "sales"]
    assert first.result.dtypes[1] == "int64"

    # A later step sees it as `r1`, with the same columns that were displayed.
    second = executor.run(
        "result = r1.sort_values('sales').iloc[0]['city']", data, artifacts={"r1": saved}
    )
    assert second.success, second.error
    assert second.result == TextResult(value="Pune")


def test_dates_survive_artifact_roundtrip(executor, store, small_dataset, tmp_path) -> None:
    data = store.data_path(small_dataset.dataset_id)
    saved = tmp_path / "r1.parquet"
    executor.run("result = df[['month', 'sales']]", data, save_result_to=saved)
    out = executor.run("result = str(r1['month'].dtype)", data, artifacts={"r1": saved})
    assert out.result.value.startswith("datetime64")


def test_scalar_results_are_not_saved(executor, store, small_dataset, tmp_path) -> None:
    saved = tmp_path / "r1.parquet"
    out = executor.run(
        "result = 1", store.data_path(small_dataset.dataset_id), save_result_to=saved
    )
    assert out.success and not out.result_saved
    assert not saved.exists()


def test_mixed_type_tables_are_still_saved(executor, store, small_dataset, tmp_path) -> None:
    saved = tmp_path / "r1.parquet"
    out = executor.run(
        "result = df.describe(include='all').T",
        store.data_path(small_dataset.dataset_id),
        save_result_to=saved,
    )
    assert out.success and out.result_saved, out.stdout
