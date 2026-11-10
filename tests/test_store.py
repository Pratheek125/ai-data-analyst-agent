import pytest

from app.data.store import DatasetNotFoundError, DatasetStore, InvalidDatasetError
from app.models import DatasetInfo


def test_save_csv_profiles_dataset(small_dataset: DatasetInfo) -> None:
    assert small_dataset.n_rows == 5
    assert small_dataset.n_columns == 4
    assert [c.name for c in small_dataset.columns] == ["city", "month", "sales", "returns"]

    by_name = {c.name: c for c in small_dataset.columns}
    assert by_name["sales"].dtype == "BIGINT"  # DuckDB inferred an integer column
    assert by_name["month"].dtype == "DATE"  # ...and a date column
    assert by_name["returns"].null_percent == 20.0  # 1 of 5 values is empty
    assert len(small_dataset.preview) == 5
    assert small_dataset.preview[1]["returns"] is None  # NaN → JSON null


def test_get_and_data_path_roundtrip(store: DatasetStore, small_dataset: DatasetInfo) -> None:
    assert store.get(small_dataset.dataset_id) == small_dataset
    assert store.data_path(small_dataset.dataset_id).name == "data.parquet"


@pytest.mark.parametrize(
    "bad_id",
    ["0" * 32, "../../etc/passwd", "not-a-uuid", ""],
)
def test_unknown_or_malicious_ids_are_not_found(store: DatasetStore, bad_id: str) -> None:
    with pytest.raises(DatasetNotFoundError):
        store.get(bad_id)
    with pytest.raises(DatasetNotFoundError):
        store.data_path(bad_id)


@pytest.mark.parametrize("content", [b"", b"   \n", b"a,b,c\n"])
def test_empty_or_header_only_files_are_rejected(store: DatasetStore, content: bytes) -> None:
    with pytest.raises(InvalidDatasetError):
        store.save_csv("bad.csv", content)
    # A failed upload must not leave a half-written dataset folder behind.
    assert list(store.base_dir.iterdir()) == []
