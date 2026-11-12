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


def test_low_cardinality_text_columns_list_their_values(small_dataset: DatasetInfo) -> None:
    by_name = {c.name: c for c in small_dataset.columns}
    # Most frequent first, ties broken alphabetically.
    assert by_name["city"].top_values == ["Delhi", "Pune", "Mumbai"]
    assert by_name["sales"].top_values is None  # only for text columns


def test_high_cardinality_text_columns_do_not_list_values(store: DatasetStore) -> None:
    rows = "\n".join(f"id{i},{i}" for i in range(50))
    info = store.save_csv("ids.csv", f"code,n\n{rows}\n".encode())
    assert info.columns[0].top_values is None


def test_values_appear_in_prompt(small_dataset: DatasetInfo) -> None:
    from app.prompts.code_generation import describe_dataset

    assert "values (exact spelling): Delhi, Pune, Mumbai" in describe_dataset(small_dataset)


def test_common_missing_markers_are_read_as_missing(store: DatasetStore) -> None:
    csv = b"species,mass,sex\nAdelie,3750,male\nAdelie,NA,NA\nGentoo,N/A,female\nGentoo,4500,\n"
    info = store.save_csv("penguins.csv", csv)
    by_name = {c.name: c for c in info.columns}
    assert by_name["mass"].dtype == "BIGINT"  # not VARCHAR because of "NA"
    assert by_name["mass"].null_percent == 50.0
    assert by_name["sex"].null_percent == 50.0
