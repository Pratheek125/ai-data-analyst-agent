"""DatasetStore: ingest uploaded CSVs and describe them.

Upload flow:
    raw CSV bytes
      → DuckDB `read_csv` (fast, auto-detects delimiter, header and column types)
      → saved as Parquet  (typed, compressed, quick to load in the sandbox)
      → profiled with DuckDB `SUMMARIZE` (min/max/null%/distinct per column)
      → metadata saved as JSON next to the Parquet file

On-disk layout:
    uploads/<dataset_id>/data.parquet
    uploads/<dataset_id>/meta.json
    uploads/<dataset_id>/conversations/...   (saved results, see app/agent/artifacts.py)

Everything about a dataset lives under its folder, so deleting the folder
deletes the upload AND everything derived from it (Phase 3 expiry).

Why convert to Parquet instead of keeping the CSV? The sandbox must reload the
data on every question. Parquet keeps the column types DuckDB inferred (dates
stay dates), so the schema shown to the LLM matches the `df` its code receives.

The `dataset_id` is a random UUID we generate, and is checked against a strict
regex before it is ever used in a path, which prevents path-traversal attacks
like dataset_id="../../etc".
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from app.models import ColumnProfile, DatasetInfo
from app.security.injection import INJECTION_PATTERN, find_injection

_DATASET_ID_RE = re.compile(r"^[0-9a-f]{32}$")
PREVIEW_ROWS = 5
# Strings that mean "missing" in common exports (R writes NA, Excel #N/A, ...).
# DuckDB only treats empty cells as NULL by default, so a numeric column with
# "NA" in it would be read as text. Same idea as pandas' default na_values.
# Trade-off: a real value spelled exactly like these (e.g. the country code
# "NA" for Namibia) also becomes missing, which is what pandas does too.
MISSING_MARKERS = ["", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "#N/A"]
# Text columns with at most this many distinct values get their values listed
# in the profile, so the LLM filters on "North", not "north" or "N".
MAX_TOP_VALUES = 20


class DatasetNotFoundError(LookupError):
    pass


class InvalidDatasetError(ValueError):
    """The upload could not be parsed as a usable CSV."""


class DatasetStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ write

    def save_csv(self, filename: str, content: bytes) -> DatasetInfo:
        """Validate, convert and profile an uploaded CSV. Returns its metadata."""
        if not content.strip():
            raise InvalidDatasetError("The uploaded file is empty.")
        # DuckDB reads from a path, so write the bytes to a temp file first.
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp.write(content)
            source = Path(tmp.name)
        try:
            return self._create(filename, source, "csv")
        finally:
            source.unlink(missing_ok=True)

    def save_dataframe(
        self, filename: str, frame: pd.DataFrame, warnings: list[str] | None = None
    ) -> DatasetInfo:
        """Store a DataFrame (e.g. a database query result) as a dataset.

        It goes through the same Parquet + profiling + injection scan as a CSV,
        so everything downstream treats it identically.
        """
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            source = Path(tmp.name)
        try:
            frame.to_parquet(source, index=False)
            return self._create(filename, source, "parquet", warnings or [])
        finally:
            source.unlink(missing_ok=True)

    def _create(
        self, filename: str, source: Path, kind: str, extra_warnings: list[str] | None = None
    ) -> DatasetInfo:
        dataset_id = uuid.uuid4().hex
        dataset_dir = self.base_dir / dataset_id
        dataset_dir.mkdir(parents=True)
        try:
            info = self._ingest(dataset_id, filename, source, kind, dataset_dir)
        except Exception:
            # Don't leave half-written datasets behind.
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise
        info.warnings = [*(extra_warnings or []), *info.warnings]
        info.created_at = datetime.now(UTC)
        (dataset_dir / "meta.json").write_text(info.model_dump_json(indent=2), encoding="utf-8")
        return info

    def delete(self, dataset_id: str) -> None:
        """Delete a dataset and everything derived from it (saved results too)."""
        directory = self._dataset_dir(dataset_id)
        if not directory.exists():
            raise DatasetNotFoundError(dataset_id)
        shutil.rmtree(directory)

    def list_ids(self) -> list[str]:
        return [p.name for p in self.base_dir.iterdir() if _DATASET_ID_RE.fullmatch(p.name)]

    def created_at(self, dataset_id: str) -> datetime:
        """Upload time; falls back to the folder's modification time for older uploads."""
        directory = self._dataset_dir(dataset_id)
        try:
            info = self.get(dataset_id)
            if info.created_at is not None:
                return info.created_at
        except (DatasetNotFoundError, ValueError):
            pass  # half-written or unreadable: judge by the folder's age
        return datetime.fromtimestamp(directory.stat().st_mtime, tz=UTC)

    def _ingest(
        self, dataset_id: str, filename: str, source: Path, kind: str, dataset_dir: Path
    ) -> DatasetInfo:
        con = duckdb.connect()  # in-memory database, discarded afterwards
        try:
            try:
                if kind == "csv":
                    rel = con.read_csv(str(source), na_values=MISSING_MARKERS)
                else:
                    rel = con.read_parquet(str(source))
                rel.create_view("data")
                n_rows: int = con.sql("SELECT COUNT(*) FROM data").fetchall()[0][0]
            except duckdb.Error as exc:
                raise InvalidDatasetError(f"Could not read the data: {exc}") from exc

            if n_rows == 0:
                raise InvalidDatasetError(
                    "The CSV has a header but no data rows."
                    if kind == "csv"
                    else "The query returned no rows."
                )

            con.sql("SELECT * FROM data").write_parquet(str(dataset_dir / "data.parquet"))

            columns = self._profile(con)
            preview_df = con.sql(f"SELECT * FROM data LIMIT {PREVIEW_ROWS}").df()
            # to_json → json.loads turns NaN into null and timestamps into ISO
            # strings, so the preview is always valid JSON.
            preview: list[dict[str, Any]] = json.loads(
                preview_df.to_json(orient="records", date_format="iso")
            )
            warnings = self._scan_for_injection(con, columns)
        finally:
            con.close()

        return DatasetInfo(
            dataset_id=dataset_id,
            filename=filename,
            n_rows=n_rows,
            n_columns=len(columns),
            columns=columns,
            preview=preview,
            warnings=warnings,
        )

    @staticmethod
    def _scan_for_injection(
        con: duckdb.DuckDBPyConnection, columns: list[ColumnProfile]
    ) -> list[str]:
        """Warn about text that looks like instructions to an AI (prompt injection).

        Scans column names and EVERY value of every text column (not just the
        preview), because any cell can reach the model later inside a result.
        Flagged data is still usable; it's treated as data only.
        """
        warnings: list[str] = []
        for col in columns:
            snippet = find_injection(col.name)
            if snippet:
                warnings.append(f"Column name '{col.name}' looks like an instruction to an AI.")
            if col.dtype != "VARCHAR":
                continue
            quoted = '"' + col.name.replace('"', '""') + '"'
            rows = con.execute(
                f"SELECT {quoted} FROM data WHERE regexp_matches({quoted}, ?, 'i') LIMIT 1",
                [INJECTION_PATTERN],
            ).fetchall()
            if rows:
                example = find_injection(str(rows[0][0])) or "suspicious text"
                warnings.append(
                    f"Column '{col.name}' contains text that looks like instructions to an AI "
                    f'(e.g. "{example[:60]}"). It will be treated strictly as data.'
                )
        return warnings

    @staticmethod
    def _profile(con: duckdb.DuckDBPyConnection) -> list[ColumnProfile]:
        """One row of stats per column, via DuckDB's built-in SUMMARIZE."""
        summary = con.sql("SUMMARIZE data").df()
        profiles: list[ColumnProfile] = []
        for row in summary.to_dict(orient="records"):
            null_pct = row.get("null_percentage")
            profiles.append(
                ColumnProfile(
                    name=str(row["column_name"]),
                    dtype=str(row["column_type"]),
                    null_percent=_to_float(null_pct),
                    approx_unique=_to_int(row.get("approx_unique")),
                    min=_short_str(row.get("min")),
                    max=_short_str(row.get("max")),
                )
            )
        for profile in profiles:
            if profile.dtype == "VARCHAR" and (profile.approx_unique or 0) <= MAX_TOP_VALUES + 10:
                profile.top_values = _exact_values(con, profile.name)
        return profiles

    # ------------------------------------------------------------------- read

    def get(self, dataset_id: str) -> DatasetInfo:
        meta_path = self._dataset_dir(dataset_id) / "meta.json"
        if not meta_path.exists():
            raise DatasetNotFoundError(dataset_id)
        return DatasetInfo.model_validate_json(meta_path.read_text(encoding="utf-8"))

    def data_path(self, dataset_id: str) -> Path:
        path = self._dataset_dir(dataset_id) / "data.parquet"
        if not path.exists():
            raise DatasetNotFoundError(dataset_id)
        return path

    def _dataset_dir(self, dataset_id: str) -> Path:
        if not _DATASET_ID_RE.fullmatch(dataset_id):
            # Same error as "missing", so we don't reveal anything about the filesystem.
            raise DatasetNotFoundError(dataset_id)
        return self.base_dir / dataset_id


def _exact_values(con: duckdb.DuckDBPyConnection, column: str) -> list[str] | None:
    """Distinct values of a text column, most frequent first; None if too many.

    approx_unique from SUMMARIZE is an estimate, so we confirm with an exact query.
    The column name is quoted as an SQL identifier ("" escapes a quote inside it).
    """
    quoted = '"' + column.replace('"', '""') + '"'
    rows = con.sql(
        f"SELECT {quoted} FROM data WHERE {quoted} IS NOT NULL "
        f"GROUP BY 1 ORDER BY COUNT(*) DESC, 1 LIMIT {MAX_TOP_VALUES + 1}"
    ).fetchall()
    if len(rows) > MAX_TOP_VALUES:
        return None
    return [str(_short_str(r[0])) for r in rows]


# --- small helpers: SUMMARIZE returns mixed types (and NaN/None) ------------


def _to_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if f != f else round(f, 2)  # f != f is True only for NaN


def _to_int(value: Any) -> int | None:
    f = _to_float(value)
    return None if f is None else int(f)


def _short_str(value: Any, limit: int = 60) -> str | None:
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"
