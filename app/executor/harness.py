"""Harness that runs INSIDE the child process (it is never imported by the app).

The parent (`sandbox.py`) launches:
    python -I harness.py <job.json>

job.json holds: code_path, data_path, output_path, max_rows, memory_limit_mb,
cpu_seconds, and (Phase 2) artifacts {name: parquet path} and save_result_path.
This script:
  1. applies OS resource limits to itself (POSIX only),
  2. loads the dataset into a pandas DataFrame named `df`, plus any saved
     results from earlier steps as `r1`, `r2`, ...,
  3. runs the generated code with `df`, `pd`, `np`, `px`, `go` predefined,
  4. converts `result` / `fig` into JSON and writes it to output_path,
  5. if asked, saves the full `result` table as Parquet for later steps.

The output goes to a FILE rather than stdout so that `print()` calls in the
generated code can never corrupt the result. stdout is captured separately
and returned for debugging.

This file must only import the standard library plus the data libraries
(pandas, numpy, pyarrow, plotly),
because `-I` (isolated mode) means it can't see the `app` package.
"""

from __future__ import annotations

import contextlib
import io
import json
import linecache
import sys
import traceback
from pathlib import Path
from typing import Any

CODE_FILENAME = "<analysis>"  # shown in tracebacks instead of a real path
MAX_STDOUT_CHARS = 10_000


def apply_resource_limits(memory_limit_mb: int, cpu_seconds: int) -> None:
    """Cap this process's memory and CPU time. No-op where unsupported (e.g. Windows)."""
    try:
        import resource
    except ImportError:
        return
    limits = [
        (resource.RLIMIT_AS, memory_limit_mb * 1024 * 1024),  # address space (≈ memory)
        (resource.RLIMIT_CPU, cpu_seconds),  # CPU seconds → SIGXCPU when exceeded
    ]
    for kind, value in limits:
        try:
            # soft == hard, so the generated code cannot raise the limit again.
            resource.setrlimit(kind, (value, value))
        except (ValueError, OSError):
            pass  # e.g. macOS does not support RLIMIT_AS; the parent's timeout still applies


def format_user_error(exc: BaseException, code: str) -> str:
    """A traceback showing only frames from the generated code, plus the error.

    Library internals (pandas frames etc.) are noise for the user and, in Phase 2,
    for the LLM that has to fix its own code.
    """
    # Register the source so traceback can print the offending line of <analysis>.
    linecache.cache[CODE_FILENAME] = (len(code), None, code.splitlines(True), CODE_FILENAME)
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == CODE_FILENAME]
    parts: list[str] = []
    if frames:
        parts.append("Traceback (most recent call last):\n")
        parts.extend(traceback.format_list(frames))
    parts.extend(traceback.format_exception_only(type(exc), exc))
    return "".join(parts).strip()


def to_jsonable_scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain Python types for JSON."""
    import numpy as np
    import pandas as pd

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value != value:  # NaN
        return None
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    return value


def to_table(value: Any) -> Any:
    """Normalise a DataFrame/Series result into the table we display AND save.

    Returns a DataFrame, or None if `value` isn't tabular. Using one function
    for both guarantees a saved artifact has exactly the columns the LLM saw.
    """
    import pandas as pd

    if isinstance(value, pd.Series):
        value = value.to_frame(name=value.name if value.name is not None else "value")
    if not isinstance(value, pd.DataFrame):
        return None
    df = value
    # Keep a meaningful index (e.g. groupby keys, describe() row labels) as a
    # column, but drop a plain row-number index so tables don't get a noise column.
    index_is_meaningful = (
        df.index.nlevels > 1
        or any(name is not None for name in df.index.names)
        or not pd.api.types.is_integer_dtype(df.index)
    )
    if index_is_meaningful:
        df = df.reset_index(allow_duplicates=True)
    else:
        df = df.reset_index(drop=True)
    df.columns = [str(c) for c in df.columns]
    return df


def serialize_result(value: Any, max_rows: int) -> dict[str, Any]:
    """Turn the code's `result` into one of the payload kinds defined in app/models.py."""
    if value is None:
        return {"kind": "empty"}

    table = to_table(value)
    if table is not None:
        head = table.head(max_rows)
        # to_json handles NaN → null, dates → ISO strings, numpy types → numbers.
        split = json.loads(head.to_json(orient="split", date_format="iso", default_handler=str))
        return {
            "kind": "table",
            "columns": list(head.columns),
            "dtypes": [str(t) for t in head.dtypes],
            "rows": split["data"],
            "total_rows": len(table),
            "truncated": len(table) > max_rows,
        }

    if isinstance(value, str):
        return {"kind": "text", "value": value}

    value = to_jsonable_scalar(value)
    try:
        json.dumps(value)  # bool, int, float, list, dict... anything JSON can hold
        return {"kind": "scalar", "value": value}
    except (TypeError, ValueError):
        return {"kind": "text", "value": repr(value)[:5000]}


def save_table(table: Any, path: str) -> str | None:
    """Write the full result table to Parquet. Returns a note if it can't.

    Parquet needs unique column names and one type per column. Results like
    `describe(include="all").T` mix numbers and strings, so on failure we
    retry with de-duplicated names and mixed columns converted to strings.
    """
    try:
        table.to_parquet(path, index=False)
        return None
    except Exception:
        pass
    try:
        fixed = table.copy()
        seen: dict[str, int] = {}
        names = []
        for name in fixed.columns:
            seen[name] = seen.get(name, 0) + 1
            names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
        fixed.columns = names
        for col in [c for c in fixed.columns if fixed[c].dtype == "object"]:
            fixed[col] = fixed[col].map(lambda v: None if v is None else str(v))
        fixed.to_parquet(path, index=False)
        return None
    except Exception as exc:
        return f"Could not save the result for later steps: {exc!r}"


# --- Runtime restrictions (defence in depth behind the static code policy) ---

SAFE_BUILTINS = [
    "abs", "all", "any", "bin", "bool", "bytes", "callable", "chr", "complex", "dict",
    "divmod", "enumerate", "filter", "float", "format", "frozenset", "hash", "hex", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next",
    "object", "oct", "ord", "pow", "print", "range", "repr", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "type", "zip", "__build_class__",
    "ArithmeticError", "AssertionError", "AttributeError", "Exception", "IndexError",
    "KeyError", "LookupError", "NameError", "NotImplementedError", "OverflowError",
    "RuntimeError", "StopIteration", "TypeError", "ValueError", "ZeroDivisionError",
]  # fmt: skip


def make_restricted_builtins(denied_imports: set[str]) -> dict[str, Any]:
    """The builtins the generated code sees: no open/eval/exec/compile/input,
    an import that refuses dangerous modules, and getattr/hasattr that refuse
    private names.

    The import guard is a DENYlist on purpose: imports done lazily inside
    libraries (e.g. `Timestamp.strftime()` importing `time`) also pass through
    it while the generated code is running, so an allowlist would break normal
    pandas calls. See DENIED_RUNTIME_MODULES in app/security/code_policy.py."""
    import builtins

    safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS}

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if level == 0 and name.split(".")[0] in denied_imports:
            raise ImportError(f"import of '{name}' is not allowed")
        return builtins.__import__(name, globals, locals, fromlist, level)

    def safe_getattr(obj, name, *default):
        if name.startswith("_"):
            raise AttributeError(f"access to '{name}' is not allowed")
        return getattr(obj, name, *default)

    def safe_hasattr(obj, name):
        return not name.startswith("_") and hasattr(obj, name)

    safe.update(__import__=safe_import, getattr=safe_getattr, hasattr=safe_hasattr)
    return safe


def disable_figure_show() -> None:
    """fig.show() would try to open a browser or start a local server: make it a no-op."""
    from plotly.basedatatypes import BaseFigure

    BaseFigure.show = lambda self, *args, **kwargs: None  # type: ignore[method-assign]


def is_plotly_figure(obj: Any) -> bool:
    try:
        from plotly.basedatatypes import BaseFigure
    except ImportError:
        return False
    return isinstance(obj, BaseFigure)


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    code = Path(job["code_path"]).read_text(encoding="utf-8")

    # Heavy imports happen AFTER the limits are applied, so they count too.
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import pyarrow.parquet as pq

    # Load with pyarrow rather than DuckDB: DuckDB's engine reserves a lot of
    # virtual memory up front and crashes under the RLIMIT_AS memory cap.
    # date_as_object=False turns DATE columns into datetime64, so `.dt` works.
    df = pq.read_table(job["data_path"]).to_pandas(date_as_object=False)

    disable_figure_show()
    namespace: dict[str, Any] = {
        "__name__": "__analysis__",
        "df": df,
        "pd": pd,
        "np": np,
        "px": px,
        "go": go,
    }
    # Phase 2: results saved by earlier steps/turns, preloaded as r1, r2, ...
    for name, path in job.get("artifacts", {}).items():
        namespace[name] = pq.read_table(path).to_pandas(date_as_object=False)
    # Phase 3: restricted builtins (set last, after our own imports are done).
    if job.get("denied_imports") is not None:
        namespace["__builtins__"] = make_restricted_builtins(set(job["denied_imports"]))
    stdout_buffer = io.StringIO()

    def captured_stdout() -> str:
        text = stdout_buffer.getvalue()
        return text if len(text) <= MAX_STDOUT_CHARS else text[:MAX_STDOUT_CHARS] + "\n…(truncated)"

    try:
        compiled = compile(code, CODE_FILENAME, "exec")
        with contextlib.redirect_stdout(stdout_buffer):
            exec(compiled, namespace)  # noqa: S102 (running generated code is the point)
    except BaseException as exc:  # also catch SystemExit / MemoryError from user code
        return {
            "success": False,
            "error": format_user_error(exc, code),
            "stdout": captured_stdout(),
        }

    result = namespace.get("result")
    fig = namespace.get("fig")
    notes: list[str] = []

    # Be forgiving: if the code put the figure in `result`, treat it as the chart.
    if is_plotly_figure(result):
        fig, result = result, None
    if fig is not None and not is_plotly_figure(fig):
        notes.append(f"Ignored `fig`: expected a Plotly figure, got {type(fig).__name__}.")
        fig = None
    if "result" not in namespace and fig is None:
        notes.append("The code did not set a `result` variable.")

    try:
        payload = serialize_result(result, int(job["max_rows"]))
        chart_json = fig.to_json() if fig is not None else None
    except Exception as exc:
        return {
            "success": False,
            "error": f"Could not serialise the result: {exc!r}",
            "stdout": captured_stdout(),
        }

    result_saved = False
    save_path = job.get("save_result_path")
    table = to_table(result) if save_path else None
    if table is not None:
        note = save_table(table, save_path)
        result_saved = note is None
        if note:
            notes.append(note)

    stdout = captured_stdout()
    if notes:
        stdout = (stdout + "\n" if stdout else "") + "\n".join(f"[harness] {n}" for n in notes)
    return {
        "success": True,
        "result": payload,
        "chart_json": chart_json,
        "stdout": stdout,
        "result_saved": result_saved,
    }


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    apply_resource_limits(int(job["memory_limit_mb"]), int(job["cpu_seconds"]))
    try:
        output = run_job(job)
    except BaseException as exc:  # failures outside user code, e.g. loading the data
        output = {"success": False, "error": f"Harness error: {exc!r}", "stdout": ""}
    Path(job["output_path"]).write_text(json.dumps(output, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
