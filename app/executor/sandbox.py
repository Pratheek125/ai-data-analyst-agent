"""Run generated code in a separate Python process.

Why a subprocess instead of calling `exec()` inside the API server?
- **Crash isolation**: an infinite loop, a segfault or a huge allocation kills
  the child, not the web server.
- **Hard timeout**: we can always kill a process. You cannot safely kill a
  thread running `exec()` in Python.
- **Resource limits**: the harness caps its own memory and CPU (POSIX rlimits).
- **Secret hygiene**: the child gets a minimal environment, so API keys from
  the server's environment are NOT visible to generated code.
- **Clean state**: each run starts fresh, so one question can't leak variables
  into the next.

WARNING: this is still NOT a security sandbox. The generated code can import
`os`, read files the server user can read, and open network connections.
Phase 3 replaces/augments this with a container (Docker/E2B), no network, and
static checks on the code.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from app.models import ExecutionResult
from app.security.code_policy import ALLOWED_IMPORTS, check_code, format_violations

logger = logging.getLogger(__name__)

HARNESS_PATH = Path(__file__).with_name("harness.py")
MAX_STDERR_CHARS = 2000


class CodeExecutor:
    def __init__(
        self,
        timeout_seconds: float = 15.0,
        memory_limit_mb: int = 1024,
        max_result_rows: int = 500,
        python_executable: str = sys.executable,
        enforce_policy: bool = True,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        # Static + runtime code policy (Phase 3). Only tests that probe the
        # sandbox itself turn this off, to check what a policy bypass could do.
        self.enforce_policy = enforce_policy
        self.memory_limit_mb = memory_limit_mb
        self.max_result_rows = max_result_rows
        # Use the same interpreter as the server, so the child has the same
        # packages (pandas, plotly, duckdb) installed in the virtualenv.
        self.python_executable = python_executable

    def run(
        self,
        code: str,
        data_path: Path,
        artifacts: dict[str, Path] | None = None,
        save_result_to: Path | None = None,
    ) -> ExecutionResult:
        """Run `code` with the dataset loaded as `df`.

        artifacts: earlier results to preload as variables, e.g. {"r1": path}.
        save_result_to: if given and `result` is a table, write it there as Parquet
        (check `ExecutionResult.result_saved`).
        """
        start = time.perf_counter()

        def elapsed_ms() -> float:
            return round((time.perf_counter() - start) * 1000, 1)

        if self.enforce_policy:
            violations = check_code(code)
            if violations:
                logger.warning("Blocked generated code: %s", [v.message for v in violations])
                return ExecutionResult(
                    success=False,
                    error=format_violations(violations),
                    duration_ms=elapsed_ms(),
                    blocked=True,
                )

        # A fresh temp dir per run: the child's working directory and the place
        # for the job/code/output files. Deleted automatically afterwards.
        with tempfile.TemporaryDirectory(prefix="analyst-run-") as tmp:
            workdir = Path(tmp)
            code_path = workdir / "analysis.py"
            output_path = workdir / "output.json"
            job_path = workdir / "job.json"

            code_path.write_text(code, encoding="utf-8")
            job_path.write_text(
                json.dumps(
                    {
                        "code_path": str(code_path),
                        "data_path": str(Path(data_path).resolve()),
                        "output_path": str(output_path),
                        "max_rows": self.max_result_rows,
                        "memory_limit_mb": self.memory_limit_mb,
                        # CPU limit is a backstop slightly above the wall-clock timeout.
                        "cpu_seconds": math.ceil(self.timeout_seconds) + 1,
                        "artifacts": {
                            name: str(Path(path).resolve())
                            for name, path in (artifacts or {}).items()
                        },
                        "save_result_path": (
                            str(Path(save_result_to).resolve()) if save_result_to else None
                        ),
                        "allowed_imports": (
                            sorted(ALLOWED_IMPORTS) if self.enforce_policy else None
                        ),
                    }
                ),
                encoding="utf-8",
            )

            try:
                proc = subprocess.run(
                    # -I = isolated mode: ignore PYTHON* env vars and user site-packages,
                    # and don't add the script's directory to sys.path.
                    [self.python_executable, "-I", str(HARNESS_PATH), str(job_path)],
                    cwd=workdir,
                    env=_minimal_env(workdir),
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                return ExecutionResult(
                    success=False,
                    error=(
                        f"Execution timed out after {self.timeout_seconds:g} seconds. "
                        "The code may contain an infinite loop or be too slow for this dataset."
                    ),
                    duration_ms=elapsed_ms(),
                )

            if output_path.exists():
                payload = json.loads(output_path.read_text(encoding="utf-8"))
                return ExecutionResult.model_validate({**payload, "duration_ms": elapsed_ms()})

            # No output file: the process died before it could write one,
            # e.g. killed by the CPU limit or an out-of-memory condition.
            stderr_tail = (proc.stderr or "")[-MAX_STDERR_CHARS:]
            return ExecutionResult(
                success=False,
                error=(
                    f"Execution process exited unexpectedly (exit code {proc.returncode}). "
                    "It may have exceeded the memory or CPU limit.\n" + stderr_tail
                ).strip(),
                duration_ms=elapsed_ms(),
            )


def _minimal_env(workdir: Path) -> dict[str, str]:
    """Environment for the child: only what Python needs. No secrets."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(workdir),  # libraries that write config/cache files go here
        "TMPDIR": str(workdir),
        # One thread each for the numeric libraries: predictable CPU use, and
        # avoids big per-thread memory reservations that trip the memory limit.
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if os.name == "nt":  # Windows needs these for Python to start properly
        for key in ("SYSTEMROOT", "TEMP", "TMP"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env
