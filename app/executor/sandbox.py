"""Run generated code safely in a separate process (local or in a container).

Why never `exec()` inside the API server?
- **Crash isolation**: an infinite loop, a segfault or a huge allocation kills
  the child, not the web server.
- **Hard timeout**: you can always kill a process; you can't safely kill a
  Python thread.
- **Resource limits**: the harness caps its own memory and CPU (POSIX rlimits);
  the Docker runner adds container limits on top.
- **Secret hygiene**: the child never receives the server's environment
  (API keys).
- **Clean state**: each run starts fresh.

Phase 3 layers, in the order code meets them:
1. Static policy (app/security/code_policy.py): rejected code never runs.
2. Runtime restrictions in the harness: limited builtins and imports.
3. The runner (runners.py): with Docker, no network, read-only filesystem,
   non-root user, memory/CPU/process limits. This is the real boundary;
   1 and 2 make it much harder to even try.
4. A concurrency cap, so a burst of requests can't start unlimited processes.
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from app.config import Settings
from app.executor.runners import (
    DockerRunner,
    JobSpec,
    SandboxRunner,
    SubprocessRunner,
    docker_image_available,
)
from app.models import ExecutionResult
from app.security.code_policy import DENIED_RUNTIME_MODULES, check_code, format_violations

logger = logging.getLogger(__name__)
MAX_STDERR_CHARS = 2000
# Exit codes of a process killed by SIGKILL (9) or SIGXCPU (24): negative from
# a local subprocess, 128 + signal from a container.
KILLED_EXIT_CODES = {-9, -24, 137, 152}


class SandboxConfigError(RuntimeError):
    """EXEC_BACKEND=docker was requested but Docker or the image isn't available."""


class CodeExecutor:
    def __init__(
        self,
        timeout_seconds: float = 15.0,
        memory_limit_mb: int = 1024,
        max_result_rows: int = 500,
        runner: SandboxRunner | None = None,
        enforce_policy: bool = True,
        max_concurrent: int = 4,
        queue_timeout_seconds: float = 30.0,
        work_dir: Path | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.memory_limit_mb = memory_limit_mb
        self.max_result_rows = max_result_rows
        self.runner = runner or SubprocessRunner()
        # Static + runtime code policy. Only tests that probe the sandbox itself
        # turn this off, to check what a policy bypass could do.
        self.enforce_policy = enforce_policy
        # At most N code runs at once across all requests; others wait their turn.
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self.queue_timeout_seconds = queue_timeout_seconds
        # Where per-run folders are created (default: the system temp dir). With
        # docker-compose this must be a folder at the same path on the host.
        self.work_dir = work_dir
        if work_dir:
            Path(work_dir).mkdir(parents=True, exist_ok=True)

    @property
    def backend(self) -> str:
        return self.runner.name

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

        if not self._slots.acquire(timeout=self.queue_timeout_seconds):
            return ExecutionResult(
                success=False,
                error="The server is busy running other analyses. Please try again shortly.",
                duration_ms=elapsed_ms(),
            )
        try:
            return self._run_in_workdir(code, data_path, artifacts, save_result_to, elapsed_ms)
        finally:
            self._slots.release()

    def _run_in_workdir(
        self,
        code: str,
        data_path: Path,
        artifacts: dict[str, Path] | None,
        save_result_to: Path | None,
        elapsed_ms: Callable[[], float],
    ) -> ExecutionResult:
        # A fresh temp dir per run: holds the code, job.json and output.json.
        with tempfile.TemporaryDirectory(prefix="analyst-run-", dir=self.work_dir) as tmp:
            workdir = Path(tmp)
            (workdir / "analysis.py").write_text(code, encoding="utf-8")
            spec = JobSpec(
                data_path=Path(data_path),
                max_rows=self.max_result_rows,
                memory_limit_mb=self.memory_limit_mb,
                # CPU limit is a backstop slightly above the wall-clock timeout.
                cpu_seconds=math.ceil(self.timeout_seconds) + 1,
                artifacts=dict(artifacts or {}),
                save_result_to=save_result_to,
                denied_imports=sorted(DENIED_RUNTIME_MODULES) if self.enforce_policy else None,
            )
            outcome = self.runner.run(workdir, spec, self.timeout_seconds)

            # A process killed by a signal (SIGKILL / SIGXCPU) after using up its time
            # budget hit the CPU-time limit, which is a timeout in user terms. (In Docker
            # the CPU limit usually fires before the wall clock, because the wall clock
            # also allows for container start-up.)
            killed = outcome.returncode in KILLED_EXIT_CODES
            if killed and elapsed_ms() >= self.timeout_seconds * 1000:
                outcome.timed_out = True

            if outcome.timed_out:
                return ExecutionResult(
                    success=False,
                    error=(
                        f"Execution timed out after {self.timeout_seconds:g} seconds. "
                        "The code may contain an infinite loop or be too slow for this dataset."
                    ),
                    duration_ms=elapsed_ms(),
                )

            output_path = workdir / "output.json"
            if output_path.exists():
                payload = json.loads(output_path.read_text(encoding="utf-8"))
                return ExecutionResult.model_validate({**payload, "duration_ms": elapsed_ms()})

            # No output file: the process died before writing one, e.g. killed for
            # exceeding memory/CPU, or (Docker) the container couldn't start.
            stderr_tail = outcome.stderr[-MAX_STDERR_CHARS:]
            return ExecutionResult(
                success=False,
                error=(
                    f"Execution process exited unexpectedly (exit code {outcome.returncode}). "
                    "It may have exceeded the memory or CPU limit.\n" + stderr_tail
                ).strip(),
                duration_ms=elapsed_ms(),
            )


def create_executor(settings: Settings) -> CodeExecutor:
    """Pick the sandbox backend from EXEC_BACKEND (auto | docker | subprocess)."""
    runner: SandboxRunner
    backend = settings.exec_backend
    docker_ok = backend != "subprocess" and docker_image_available(settings.exec_docker_image)

    if backend == "docker" and not docker_ok:
        raise SandboxConfigError(
            f"EXEC_BACKEND=docker but Docker isn't running or the image "
            f"'{settings.exec_docker_image}' isn't built. Build it with: docker build "
            f"-f docker/sandbox.Dockerfile -t {settings.exec_docker_image} ."
        )
    if docker_ok:
        runner = DockerRunner(
            image=settings.exec_docker_image,
            memory_limit_mb=settings.exec_memory_limit_mb,
            cpus=settings.exec_docker_cpus,
        )
    else:
        runner = SubprocessRunner()
        logger.warning(
            "Running generated code in a local subprocess (EXEC_BACKEND=%s). This is NOT "
            "isolated from the network or your files. Build the Docker sandbox image for "
            "real isolation.",
            backend,
        )

    return CodeExecutor(
        timeout_seconds=settings.exec_timeout_seconds,
        memory_limit_mb=settings.exec_memory_limit_mb,
        max_result_rows=settings.exec_max_result_rows,
        runner=runner,
        max_concurrent=settings.exec_max_concurrent,
        work_dir=settings.exec_work_dir,
    )
