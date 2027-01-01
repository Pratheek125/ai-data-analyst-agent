"""Where the harness process runs: a local subprocess or a Docker container.

`CodeExecutor` (sandbox.py) does everything that is the same for both:
policy check, temp work directory, timeout handling, reading output.json.
A runner only answers "how do I start harness.py on this job, and what paths
does it see?". That's the "strategy" pattern: swap the strategy via config
(EXEC_BACKEND) without touching the executor or the agent.

    SubprocessRunner   fast (~0.4 s), works everywhere, but NOT a security
                       boundary: no network or filesystem isolation.
    DockerRunner       ~1 s slower per run, but the code gets no network, a
                       read-only filesystem, no Linux capabilities, a
                       non-root user, and hard memory/CPU/process limits.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

HARNESS_PATH = Path(__file__).with_name("harness.py")


@dataclass
class JobSpec:
    """One harness run, described with HOST paths. Runners translate as needed."""

    data_path: Path
    max_rows: int
    memory_limit_mb: int
    cpu_seconds: int
    artifacts: dict[str, Path] = field(default_factory=dict)
    save_result_to: Path | None = None
    denied_imports: list[str] | None = None  # None = no runtime restrictions


@dataclass
class RunOutcome:
    returncode: int | None
    stderr: str
    timed_out: bool = False


class SandboxRunner(ABC):
    name: str = "base"

    @abstractmethod
    def run(self, workdir: Path, spec: JobSpec, timeout: float) -> RunOutcome:
        """Run the harness on `workdir/analysis.py`; it writes `workdir/output.json`."""

    @staticmethod
    def write_job(
        workdir: Path,
        spec: JobSpec,
        *,
        root: str,
        data: str,
        artifacts: dict[str, str],
        save_result: str | None,
    ) -> None:
        """Write job.json using the paths as the harness process will see them."""
        job = {
            "code_path": f"{root}/analysis.py",
            "output_path": f"{root}/output.json",
            "data_path": data,
            "artifacts": artifacts,
            "save_result_path": save_result,
            "max_rows": spec.max_rows,
            "memory_limit_mb": spec.memory_limit_mb,
            "cpu_seconds": spec.cpu_seconds,
            "denied_imports": spec.denied_imports,
        }
        (workdir / "job.json").write_text(json.dumps(job), encoding="utf-8")


# ---------------------------------------------------------------------------
# Local subprocess (Phase 1 behaviour)
# ---------------------------------------------------------------------------


class SubprocessRunner(SandboxRunner):
    name = "subprocess"

    def __init__(self, python_executable: str = sys.executable) -> None:
        # Same interpreter as the server, so the child has the same packages.
        self.python_executable = python_executable

    def run(self, workdir: Path, spec: JobSpec, timeout: float) -> RunOutcome:
        self.write_job(
            workdir,
            spec,
            root=workdir.as_posix(),
            data=Path(spec.data_path).resolve().as_posix(),
            artifacts={n: Path(p).resolve().as_posix() for n, p in spec.artifacts.items()},
            save_result=Path(spec.save_result_to).resolve().as_posix()
            if spec.save_result_to
            else None,
        )
        try:
            proc = subprocess.run(
                # -I = isolated mode: ignore PYTHON* env vars and user site-packages,
                # and don't add the script's directory to sys.path.
                [self.python_executable, "-I", str(HARNESS_PATH), str(workdir / "job.json")],
                cwd=workdir,
                env=minimal_env(workdir),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return RunOutcome(returncode=None, stderr="", timed_out=True)
        return RunOutcome(returncode=proc.returncode, stderr=proc.stderr or "")


# The harness caps its ADDRESS SPACE (RLIMIT_AS), which counts memory that is
# reserved but never used. pyarrow's default allocator reserves over 1 GB up
# front, and glibc reserves a 64 MB arena per thread, so loading the libraries
# could hit the cap while really using under 200 MB. These settings make the
# reserved size stay close to the memory actually used.
ALLOCATOR_ENV = {
    "ARROW_DEFAULT_MEMORY_POOL": "system",
    "MALLOC_ARENA_MAX": "1",
}


def minimal_env(workdir: Path) -> dict[str, str]:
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
        **ALLOCATOR_ENV,
    }
    if os.name == "nt":  # Windows needs these for Python to start properly
        for key in ("SYSTEMROOT", "TEMP", "TMP"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


# ---------------------------------------------------------------------------
# Docker container (Phase 3)
# ---------------------------------------------------------------------------

# Paths inside the container.
C_JOB = "/job"  # the per-run temp dir (read-write)
C_HARNESS = f"{C_JOB}/harness.py"  # copied into each run's folder (see run())
C_DATA = "/data/data.parquet"
C_ARTIFACTS = "/artifacts"
C_RESULT = "/job/result.parquet"
NOBODY = "65534:65534"
STARTUP_GRACE_SECONDS = 5  # container start-up isn't the code's fault


class DockerRunner(SandboxRunner):
    name = "docker"

    def __init__(
        self,
        image: str,
        memory_limit_mb: int,
        cpus: float = 1.0,
        pids_limit: int = 64,
        docker_bin: str = "docker",
    ) -> None:
        self.image = image
        # The container gets a little more than the harness's own Python memory
        # cap, so a big allocation raises a clean MemoryError instead of the
        # kernel OOM-killing the container.
        self.container_memory_mb = memory_limit_mb + 256
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.docker_bin = docker_bin

    def build_command(self, workdir: Path, spec: JobSpec, container_name: str) -> list[str]:
        """The full `docker run` command. Every flag is a security control:"""
        mem = f"{self.container_memory_mb}m"
        cmd = [
            self.docker_bin, "run", "--rm", "--name", container_name,
            "--network", "none",                        # no network at all
            "--memory", mem, "--memory-swap", mem,      # hard memory cap, no swap
            "--cpus", str(self.cpus),                   # CPU quota
            "--pids-limit", str(self.pids_limit),       # no fork bombs
            "--read-only",                              # root filesystem is read-only
            "--tmpfs", "/tmp:rw,size=64m,mode=1777",    # small scratch space in RAM
            "--cap-drop", "ALL",                        # no Linux capabilities
            "--security-opt", "no-new-privileges",      # no setuid escalation
            "--user", NOBODY,                           # unprivileged user
            "--env", "HOME=/tmp",
            "--workdir", C_JOB,
            # Mounts: only this run's folder (code, harness, output) and the data, read-only.
            "--volume", f"{workdir.resolve()}:{C_JOB}:rw",
            "--volume", f"{Path(spec.data_path).resolve()}:{C_DATA}:ro",
        ]  # fmt: skip
        for key, value in ALLOCATOR_ENV.items():
            cmd += ["--env", f"{key}={value}"]
        for name, path in spec.artifacts.items():
            cmd += ["--volume", f"{Path(path).resolve()}:{C_ARTIFACTS}/{name}.parquet:ro"]
        cmd += [self.image, "python", "-I", C_HARNESS, f"{C_JOB}/job.json"]
        return cmd

    def run(self, workdir: Path, spec: JobSpec, timeout: float) -> RunOutcome:
        # The container runs as "nobody", which must be able to write output.json.
        # The temp dir is private to this run, so opening it up is safe.
        os.chmod(workdir, 0o777)
        # Copy the harness into the run folder rather than mounting it from the
        # app's code. When the API itself runs in a container and starts the
        # sandbox through the host's Docker (docker-compose), `-v` paths are
        # HOST paths: the run folder is shared with the host, the app code isn't.
        shutil.copyfile(HARNESS_PATH, workdir / "harness.py")
        self.write_job(
            workdir,
            spec,
            root=C_JOB,
            data=C_DATA,
            artifacts={name: f"{C_ARTIFACTS}/{name}.parquet" for name in spec.artifacts},
            save_result=C_RESULT if spec.save_result_to else None,
        )
        name = f"analyst-sandbox-{uuid.uuid4().hex[:12]}"
        try:
            proc = subprocess.run(
                self.build_command(workdir, spec, name),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout + STARTUP_GRACE_SECONDS,
            )
        except subprocess.TimeoutExpired:
            # Killing the `docker` CLI does NOT stop the container: kill it explicitly.
            subprocess.run([self.docker_bin, "kill", name], capture_output=True, timeout=30)
            return RunOutcome(returncode=None, stderr="", timed_out=True)

        # The harness wrote the result table inside /job; move it to where the agent wants it.
        result_file = workdir / "result.parquet"
        if spec.save_result_to and result_file.exists():
            shutil.move(str(result_file), str(spec.save_result_to))
        return RunOutcome(returncode=proc.returncode, stderr=proc.stderr or "")


def docker_image_available(image: str, docker_bin: str = "docker") -> bool:
    """True if the Docker daemon is reachable and the sandbox image is built."""
    if shutil.which(docker_bin) is None:
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "image", "inspect", image], capture_output=True, timeout=10
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return proc.returncode == 0
