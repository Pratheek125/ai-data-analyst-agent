"""Docker sandbox tests: each one checks a container security control.

Most tests turn the code policy OFF (enforce_policy=False), simulating code
that slipped past the static checks, to show what the container still stops.

Skipped automatically when Docker isn't running or the image isn't built:
    docker build -f docker/sandbox.Dockerfile -t ai-analyst-sandbox:latest .
"""

import subprocess

import pytest

from app.config import Settings
from app.executor.runners import DockerRunner, docker_image_available
from app.executor.sandbox import CodeExecutor, SandboxConfigError, create_executor
from app.models import ScalarResult, TextResult

IMAGE = "ai-analyst-sandbox:latest"

pytestmark = pytest.mark.skipif(
    not docker_image_available(IMAGE), reason="Docker or the sandbox image is not available"
)


def make_executor(policy: bool = True, timeout: float = 10) -> CodeExecutor:
    return CodeExecutor(
        timeout_seconds=timeout,
        memory_limit_mb=512,
        runner=DockerRunner(image=IMAGE, memory_limit_mb=512),
        enforce_policy=policy,
    )


@pytest.fixture
def data(store, small_dataset):
    return store.data_path(small_dataset.dataset_id)


def test_normal_code_runs_in_container(data) -> None:
    out = make_executor().run("result = df['sales'].sum()", data)
    assert out.success, out.error
    assert out.result == ScalarResult(value=1000)


def test_runs_as_unprivileged_user(data) -> None:
    out = make_executor(policy=False).run("import os\nresult = os.getuid()", data)
    assert out.result == ScalarResult(value=65534)


def test_no_network_access(data) -> None:
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    result = 'connected'\n"
        "except OSError as exc:\n"
        "    result = 'blocked: ' + type(exc).__name__\n"
    )
    out = make_executor(policy=False).run(code, data)
    assert out.success, out.error
    assert out.result.value.startswith("blocked")


def test_filesystem_is_read_only_except_scratch(data) -> None:
    code = (
        "import os\n"
        "outcome = {}\n"
        "for path in ['/etc/evil', '/sandbox/evil', '/data/evil', '/tmp/ok']:\n"
        "    try:\n"
        "        open(path, 'w').write('x')\n"
        "        outcome[path] = 'written'\n"
        "    except OSError:\n"
        "        outcome[path] = 'denied'\n"
        "result = str(outcome)\n"
    )
    out = make_executor(policy=False).run(code, data)
    assert out.success, out.error
    text = out.result.value
    for path in ["/etc/evil", "/sandbox/evil", "/data/evil"]:
        assert f"'{path}': 'denied'" in text
    assert "'/tmp/ok': 'written'" in text


def test_dataset_is_mounted_read_only(data) -> None:
    code = "open('/data/data.parquet', 'ab').write(b'x')\nresult = 'modified'"
    out = make_executor(policy=False).run(code, data)
    assert not out.success
    assert "Read-only file system" in out.error or "Permission denied" in out.error


def test_server_secrets_are_not_visible(data, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    code = "import os\nresult = os.environ.get('OPENAI_API_KEY', 'absent')"
    assert make_executor(policy=False).run(code, data).result == TextResult(value="absent")


def test_memory_limit(data) -> None:
    out = make_executor().run("big = [0] * (10 ** 10)", data)
    assert not out.success
    assert "MemoryError" in out.error


def test_libraries_load_with_memory_to_spare(data) -> None:
    # Regression: allocators reserved so much address space that merely loading
    # pandas and pyarrow could hit the cap. 384 MB leaves a margin below the
    # 512 MB used by the other tests.
    executor = CodeExecutor(
        timeout_seconds=10,
        memory_limit_mb=384,
        runner=DockerRunner(image=IMAGE, memory_limit_mb=384),
    )
    out = executor.run("result = df['sales'].sum()", data)
    assert out.success, out.error


def test_timeout_kills_the_container(data) -> None:
    out = make_executor(timeout=2).run("while True:\n    pass", data)
    assert not out.success and "timed out" in out.error
    left = subprocess.run(
        ["docker", "ps", "-q", "--filter", "name=analyst-sandbox-"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert left == ""  # no orphaned containers keep burning CPU


def test_artifacts_round_trip(data, tmp_path) -> None:
    executor = make_executor()
    saved = tmp_path / "r1.parquet"
    first = executor.run("result = df.groupby('city')['sales'].sum()", data, save_result_to=saved)
    assert first.result_saved and saved.exists()
    second = executor.run(
        "result = r1.sort_values('sales').iloc[0]['city']", data, artifacts={"r1": saved}
    )
    assert second.result == TextResult(value="Pune")


def test_docker_command_has_every_security_flag(tmp_path) -> None:
    from app.executor.runners import JobSpec

    runner = DockerRunner(image=IMAGE, memory_limit_mb=512)
    cmd = " ".join(
        runner.build_command(
            tmp_path, JobSpec(data_path=tmp_path / "d.parquet", max_rows=1,
                              memory_limit_mb=512, cpu_seconds=1), "name",
        )
    )  # fmt: skip
    for flag in [
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--user 65534:65534",
        "--pids-limit",
        "--memory 768m --memory-swap 768m",
        ":/data/data.parquet:ro",
        "--env ARROW_DEFAULT_MEMORY_POOL=system",
        "--env MALLOC_ARENA_MAX=1",
    ]:
        assert flag in cmd


def test_factory_selects_docker_when_available(tmp_path) -> None:
    settings = Settings(_env_file=None, upload_dir=tmp_path, exec_backend="auto")
    assert create_executor(settings).backend == "docker"


def test_factory_refuses_docker_without_image(tmp_path) -> None:
    settings = Settings(
        _env_file=None, upload_dir=tmp_path, exec_backend="docker", exec_docker_image="nope:none"
    )
    with pytest.raises(SandboxConfigError, match="docker build"):
        create_executor(settings)
