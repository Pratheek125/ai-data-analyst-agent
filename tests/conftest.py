"""Shared pytest fixtures. Every test gets its own temp upload directory and
uses the fake LLM, so tests are isolated, offline, free, and deterministic."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.data.store import DatasetStore
from app.executor.sandbox import CodeExecutor
from app.llm.providers import FakeLLMClient
from app.models import DatasetInfo

SMALL_CSV = b"""city,month,sales,returns
Pune,2024-01-01,100,2
Pune,2024-02-01,150,
Delhi,2024-01-01,200,5
Delhi,2024-02-01,250,1
Mumbai,2024-01-01,300,0
"""


def code_reply(code: str) -> Callable[..., str]:
    """Build a FakeLLMClient responder that always answers with `code` in a fence."""
    return lambda system, messages: f"```python\n{code}\n```"


@pytest.fixture
def store(tmp_path: Path) -> DatasetStore:
    return DatasetStore(tmp_path / "uploads")


@pytest.fixture
def small_dataset(store: DatasetStore) -> DatasetInfo:
    return store.save_csv("cities.csv", SMALL_CSV)


@pytest.fixture
def executor() -> CodeExecutor:
    return CodeExecutor(timeout_seconds=10, memory_limit_mb=1024, max_result_rows=100)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # _env_file=None: ignore any real .env so tests never pick up real API keys.
    # The subprocess backend keeps API tests fast and independent of Docker;
    # the Docker runner has its own tests (test_docker_sandbox.py).
    return Settings(
        _env_file=None,
        llm_provider="fake",
        upload_dir=tmp_path / "api-uploads",
        exec_backend="subprocess",
    )


@pytest.fixture
def make_client(settings: Settings) -> Callable[[FakeLLMClient], TestClient]:
    """Factory fixture: build an API test client around a given fake LLM."""

    def _make(llm: FakeLLMClient) -> TestClient:
        return TestClient(create_app(settings=settings, llm=llm))

    return _make
