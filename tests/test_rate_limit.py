"""Rate limiting (sliding window) and the sandbox concurrency cap."""

import threading

from app.executor.sandbox import CodeExecutor
from app.llm.providers import FakeLLMClient
from app.security.rate_limit import RateLimiter
from tests.conftest import SMALL_CSV


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_allows_up_to_limit_then_blocks_with_retry_after() -> None:
    clock = FakeClock()
    limiter = RateLimiter(limit=3, window_seconds=60, clock=clock)
    assert [limiter.check("a") for _ in range(3)] == [None, None, None]
    clock.now += 10
    assert limiter.check("a") == 50  # the oldest hit leaves the window in 50 s


def test_window_slides() -> None:
    clock = FakeClock()
    limiter = RateLimiter(limit=2, window_seconds=60, clock=clock)
    limiter.check("a")
    clock.now += 30
    limiter.check("a")
    clock.now += 31  # first hit is now outside the window
    assert limiter.check("a") is None
    assert limiter.check("a") is not None


def test_clients_are_limited_separately() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60, clock=FakeClock())
    assert limiter.check("alice") is None
    assert limiter.check("bob") is None
    assert limiter.check("alice") is not None


def upload(client, headers=None):
    return client.post(
        "/datasets", files={"file": ("c.csv", SMALL_CSV, "text/csv")}, headers=headers or {}
    )


def test_api_returns_429_with_retry_after(make_client, settings) -> None:
    settings.rate_limit_ask_per_minute = 2
    client = make_client(FakeLLMClient())
    dataset_id = upload(client).json()["dataset_id"]
    body = {"dataset_id": dataset_id, "question": "Q?"}

    assert client.post("/ask", json=body).status_code == 200
    assert client.post("/ask/single", json=body).status_code == 200  # shares the "ask" budget
    blocked = client.post("/ask", json=body)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1


def test_upload_limit(make_client, settings) -> None:
    settings.rate_limit_uploads_per_hour = 1
    client = make_client(FakeLLMClient())
    assert upload(client).status_code == 201
    assert upload(client).status_code == 429


def test_forwarded_for_only_used_when_trusted(make_client, settings) -> None:
    settings.rate_limit_uploads_per_hour = 1
    client = make_client(FakeLLMClient())
    assert upload(client, {"X-Forwarded-For": "1.1.1.1"}).status_code == 201
    # Not trusted: a forged header doesn't buy a fresh budget.
    assert upload(client, {"X-Forwarded-For": "2.2.2.2"}).status_code == 429


def test_forwarded_for_identifies_clients_behind_trusted_proxy(make_client, settings) -> None:
    settings.rate_limit_uploads_per_hour = 1
    settings.trust_proxy_headers = True
    client = make_client(FakeLLMClient())
    assert upload(client, {"X-Forwarded-For": "1.1.1.1"}).status_code == 201
    assert upload(client, {"X-Forwarded-For": "2.2.2.2, 10.0.0.1"}).status_code == 201
    assert upload(client, {"X-Forwarded-For": "1.1.1.1"}).status_code == 429


def test_rate_limit_can_be_disabled(make_client, settings) -> None:
    settings.rate_limit_enabled = False
    settings.rate_limit_uploads_per_hour = 1
    client = make_client(FakeLLMClient())
    assert [upload(client).status_code for _ in range(3)] == [201, 201, 201]


def test_concurrency_cap_rejects_when_all_slots_are_busy(store, small_dataset) -> None:
    data = store.data_path(small_dataset.dataset_id)
    executor = CodeExecutor(timeout_seconds=3, max_concurrent=1, queue_timeout_seconds=0.5)

    slow = threading.Thread(target=executor.run, args=("while True:\n    pass", data))
    slow.start()
    try:
        threading.Event().wait(0.3)  # let the slow run take the only slot
        out = executor.run("result = 1", data)
        assert not out.success and "busy" in out.error
    finally:
        slow.join()
    assert executor.run("result = 1", data).success  # slot is free again
