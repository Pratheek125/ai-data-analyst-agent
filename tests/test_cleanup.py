"""Upload expiry, explicit deletion, and the background worker."""

import os
import threading
import time
from datetime import UTC, datetime, timedelta

from app.agent.memory import ConversationStore
from app.data.cleanup import CleanupWorker, purge_expired
from app.llm.providers import FakeLLMClient
from tests.conftest import SMALL_CSV

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


def make_dataset(store, age_hours: float):
    info = store.save_csv("c.csv", SMALL_CSV)
    info.created_at = NOW - timedelta(hours=age_hours)
    (store.base_dir / info.dataset_id / "meta.json").write_text(
        info.model_dump_json(), encoding="utf-8"
    )
    return info.dataset_id


def test_expired_uploads_and_their_conversations_are_deleted(store) -> None:
    conversations = ConversationStore()
    old, fresh = make_dataset(store, 30), make_dataset(store, 2)
    conversations.create(old)
    kept = conversations.create(fresh)

    assert purge_expired(store, conversations, ttl_hours=24, now=NOW) == [old]
    assert store.list_ids() == [fresh]
    assert conversations.get(kept.id).dataset_id == fresh
    assert conversations.delete_for_dataset(old) == 0  # already forgotten


def test_ttl_zero_keeps_everything(store) -> None:
    make_dataset(store, 10_000)
    assert purge_expired(store, ConversationStore(), ttl_hours=0, now=NOW) == []


def test_uploads_without_timestamp_use_folder_age(store) -> None:
    info = store.save_csv("c.csv", SMALL_CSV)
    folder = store.base_dir / info.dataset_id
    meta = folder / "meta.json"
    meta.write_text(
        meta.read_text(encoding="utf-8").replace('"created_at"', '"_old_created_at"'),
        encoding="utf-8",
    )
    two_days_ago = time.time() - 48 * 3600
    os.utime(folder, (two_days_ago, two_days_ago))
    assert purge_expired(store, ConversationStore(), ttl_hours=24) == [info.dataset_id]


def test_new_uploads_record_creation_time(small_dataset) -> None:
    assert small_dataset.created_at is not None
    assert datetime.now(UTC) - small_dataset.created_at < timedelta(minutes=1)


def test_delete_endpoint_removes_data_and_conversations(make_client, settings) -> None:
    client = make_client(FakeLLMClient())
    dataset_id = client.post("/datasets", files={"file": ("c.csv", SMALL_CSV, "text/csv")}).json()[
        "dataset_id"
    ]
    conv_id = client.post("/ask", json={"dataset_id": dataset_id, "question": "Q?"}).json()[
        "conversation_id"
    ]

    assert client.delete(f"/datasets/{dataset_id}").status_code == 204
    assert not (settings.upload_dir / dataset_id).exists()
    assert client.get(f"/datasets/{dataset_id}").status_code == 404
    assert client.get(f"/conversations/{conv_id}").status_code == 404
    assert client.delete(f"/datasets/{dataset_id}").status_code == 404


def test_worker_runs_periodically_and_stops() -> None:
    calls = []
    ran_twice = threading.Event()

    def task():
        calls.append(1)
        if len(calls) >= 2:
            ran_twice.set()

    worker = CleanupWorker(task, interval_seconds=0.05)
    worker.start()
    assert ran_twice.wait(timeout=2)
    worker.stop()
    count = len(calls)
    time.sleep(0.2)
    assert len(calls) == count  # stopped


def test_worker_survives_a_failing_task() -> None:
    calls = []
    recovered = threading.Event()

    def task():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("disk hiccup")
        recovered.set()

    worker = CleanupWorker(task, interval_seconds=0.05)
    worker.start()
    assert recovered.wait(timeout=2)
    worker.stop()


def test_app_lifespan_starts_cleanup(make_client, settings) -> None:
    from fastapi.testclient import TestClient

    from app.api.main import create_app

    settings.upload_ttl_hours = 0.000001  # expires ~4 ms after upload
    settings.cleanup_interval_minutes = 0.001  # re-check every ~60 ms
    app = create_app(settings=settings, llm=FakeLLMClient())
    app.state.store.save_csv("c.csv", SMALL_CSV)
    with TestClient(app):  # entering the context runs the lifespan (starts the worker)
        deadline = time.time() + 3
        while app.state.store.list_ids() and time.time() < deadline:
            time.sleep(0.05)
    assert app.state.store.list_ids() == []
