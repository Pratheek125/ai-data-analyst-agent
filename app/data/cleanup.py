"""Automatic deletion of old uploads (data retention).

Why: uploaded files may contain personal or confidential data. Keeping them
forever is a privacy and security liability, so each upload, its saved
results and its conversations are deleted UPLOAD_TTL_HOURS after upload.
Measuring from upload time (not last use) gives users a simple, predictable
promise: "your data is deleted 24 hours after you upload it".

`purge_expired()` does the work and is easy to test with a fake "now".
`CleanupWorker` calls it periodically on a background thread, started and
stopped by the FastAPI app's lifespan (see app/api/main.py).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from app.agent.memory import ConversationStore
from app.data.store import DatasetNotFoundError, DatasetStore

logger = logging.getLogger(__name__)


def purge_expired(
    store: DatasetStore,
    conversations: ConversationStore,
    ttl_hours: float,
    now: datetime | None = None,
) -> list[str]:
    """Delete datasets older than `ttl_hours`. Returns the deleted ids."""
    if ttl_hours <= 0:
        return []  # 0 (or less) means "keep forever"
    cutoff = (now or datetime.now(UTC)) - timedelta(hours=ttl_hours)
    deleted = []
    for dataset_id in store.list_ids():
        try:
            if store.created_at(dataset_id) > cutoff:
                continue
            store.delete(dataset_id)
        except (DatasetNotFoundError, OSError):
            continue  # deleted concurrently, or a file is busy: try again next round
        conversations.delete_for_dataset(dataset_id)
        deleted.append(dataset_id)
    if deleted:
        logger.info("Deleted %d expired upload(s)", len(deleted))
    return deleted


class CleanupWorker:
    """Runs `task` every `interval_seconds` on a daemon thread until stopped."""

    def __init__(self, task: Callable[[], object], interval_seconds: float) -> None:
        self._task = task
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="upload-cleanup", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _loop(self) -> None:
        while True:
            try:
                self._task()
            except Exception:  # never let one bad run kill the worker
                logger.exception("Upload cleanup failed")
            # Event.wait doubles as an interruptible sleep: stop() wakes it at once.
            if self._stop.wait(self._interval):
                return
