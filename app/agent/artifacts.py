"""Where saved step results (artifacts) live on disk.

    uploads/<dataset_id>/conversations/<conversation_id>/
        r1.parquet, r2.parquet, ...         results later steps/turns can use
        _pending_s<step>_a<attempt>.parquet  written by each attempt; the chosen
                                             one is renamed to r<k>, the rest deleted

Why "pending" files? Every attempt may write a result, but we only know which
attempt's result to keep after the retry loop ends (a later attempt can be
worse, e.g. crash after an earlier one returned an empty table). Writing to a
per-attempt file and renaming the winner keeps the saved file and the trace
consistent.

Keeping artifacts under the dataset folder means deleting a dataset (Phase 3
auto-expiry) removes its conversations' files too.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_NAME_RE = re.compile(r"^r\d+$")


class ArtifactStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)

    def conversation_dir(self, dataset_id: str, conversation_id: str) -> Path:
        # Same path-traversal protection as DatasetStore: only server-made hex ids.
        if not (_ID_RE.fullmatch(dataset_id) and _ID_RE.fullmatch(conversation_id)):
            raise ValueError("Invalid dataset or conversation id.")
        return self.base_dir / dataset_id / "conversations" / conversation_id

    def path(self, dataset_id: str, conversation_id: str, name: str) -> Path:
        if not _NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid artifact name: {name!r}")
        return self.conversation_dir(dataset_id, conversation_id) / f"{name}.parquet"

    def pending_path(self, dataset_id: str, conversation_id: str, step: int, attempt: int) -> Path:
        directory = self.conversation_dir(dataset_id, conversation_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"_pending_s{step}_a{attempt}.parquet"

    def finalize(self, pending: Path, dataset_id: str, conversation_id: str, name: str) -> Path:
        """Promote a pending attempt file to the artifact `name`."""
        target = self.path(dataset_id, conversation_id, name)
        pending.replace(target)
        return target

    def discard_pending(self, dataset_id: str, conversation_id: str) -> None:
        directory = self.conversation_dir(dataset_id, conversation_id)
        for leftover in directory.glob("_pending_*.parquet"):
            leftover.unlink(missing_ok=True)

    def delete(self, dataset_id: str, conversation_id: str, name: str) -> None:
        self.path(dataset_id, conversation_id, name).unlink(missing_ok=True)

    def delete_conversation(self, dataset_id: str, conversation_id: str) -> None:
        shutil.rmtree(self.conversation_dir(dataset_id, conversation_id), ignore_errors=True)
