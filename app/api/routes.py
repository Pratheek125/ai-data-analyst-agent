"""HTTP endpoints. Each handler is thin: validate input, call the store or the
service, and translate domain exceptions into HTTP status codes.

    GET  /health              liveness + which LLM is configured
    POST /datasets            upload a CSV → DatasetInfo
    GET  /datasets/{id}       fetch a dataset's metadata
    POST /ask                 ask a question → AskResponse

Handlers are plain `def` (not `async def`) because the work they do (DuckDB,
subprocess, LLM SDK calls) is blocking. FastAPI runs sync handlers in a
threadpool, so they don't block the server's event loop.
"""

from __future__ import annotations

from pathlib import PurePath

from fastapi import APIRouter, HTTPException, UploadFile, status

from app.api.deps import AnalystDep, SettingsDep, StoreDep
from app.data.store import DatasetNotFoundError, InvalidDatasetError
from app.llm.base import LLMError
from app.models import AskRequest, AskResponse, DatasetInfo

router = APIRouter()


@router.get("/health")
def health(analyst: AnalystDep) -> dict[str, str]:
    return {"status": "ok", "llm_provider": analyst.llm.provider, "llm_model": analyst.llm.model}


@router.post("/datasets", status_code=status.HTTP_201_CREATED)
def upload_dataset(
    file: UploadFile,
    store: StoreDep,
    settings: SettingsDep,
) -> DatasetInfo:
    # Only keep the base name: never trust client-supplied paths.
    filename = PurePath(file.filename or "upload.csv").name
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only .csv files are supported.")

    # Read at most limit+1 bytes: enough to detect "too big" without loading
    # an arbitrarily large upload into memory.
    limit = settings.max_upload_mb * 1024 * 1024
    content = file.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File is larger than {settings.max_upload_mb} MB.",
        )

    try:
        return store.save_csv(filename, content)
    except InvalidDatasetError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str, store: StoreDep) -> DatasetInfo:
    try:
        return store.get(dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.") from exc


@router.post("/ask")
def ask(request: AskRequest, analyst: AnalystDep) -> AskResponse:
    try:
        return analyst.ask(request.dataset_id, request.question)
    except DatasetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.") from exc
    except LLMError as exc:
        # 502 Bad Gateway: *our* server is fine, the upstream LLM provider failed.
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
