"""HTTP endpoints. Each handler is thin: validate input, call the store or the
service, and translate domain exceptions into HTTP status codes.

    GET    /health                 liveness + which LLM is configured
    POST   /datasets               upload a CSV → DatasetInfo
    GET    /datasets/{id}          fetch a dataset's metadata
    DELETE /datasets/{id}          delete an upload + its results and conversations
    POST   /ask                    agent: plan, code, retry, summarise → AgentResponse
    POST   /ask/single             Phase 1 single-shot baseline → AskResponse
    GET    /conversations/{id}     questions and answers so far
    DELETE /conversations/{id}     forget a conversation and its saved results

Expensive endpoints (/ask, /ask/single, POST /datasets) are rate-limited per
client (app/security/rate_limit.py) and answer 429 with Retry-After when exceeded.

Handlers are plain `def` (not `async def`) because the work they do (DuckDB,
subprocess, LLM SDK calls) is blocking. FastAPI runs sync handlers in a
threadpool, so they don't block the server's event loop.
"""

from __future__ import annotations

from pathlib import PurePath

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, status

from app.agent.memory import ConversationNotFoundError
from app.api.deps import (
    AgentDep,
    AnalystDep,
    ArtifactsDep,
    ConversationsDep,
    SettingsDep,
    StoreDep,
)
from app.data.store import DatasetNotFoundError, InvalidDatasetError
from app.llm.base import LLMError
from app.models import (
    AgentAskRequest,
    AgentResponse,
    AskRequest,
    AskResponse,
    ConversationTurnView,
    ConversationView,
    DatasetInfo,
)
from app.security.rate_limit import rate_limited

router = APIRouter()


@router.get("/health")
def health(analyst: AnalystDep, settings: SettingsDep) -> dict[str, str | float]:
    return {
        "status": "ok",
        "llm_provider": analyst.llm.provider,
        "llm_model": analyst.llm.model,
        # "docker" = isolated; "subprocess" = NOT isolated from network/files.
        "sandbox": analyst.executor.backend,
        "upload_ttl_hours": settings.upload_ttl_hours,
    }


@router.post(
    "/datasets",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limited("upload"))],
)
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


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: str, store: StoreDep, conversations: ConversationsDep) -> Response:
    """Delete an upload now, with its saved results and conversations."""
    try:
        store.delete(dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.") from exc
    conversations.delete_for_dataset(dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/ask", dependencies=[Depends(rate_limited("ask"))])
def ask(request: AgentAskRequest, agent: AgentDep) -> AgentResponse:
    try:
        return agent.ask(request.dataset_id, request.question, request.conversation_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.") from exc
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "Conversation not found for this dataset."
        ) from exc
    except LLMError as exc:
        # 502 Bad Gateway: *our* server is fine, the upstream LLM provider failed.
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc


@router.post("/ask/single", dependencies=[Depends(rate_limited("ask"))])
def ask_single(request: AskRequest, analyst: AnalystDep) -> AskResponse:
    try:
        return analyst.ask(request.dataset_id, request.question)
    except DatasetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.") from exc
    except LLMError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, conversations: ConversationsDep) -> ConversationView:
    try:
        conv = conversations.get(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.") from exc
    return ConversationView(
        conversation_id=conv.id,
        dataset_id=conv.dataset_id,
        turns=[ConversationTurnView(question=t.question, summary=t.summary) for t in conv.turns],
        saved_results=list(conv.artifacts),
    )


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: str, conversations: ConversationsDep, artifacts: ArtifactsDep
) -> Response:
    try:
        conv = conversations.delete(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.") from exc
    artifacts.delete_conversation(conv.dataset_id, conv.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
