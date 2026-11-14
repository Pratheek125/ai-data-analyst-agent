"""FastAPI application factory.

`create_app()` builds the long-lived objects (settings, LLM client, dataset
store, executor, service) once at startup and stores them on `app.state`.
Routes fetch them through small dependency functions (see deps.py).

Why a factory function instead of a module-level `app = FastAPI()` that wires
everything at import time? Tests can call `create_app(settings=..., llm=...)`
to get a fully isolated app with a fake LLM and a temp upload folder.

Run with:  uvicorn app.api.main:create_app --factory --reload
(`--factory` tells uvicorn to call create_app() itself, so merely importing this
module, e.g. in tests, has no side effects.)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent.artifacts import ArtifactStore
from app.agent.loop import AgentConfig, AgentService
from app.agent.sql_store import create_conversation_store
from app.api.routes import router
from app.config import Settings, get_settings
from app.data.cleanup import CleanupWorker, purge_expired
from app.data.store import DatasetStore
from app.executor.sandbox import create_executor
from app.llm import LLMClient, create_llm_client
from app.observability.tracing import Tracer, create_tracer
from app.security.rate_limit import RateLimiter
from app.services.analyst import AnalystService

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None, llm: LLMClient | None = None, tracer: Tracer | None = None
) -> FastAPI:
    settings = settings or get_settings()
    tracer = tracer or create_tracer(
        settings.langfuse_public_key,
        settings.langfuse_secret_key.get_secret_value() if settings.langfuse_secret_key else None,
        settings.langfuse_host,
        capture_content=settings.langfuse_capture_content,
        environment=settings.app_environment,
    )
    # Fail fast at startup if the config is wrong (e.g. provider set but key missing),
    # rather than on the first user request.
    llm = llm or create_llm_client(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Runs at server start/stop: the upload-expiry background worker."""
        worker = CleanupWorker(
            lambda: purge_expired(
                app.state.store, app.state.conversations, settings.upload_ttl_hours
            ),
            interval_seconds=settings.cleanup_interval_minutes * 60,
        )
        worker.start()  # its first run happens immediately
        yield
        worker.stop()
        tracer.flush()  # send any buffered traces before the process exits

    app = FastAPI(
        lifespan=lifespan,
        title="AI Data Analyst Agent",
        version="0.3.0",
        description=(
            "Upload a CSV, ask questions in plain English, get answers computed with pandas."
        ),
    )

    store = DatasetStore(settings.upload_dir)
    # Docker sandbox or local subprocess, per EXEC_BACKEND (fails fast if
    # EXEC_BACKEND=docker but Docker/the image is missing).
    executor = create_executor(settings)
    conversations = create_conversation_store(
        settings.database_url.get_secret_value() if settings.database_url else None
    )
    artifacts = ArtifactStore(settings.upload_dir)
    app.state.settings = settings
    app.state.rate_limiters = {
        "ask": RateLimiter(settings.rate_limit_ask_per_minute, window_seconds=60),
        "upload": RateLimiter(settings.rate_limit_uploads_per_hour, window_seconds=3600),
    }
    app.state.store = store
    app.state.conversations = conversations
    app.state.artifacts = artifacts
    # Phase 1 single-shot pipeline, kept as a baseline (POST /ask/single).
    app.state.analyst = AnalystService(llm=llm, store=store, executor=executor)
    # Phase 2 agent (POST /ask).
    app.state.agent = AgentService(
        llm=llm,
        store=store,
        executor=executor,
        conversations=conversations,
        artifacts=artifacts,
        config=AgentConfig.from_settings(settings),
        tracer=tracer,
    )

    app.include_router(router)
    logger.info(
        "Started with LLM provider=%s model=%s, sandbox=%s, tracing=%s",
        llm.provider,
        llm.model,
        executor.backend,
        tracer.name,
    )
    return app
