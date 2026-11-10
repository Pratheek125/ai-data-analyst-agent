"""FastAPI dependencies: hand shared objects from `app.state` to route handlers.

Routes declare what they need with a type alias, e.g. `def f(store: StoreDep)`,
instead of reaching for globals. `Annotated[T, Depends(fn)]` is FastAPI's
recommended style: the parameter's type is still `T` for editors and type
checkers, and FastAPI calls `fn` to provide the value.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.agent.artifacts import ArtifactStore
from app.agent.loop import AgentService
from app.agent.memory import ConversationStore
from app.config import Settings
from app.data.store import DatasetStore
from app.services.analyst import AnalystService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> DatasetStore:
    return request.app.state.store


def get_analyst(request: Request) -> AnalystService:
    return request.app.state.analyst


def get_agent(request: Request) -> AgentService:
    return request.app.state.agent


def get_conversations(request: Request) -> ConversationStore:
    return request.app.state.conversations


def get_artifacts(request: Request) -> ArtifactStore:
    return request.app.state.artifacts


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
StoreDep = Annotated[DatasetStore, Depends(get_store)]
AnalystDep = Annotated[AnalystService, Depends(get_analyst)]
AgentDep = Annotated[AgentService, Depends(get_agent)]
ConversationsDep = Annotated[ConversationStore, Depends(get_conversations)]
ArtifactsDep = Annotated[ArtifactStore, Depends(get_artifacts)]
