"""SqlConversationStore must behave exactly like the in-memory store.

The same behavioural tests run against both implementations (parametrised
fixture), which is the simplest way to prove they are interchangeable.
"""

import os

import pytest
from sqlalchemy import create_engine, delete

from app.agent.memory import ArtifactRef, ConversationNotFoundError, ConversationStore, Turn
from app.agent.sql_store import SqlConversationStore, conversations_table, create_conversation_store

A, B = "a" * 32, "b" * 32


# e.g. TEST_POSTGRES_URL=postgresql+psycopg://postgres:test@localhost:5432/analyst
POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL")


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "memory":
        return ConversationStore()
    if request.param == "sqlite":
        return SqlConversationStore(create_engine(f"sqlite:///{tmp_path / 'conv.db'}"))
    if not POSTGRES_URL:
        pytest.skip("set TEST_POSTGRES_URL to run against PostgreSQL")
    sql_store = SqlConversationStore(create_engine(POSTGRES_URL))
    with sql_store.engine.begin() as conn:  # start each test from an empty table
        conn.execute(delete(conversations_table))
    return sql_store


def test_create_get_roundtrip(store) -> None:
    conv = store.create(A)
    conv.turns.append(Turn(question="Total?", summary="42."))
    conv.artifacts["r1"] = ArtifactRef(
        name="r1", source="s", columns=["a"], dtypes=["int64"], n_rows=1, preview_rows=[[1]]
    )
    conv.new_artifact_name()
    store.save(conv)

    loaded = store.get(conv.id, A)
    assert loaded == conv
    assert loaded.next_artifact == 2


def test_get_returns_independent_copies(store) -> None:
    conv = store.create(A)
    loaded = store.get(conv.id)
    loaded.turns.append(Turn(question="q", summary="s"))  # not saved
    assert store.get(conv.id).turns == []


def test_dataset_scoping_and_missing(store) -> None:
    conv = store.create(A)
    with pytest.raises(ConversationNotFoundError):
        store.get(conv.id, B)
    with pytest.raises(ConversationNotFoundError):
        store.get("0" * 32)


def test_delete_and_delete_for_dataset(store) -> None:
    keep, gone1, gone2 = store.create(B), store.create(A), store.create(A)
    assert store.delete_for_dataset(A) == 2
    with pytest.raises(ConversationNotFoundError):
        store.get(gone1.id)
    assert store.delete(keep.id).id == keep.id
    with pytest.raises(ConversationNotFoundError):
        store.delete(keep.id)
    del gone2


def test_artifact_order_survives_storage(store) -> None:
    conv = store.create(A)
    for name in ["r3", "r1", "r2"]:
        conv.artifacts[name] = ArtifactRef(
            name=name, source="s", columns=[], dtypes=[], n_rows=0, preview_rows=[]
        )
    store.save(conv)
    assert list(store.get(conv.id).artifacts) == ["r3", "r1", "r2"]  # eviction relies on order


def test_sql_store_survives_restart(tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'conv.db'}"
    conv = SqlConversationStore(create_engine(url)).create(A)
    assert SqlConversationStore(create_engine(url)).get(conv.id).dataset_id == A


def test_factory() -> None:
    assert type(create_conversation_store(None)) is ConversationStore
    assert isinstance(create_conversation_store("sqlite://"), SqlConversationStore)
