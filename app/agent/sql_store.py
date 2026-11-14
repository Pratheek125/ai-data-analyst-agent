"""Conversation storage in a SQL database (PostgreSQL in production, SQLite in tests).

Same methods as the in-memory `ConversationStore`, so the agent, the API and
the cleanup worker don't change; only `create_conversation_store()` decides
which one to build (from DATABASE_URL).

Design: one row per conversation, with the whole Conversation stored as a JSON
document. A conversation is always read and written as a unit, and it's
small (turn summaries + final code + result previews, never full tables), so
splitting it into turns/steps tables would add joins without benefit. The
`dataset_id` column is separate and indexed because cleanup queries by it.

Why SQLAlchemy Core (not the ORM)? Four simple queries don't need an ORM, and
Core works the same with PostgreSQL and SQLite.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

from app.agent.memory import Conversation, ConversationNotFoundError, ConversationStore

metadata = MetaData()
conversations_table = Table(
    "conversations",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("dataset_id", String(32), nullable=False, index=True),
    Column("data", Text, nullable=False),  # Conversation as JSON
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


class SqlConversationStore(ConversationStore):
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        # Creates the table on first start. A larger project would use migrations
        # (Alembic); one table that only ever gains columns doesn't need them yet.
        metadata.create_all(engine)

    def create(self, dataset_id: str) -> Conversation:
        conversation = Conversation(id=uuid.uuid4().hex, dataset_id=dataset_id)
        now = datetime.now(UTC)
        with self.engine.begin() as conn:
            conn.execute(
                insert(conversations_table).values(
                    id=conversation.id,
                    dataset_id=dataset_id,
                    data=conversation.model_dump_json(),
                    created_at=now,
                    updated_at=now,
                )
            )
        return conversation

    def get(self, conversation_id: str, dataset_id: str | None = None) -> Conversation:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(conversations_table.c.data, conversations_table.c.dataset_id).where(
                    conversations_table.c.id == conversation_id
                )
            ).first()
        if row is None or (dataset_id and row.dataset_id != dataset_id):
            raise ConversationNotFoundError(conversation_id)
        # A fresh object every time: a request that fails halfway can't leave partial state.
        return Conversation.model_validate_json(row.data)

    def save(self, conversation: Conversation) -> None:
        values = dict(data=conversation.model_dump_json(), updated_at=datetime.now(UTC))
        with self.engine.begin() as conn:
            result = conn.execute(
                update(conversations_table)
                .where(conversations_table.c.id == conversation.id)
                .values(**values)
            )
            if result.rowcount == 0:  # saved without create() (e.g. tests): insert it
                conn.execute(
                    insert(conversations_table).values(
                        id=conversation.id,
                        dataset_id=conversation.dataset_id,
                        created_at=values["updated_at"],
                        **values,
                    )
                )

    def delete_for_dataset(self, dataset_id: str) -> int:
        with self.engine.begin() as conn:
            result = conn.execute(
                delete(conversations_table).where(conversations_table.c.dataset_id == dataset_id)
            )
        return result.rowcount

    def delete(self, conversation_id: str) -> Conversation:
        conversation = self.get(conversation_id)
        with self.engine.begin() as conn:
            conn.execute(
                delete(conversations_table).where(conversations_table.c.id == conversation_id)
            )
        return conversation


def create_conversation_store(database_url: str | None) -> ConversationStore:
    """In-memory store without DATABASE_URL (local dev, tests), SQL store with it."""
    if not database_url:
        return ConversationStore()
    # pool_pre_ping: transparently replace connections the database closed while idle.
    return SqlConversationStore(create_engine(database_url, pool_pre_ping=True))
