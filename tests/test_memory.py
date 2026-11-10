"""Conversation memory: what carries between questions, and how it is trimmed."""

import json

import pytest

from app.agent.artifacts import ArtifactStore
from app.agent.loop import AgentConfig, AgentService
from app.agent.memory import (
    Conversation,
    ConversationNotFoundError,
    ConversationStore,
    StepRecord,
    Turn,
    estimate_tokens,
    render_history,
)
from app.llm.providers import FakeLLMClient


def plan(goal: str) -> str:
    return json.dumps({"steps": [{"goal": goal, "needs_chart": False}]})


def code(src: str) -> str:
    return f"```python\n{src}\n```"


@pytest.fixture
def agent_parts(store, executor):
    conversations = ConversationStore()

    def make(llm: FakeLLMClient, **config) -> AgentService:
        return AgentService(
            llm=llm,
            store=store,
            executor=executor,
            conversations=conversations,
            artifacts=ArtifactStore(store.base_dir),
            config=AgentConfig(**config),
        )

    return make, conversations


def test_follow_up_sees_previous_turn_and_reuses_its_result(agent_parts, small_dataset) -> None:
    make, _ = agent_parts
    llm = FakeLLMClient.scripted(
        [
            # Turn 1
            plan("Total sales per city"),
            code("result = df.groupby('city')['sales'].sum().sort_values(ascending=False)"),
            "Mumbai leads with 300. Pune is lowest.",
            # Turn 2 (follow-up uses r1 from turn 1)
            plan("Share of total sales for the top city from r1"),
            code("result = float(r1['sales'].iloc[0] / r1['sales'].sum())"),
            "The top city has 45% of sales.",
        ]
    )
    agent = make(llm)
    first = agent.ask(small_dataset.dataset_id, "Sales by city?")
    second = agent.ask(
        small_dataset.dataset_id, "What share is the top one?", first.conversation_id
    )

    assert second.conversation_id == first.conversation_id
    assert second.steps[0].status == "succeeded"
    assert second.steps[0].attempts[0].execution.result.value == pytest.approx(0.45)

    turn2_plan_prompt = llm.calls[3][1][0].content
    assert "## Conversation so far" in turn2_plan_prompt
    assert "Q: Sales by city?" in turn2_plan_prompt
    assert "Mumbai leads with 300." in turn2_plan_prompt
    assert "groupby('city')" in turn2_plan_prompt  # previous code is carried
    turn2_code_prompt = llm.calls[4][1][0].content
    assert "- r1: from turn 1, step 1" in turn2_code_prompt


def test_failed_attempts_are_not_remembered(agent_parts, small_dataset) -> None:
    make, conversations = agent_parts
    llm = FakeLLMClient.scripted(
        [
            plan("Total"),
            code("result = df['Sales'].sum()"),
            code("result = df['sales'].sum()"),
            "1000.",
        ]
    )
    resp = make(llm).ask(small_dataset.dataset_id, "Total?")
    conv = conversations.get(resp.conversation_id)
    history = render_history(conv, full_turns=4, token_budget=3000)
    assert "df['sales'].sum()" in history
    assert "df['Sales']" not in history and "KeyError" not in history


def test_old_artifacts_are_evicted(agent_parts, small_dataset, store) -> None:
    make, conversations = agent_parts
    replies = []
    for i in range(3):
        replies += [plan(f"q{i}"), code("result = df.head(2)"), f"Answer {i}."]
    agent = make(FakeLLMClient.scripted(replies), max_artifacts=2)

    conv_id = None
    for i in range(3):
        conv_id = agent.ask(small_dataset.dataset_id, f"q{i}", conv_id).conversation_id

    conv = conversations.get(conv_id)
    assert list(conv.artifacts) == ["r2", "r3"]
    conv_dir = ArtifactStore(store.base_dir).conversation_dir(small_dataset.dataset_id, conv_id)
    assert sorted(p.name for p in conv_dir.iterdir()) == ["r2.parquet", "r3.parquet"]
    assert "result no longer saved" in render_history(conv, 4, 3000)


# --- trimming ----------------------------------------------------------------


def long_conversation(n_turns: int) -> Conversation:
    turns = [
        Turn(
            question=f"Question number {i}?",
            summary=f"Answer {i} first sentence. " + "More detail. " * 40,
            steps=[StepRecord(goal=f"goal {i}", code="result = 1\n" * 30, result_text="value: 1")],
        )
        for i in range(1, n_turns + 1)
    ]
    return Conversation(id="c" * 32, dataset_id="d" * 32, turns=turns)


def test_recent_turns_full_older_condensed_when_budget_allows() -> None:
    text = render_history(long_conversation(6), full_turns=4, token_budget=100_000)
    assert "- Turn 1: Q: Question number 1? → A: Answer 1 first sentence." in text
    assert "Turn 2: Q:" in text  # also condensed
    for n in (3, 4, 5, 6):
        assert f"Turn {n}\nQ: Question number {n}?" in text


@pytest.mark.parametrize("budget", [300, 600, 1200])
def test_history_fits_budget_and_keeps_latest_turn(budget: int) -> None:
    text = render_history(long_conversation(10), full_turns=4, token_budget=budget)
    assert estimate_tokens(text) <= budget
    assert "Turn 10\nQ: Question number 10?" in text  # latest is always in full


def test_tiny_budget_still_returns_latest_turn() -> None:
    text = render_history(long_conversation(5), full_turns=4, token_budget=10)
    assert "Question number 5?" in text
    assert "Question number 4?" not in text


def test_empty_conversation_renders_nothing() -> None:
    assert render_history(Conversation(id="c" * 32, dataset_id="d" * 32), 4, 3000) == ""


# --- store ---------------------------------------------------------------------


def test_store_scopes_conversations_to_their_dataset() -> None:
    store = ConversationStore()
    conv = store.create("a" * 32)
    assert store.get(conv.id, "a" * 32).id == conv.id
    with pytest.raises(ConversationNotFoundError):
        store.get(conv.id, "b" * 32)
    with pytest.raises(ConversationNotFoundError):
        store.get("nope")


def test_store_returns_copies() -> None:
    store = ConversationStore()
    conv = store.create("a" * 32)
    conv.turns.append(Turn(question="q", summary="s"))  # not saved
    assert store.get(conv.id).turns == []
