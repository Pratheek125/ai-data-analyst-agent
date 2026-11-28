"""Summary number checking (app/agent/grounding.py).

Includes a replay of a real failure seen with a local 7B model on IPL data:
correct code returned "Mumbai Indians", and the summary invented win counts.
"""

import json

import pytest

from app.agent.artifacts import ArtifactStore
from app.agent.grounding import numbers_in_text, result_numbers, ungrounded_numbers
from app.agent.loop import AgentConfig, AgentService
from app.agent.memory import ConversationStore
from app.llm.providers import FakeLLMClient
from app.models import ScalarResult, TableResult, TextResult

# --- unit tests ----------------------------------------------------------------------


def test_numbers_in_text() -> None:
    found = numbers_in_text("Revenue was 430,791.59 (38.4%) in 2024 for r1 and S2021199.")
    assert found == [(430791.59, 2, False), (38.4, 1, True), (2024.0, 0, False)]


TABLE = TableResult(
    columns=["region", "revenue"],
    rows=[["North", 120638.4], ["South", 87774.13]],
    total_rows=2,
    truncated=False,
)


@pytest.mark.parametrize(
    "summary",
    [
        "North leads with 120,638.40.",  # exact, with commas
        "North leads with about 120,638.",  # rounded
        "South had 87,774.13, the lowest of the 2 regions.",  # row count
        "North earned roughly 120,600.",  # within the 0.5% slack
        "No numbers at all.",
    ],
)
def test_grounded_summaries_pass(summary: str) -> None:
    assert ungrounded_numbers(summary, result_numbers(TABLE)) == []


def test_invented_numbers_are_flagged() -> None:
    summary = "North has 120,638.40, South 87,774.13, and West 99,000."
    assert ungrounded_numbers(summary, result_numbers(TABLE)) == ["99,000"]


def test_percentages_match_fractions_and_numbers_inside_strings_count() -> None:
    assert ungrounded_numbers("Pass rate: 94.2%", result_numbers(ScalarResult(value=0.9417))) == []
    month = result_numbers(TextResult(value="2024-11"))
    assert ungrounded_numbers("The best month was 2024-11.", month) == []


# --- end to end: the IPL replay ---------------------------------------------------------


def run_agent(store, executor, dataset, replies, **config):
    llm = FakeLLMClient.scripted(replies)
    agent = AgentService(
        llm=llm,
        store=store,
        executor=executor,
        conversations=ConversationStore(),
        artifacts=ArtifactStore(store.base_dir),
        config=AgentConfig(**config),
    )
    return agent.ask(dataset.dataset_id, "Which city has the highest total sales?"), llm


PLAN = json.dumps({"steps": [{"goal": "City with the highest total sales", "needs_chart": False}]})
CODE = "```python\nresult = df.groupby('city')['sales'].sum().idxmax()\n```"  # → "Delhi"
INVENTED = "Delhi leads.\n- **Delhi**: 10 wins\n- **Mumbai**: 9 wins\n- **Pune**: 8 wins"
HONEST = "Delhi has the highest total sales."


def test_invented_numbers_trigger_one_rewrite(store, executor, small_dataset) -> None:
    resp, llm = run_agent(store, executor, small_dataset, [PLAN, CODE, INVENTED, HONEST])
    assert resp.summary == HONEST
    assert resp.summary_warning is None
    assert llm.purposes == ["plan", "code", "summary", "summary"]
    feedback = llm.calls[-1][1][-1].content
    assert "10, 9, 8" in feedback  # the model is told exactly which numbers are unsupported


def test_warning_when_the_rewrite_still_invents(store, executor, small_dataset) -> None:
    resp, _ = run_agent(store, executor, small_dataset, [PLAN, CODE, INVENTED, INVENTED])
    assert resp.summary_warning is not None
    assert "10, 9, 8" in resp.summary_warning


def test_grounded_summary_needs_no_rewrite(store, executor, small_dataset) -> None:
    resp, llm = run_agent(
        store, executor, small_dataset, [PLAN, CODE, "Delhi tops 5 rows of data."]
    )
    # "5" is the dataset's row count: allowed.
    assert resp.summary_warning is None and llm.purposes.count("summary") == 1


def test_check_can_be_disabled(store, executor, small_dataset) -> None:
    resp, llm = run_agent(
        store, executor, small_dataset, [PLAN, CODE, INVENTED], verify_summary=False
    )
    assert resp.summary == INVENTED and llm.purposes.count("summary") == 1
