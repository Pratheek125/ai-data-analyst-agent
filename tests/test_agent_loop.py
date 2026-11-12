"""Agent-loop tests. Every LLM reply is scripted with FakeLLMClient.scripted,
so each test spells out exactly what the "model" says at each stage; the code
really runs in the sandbox against the small cities dataset:

    city,  month,      sales, returns
    Pune   2024-01-01  100    2
    Pune   2024-02-01  150    (missing)
    Delhi  2024-01-01  200    5
    Delhi  2024-02-01  250    1
    Mumbai 2024-01-01  300    0
"""

import json

import pytest

from app.agent.artifacts import ArtifactStore
from app.agent.loop import AgentConfig, AgentService
from app.agent.memory import ConversationStore
from app.llm.providers import DEMO_SUMMARY, FakeLLMClient
from app.models import ScalarResult


def plan(*goals: str, chart: bool = False) -> str:
    return json.dumps({"steps": [{"goal": g, "needs_chart": chart} for g in goals]})


def code(src: str) -> str:
    return f"```python\n{src}\n```"


SUMMARY = "Delhi sells the most."


@pytest.fixture
def make_agent(store, executor):
    def _make(llm: FakeLLMClient, **config) -> AgentService:
        return AgentService(
            llm=llm,
            store=store,
            executor=executor,
            conversations=ConversationStore(),
            artifacts=ArtifactStore(store.base_dir),
            config=AgentConfig(**config),
        )

    return _make


def test_single_step_success(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted(
        [plan("Total sales per city"), code("result = df.groupby('city')['sales'].sum()"), SUMMARY]
    )
    resp = make_agent(llm).ask(small_dataset.dataset_id, "Which city sells most?")

    assert resp.success and resp.summary == SUMMARY
    assert resp.plan_source == "llm"
    assert llm.purposes == ["plan", "code", "summary"]
    assert resp.llm_calls == 3
    [step] = resp.steps
    assert step.status == "succeeded" and step.chosen_attempt == 1
    assert step.artifact == "r1"


def test_retries_after_error_with_traceback_and_columns(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted(
        [
            plan("Total sales"),
            code("result = df['Sales'].sum()"),  # wrong case → KeyError
            code("result = df['sales'].sum()"),
            SUMMARY,
        ]
    )
    resp = make_agent(llm).ask(small_dataset.dataset_id, "Total sales?")

    first, second = resp.steps[0].attempts
    assert first.problem == "error" and "KeyError" in first.execution.error
    assert "Available columns in `df`: city, month, sales, returns." in first.feedback
    assert second.problem is None
    assert second.execution.result == ScalarResult(value=1000)
    assert llm.purposes == ["plan", "code", "fix", "summary"]

    # The fix call sees the original prompt, its own failed code, and the error.
    fix_messages = llm.calls[2][1]
    assert [m.role for m in fix_messages] == ["user", "assistant", "user"]
    assert "df['Sales']" in fix_messages[1].content
    assert "KeyError" in fix_messages[2].content


def test_gives_up_after_max_attempts(make_agent, small_dataset) -> None:
    bad = code("result = df['nope'].sum()")
    llm = FakeLLMClient.scripted([plan("Total"), bad, bad, bad])
    resp = make_agent(llm).ask(small_dataset.dataset_id, "Total?")

    assert not resp.success
    assert resp.steps[0].status == "failed"
    assert len(resp.steps[0].attempts) == 3
    # No summary call when nothing succeeded: a deterministic message instead.
    assert llm.purposes == ["plan", "code", "fix", "fix"]
    assert "couldn't answer" in resp.summary and "KeyError" in resp.summary


def test_max_attempts_one_disables_self_correction(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted([plan("Total"), code("result = df['nope']")])
    resp = make_agent(llm, max_attempts=1).ask(small_dataset.dataset_id, "Total?")
    assert llm.purposes == ["plan", "code"]
    assert resp.steps[0].attempts[0].feedback is None


def test_empty_result_is_retried_as_soft_failure(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted(
        [
            plan("Rows for Pune"),
            code("result = df[df['city'] == 'pune']"),  # wrong case → 0 rows
            code("result = df[df['city'] == 'Pune']"),
            SUMMARY,
        ]
    )
    resp = make_agent(llm).ask(small_dataset.dataset_id, "Show pune")
    first, second = resp.steps[0].attempts
    assert first.problem == "soft" and "empty" in first.feedback
    assert second.execution.result.total_rows == 2
    assert resp.steps[0].chosen_attempt == 2


def test_soft_result_is_accepted_on_last_attempt(make_agent, small_dataset) -> None:
    empty = code("result = df[df['sales'] > 1000]")  # genuinely empty
    llm = FakeLLMClient.scripted([plan("Sales over 1000"), empty, empty, SUMMARY])
    resp = make_agent(llm, max_attempts=2).ask(small_dataset.dataset_id, "Any sales > 1000?")
    step = resp.steps[0]
    assert step.status == "succeeded" and step.chosen_attempt == 2
    assert step.attempts[-1].problem == "soft"


def test_missing_required_chart_is_retried(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted(
        [
            plan("Sales per city as a bar chart", chart=True),
            code("result = df.groupby('city')['sales'].sum()"),
            code(
                "result = df.groupby('city')['sales'].sum()\n"
                "fig = px.bar(result.reset_index(), x='city', y='sales')"
            ),
            SUMMARY,
        ]
    )
    resp = make_agent(llm).ask(small_dataset.dataset_id, "Chart sales per city")
    first, second = resp.steps[0].attempts
    assert first.problem == "soft" and "chart" in first.feedback
    assert second.execution.chart_json is not None


def test_bad_attempt_after_good_soft_attempt_keeps_the_soft_one(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted(
        [
            plan("Sales over 1000"),
            code("result = df[df['sales'] > 1000]"),  # empty → soft
            code("result = df['nope']"),  # crashes
            SUMMARY,
        ]
    )
    resp = make_agent(llm, max_attempts=2).ask(small_dataset.dataset_id, "Sales > 1000?")
    step = resp.steps[0]
    assert step.status == "succeeded" and step.chosen_attempt == 1


def test_multi_step_drill_down_uses_previous_result(make_agent, small_dataset, store) -> None:
    llm = FakeLLMClient.scripted(
        [
            plan("Total sales per city", "Monthly sales for the city with the lowest total"),
            code("result = df.groupby('city')['sales'].sum().sort_values()"),
            code(
                "worst = r1.iloc[0]['city']\nresult = df[df['city'] == worst][['month', 'sales']]"
            ),
            SUMMARY,
        ]
    )
    resp = make_agent(llm).ask(
        small_dataset.dataset_id, "Compare cities, then drill into the worst"
    )

    assert [s.status for s in resp.steps] == ["succeeded", "succeeded"]
    assert [s.artifact for s in resp.steps] == ["r1", "r2"]
    step2_result = resp.steps[1].attempts[0].execution.result
    assert step2_result.total_rows == 2  # Pune has the lowest total (250)

    # Step 2's prompt told the model about r1 and that step 1 is done.
    step2_prompt = llm.calls[2][1][0].content
    assert "- r1: from turn 1, step 1" in step2_prompt
    assert "[done → saved as r1]" in step2_prompt

    # Only the chosen results remain on disk; pending attempt files are cleaned up.
    conv_dir = ArtifactStore(store.base_dir).conversation_dir(
        small_dataset.dataset_id, resp.conversation_id
    )
    assert sorted(p.name for p in conv_dir.iterdir()) == ["r1.parquet", "r2.parquet"]


def test_failed_step_does_not_stop_later_steps(make_agent, small_dataset) -> None:
    bad = code("result = df['nope']")
    llm = FakeLLMClient.scripted(
        [plan("Broken step", "Total sales"), bad, code("result = df['sales'].sum()"), SUMMARY]
    )
    resp = make_agent(llm, max_attempts=1).ask(small_dataset.dataset_id, "Q")
    assert [s.status for s in resp.steps] == ["failed", "succeeded"]
    assert resp.success
    summary_prompt = llm.calls[-1][1][0].content
    assert "Status: failed" in summary_prompt and "value: 1000" in summary_prompt


def test_reply_without_code_counts_as_failed_attempt(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted([plan("Total"), "", code("result = 1"), SUMMARY])
    resp = make_agent(llm).ask(small_dataset.dataset_id, "Q")
    assert resp.steps[0].attempts[0].problem == "error"
    assert resp.steps[0].status == "succeeded"


def test_planning_disabled_uses_question_as_single_step(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted([code("result = 1"), SUMMARY])
    resp = make_agent(llm, enable_planning=False).ask(small_dataset.dataset_id, "How many?")
    assert resp.plan_source == "disabled"
    assert resp.plan[0].goal == "How many?"
    assert llm.purposes == ["code", "summary"]


def test_unusable_plan_falls_back_to_single_step(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted(["I think you should...", code("result = 1"), SUMMARY])
    resp = make_agent(llm).ask(small_dataset.dataset_id, "How many?")
    assert resp.plan_source == "fallback"
    assert len(resp.steps) == 1


def test_demo_mode_runs_end_to_end(make_agent, small_dataset) -> None:
    resp = make_agent(FakeLLMClient()).ask(small_dataset.dataset_id, "anything")
    assert [s.status for s in resp.steps] == ["succeeded", "succeeded"]
    assert resp.steps[1].attempts[-1].execution.chart_json is not None
    assert resp.summary == DEMO_SUMMARY


def test_blocked_code_gets_policy_feedback_and_is_fixed(make_agent, small_dataset) -> None:
    llm = FakeLLMClient.scripted(
        [
            plan("Total sales"),
            code("import os\nresult = df['sales'].sum()"),
            code("result = df['sales'].sum()"),
            SUMMARY,
        ]
    )
    resp = make_agent(llm).ask(small_dataset.dataset_id, "Total sales?")
    first, second = resp.steps[0].attempts
    assert first.execution.blocked and first.problem == "error"
    assert "SafetyPolicyError" in first.feedback
    assert second.execution.result == ScalarResult(value=1000)
