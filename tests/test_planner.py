import pytest

from app.agent.planner import PlanParseError, make_plan, parse_plan
from app.agent.prompts import error_feedback, render_result_preview, trim_error
from app.models import PlanStep, ScalarResult, TableResult


def test_parses_clean_json() -> None:
    steps = parse_plan('{"steps": [{"goal": "Total revenue", "needs_chart": false}]}', 4)
    assert steps == [PlanStep(goal="Total revenue", needs_chart=False)]


def test_parses_fenced_json_with_prose() -> None:
    text = 'Here is the plan:\n```json\n{"steps": [{"goal": "A", "needs_chart": true}]}\n```'
    assert parse_plan(text, 4) == [PlanStep(goal="A", needs_chart=True)]


def test_parses_bare_list() -> None:
    assert parse_plan('[{"goal": "A"}, {"goal": "B"}]', 4) == [
        PlanStep(goal="A"),
        PlanStep(goal="B"),
    ]


def test_truncates_to_max_steps() -> None:
    text = '{"steps": [' + ", ".join(f'{{"goal": "g{i}"}}' for i in range(6)) + "]}"
    assert [s.goal for s in parse_plan(text, 3)] == ["g0", "g1", "g2"]


def test_skips_malformed_steps() -> None:
    assert parse_plan('{"steps": [{"goal": ""}, {"nope": 1}, {"goal": "ok"}]}', 4) == [
        PlanStep(goal="ok")
    ]


@pytest.mark.parametrize(
    "text", ["no json here", "{not valid json}", '{"steps": []}', '{"other": 1}']
)
def test_unusable_replies_raise(text: str) -> None:
    with pytest.raises(PlanParseError):
        parse_plan(text, 4)


def _call_returning(reply: str):
    calls = []

    def call(system, messages, purpose):
        calls.append(purpose)
        return reply

    return call, calls


def test_make_plan_falls_back_to_single_step() -> None:
    call, calls = _call_returning("Sorry, I can't plan that.")
    plan, source = make_plan(
        call, dataset_text="d", memory_text="", question="Total sales?", max_steps=4
    )
    assert source == "fallback"
    assert plan == [PlanStep(goal="Total sales?")]
    assert calls == ["plan"]


def test_make_plan_disabled_makes_no_llm_call() -> None:
    call, calls = _call_returning("{}")
    plan, source = make_plan(
        call, dataset_text="d", memory_text="", question="Q?", max_steps=4, enabled=False
    )
    assert (plan, source, calls) == ([PlanStep(goal="Q?")], "disabled", [])


# --- prompt helpers -------------------------------------------------------------


def test_trim_error_keeps_the_end() -> None:
    error = "\n".join(f"line {i}" for i in range(100))
    trimmed = trim_error(error)
    assert trimmed.endswith("line 99")
    assert "line 0\n" not in trimmed


def test_key_error_feedback_lists_columns() -> None:
    text = error_feedback("KeyError: 'Revenue'", ["region", "revenue"], ["r1"])
    assert "Available columns in `df`: region, revenue." in text
    assert "r1" in text


def test_other_errors_do_not_list_columns() -> None:
    assert "Available columns" not in error_feedback("ZeroDivisionError", ["a"], [])


def test_render_result_preview() -> None:
    table = TableResult(
        columns=["region", "revenue"], rows=[["N", 1.23456789]] * 12, total_rows=12, truncated=False
    )
    text = render_result_preview(table, max_rows=2)
    assert text.splitlines()[0] == "table, 12 rows × 2 columns: region, revenue"
    assert '["N", 1.2346]' in text
    assert "10 more rows" in text
    assert render_result_preview(ScalarResult(value=5)) == "value: 5"
