"""Evaluation runner: oracle sanity check, resumable runs, retries, error handling."""

import json

import pytest

from app.agent.prompts import build_code_prompt, build_plan_prompt
from app.config import Settings
from app.llm.base import ChatMessage, LLMError
from app.llm.providers import FakeLLMClient
from app.models import PlanStep
from app.prompts.code_generation import build_user_prompt
from evals.llms import OracleLLM, RetryingLLM, extract_question
from evals.run import Runner, run_benchmark
from evals.schema import load_expected, load_questions

ITEMS = load_questions()
EXPECTED = load_expected()


def one_per_category():
    seen, picked = set(), []
    for item in ITEMS:
        if item.category not in seen:
            seen.add(item.category)
            picked.append(item)
    return picked


@pytest.fixture
def settings():
    return Settings(_env_file=None, exec_backend="subprocess")


def make_runner(llm, settings, strategy, tmp_path):
    return Runner(llm, settings, strategy, tmp_path)


@pytest.mark.parametrize("strategy", ["agent", "single"])
def test_oracle_answers_every_category_correctly(settings, tmp_path, strategy) -> None:
    items = one_per_category()
    runner = make_runner(OracleLLM(ITEMS), settings, strategy, tmp_path)
    records = run_benchmark(runner, items, EXPECTED, tmp_path / "r.jsonl", progress=lambda s: None)
    assert len(records) == 9
    wrong = [(r.id, r.reason) for r in records if not r.correct]
    assert wrong == []


def test_question_ignoring_llm_scores_wrong(settings, tmp_path) -> None:
    items = [i for i in ITEMS if i.id in ("sales-02", "sales-20")]
    runner = make_runner(FakeLLMClient(), settings, "agent", tmp_path)
    records = run_benchmark(runner, items, EXPECTED, tmp_path / "r.jsonl", progress=lambda s: None)
    assert [r.correct for r in records] == [False, False]


def test_runs_are_resumable(settings, tmp_path) -> None:
    out = tmp_path / "run.jsonl"
    runner = make_runner(OracleLLM(ITEMS), settings, "single", tmp_path)
    run_benchmark(runner, ITEMS[:2], EXPECTED, out, progress=lambda s: None)

    with pytest.raises(FileExistsError):  # never silently mix two runs
        run_benchmark(runner, ITEMS[:3], EXPECTED, out, progress=lambda s: None)

    new = run_benchmark(runner, ITEMS[:3], EXPECTED, out, resume=True, progress=lambda s: None)
    assert [r.id for r in new] == [ITEMS[2].id]
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def test_record_contents(settings, tmp_path) -> None:
    item = next(i for i in ITEMS if i.category == "follow_up")
    runner = make_runner(OracleLLM(ITEMS), settings, "agent", tmp_path)
    [record] = run_benchmark(
        runner, [item], EXPECTED, tmp_path / "r.jsonl", progress=lambda s: None
    )
    data = json.loads((tmp_path / "r.jsonl").read_text(encoding="utf-8"))
    assert data["id"] == item.id and data["strategy"] == "agent"
    assert record.correct and record.ran_ok and record.steps == 1 and record.attempts == 1
    assert record.llm_calls == 3  # plan + code + summary for the scored turn only
    assert record.prompt_version.startswith("agent-")


def test_provider_errors_are_recorded_not_raised(settings, tmp_path) -> None:
    def broken(system, messages):
        raise LLMError("429 quota exceeded")

    runner = make_runner(FakeLLMClient(responder=broken), settings, "agent", tmp_path)
    [record] = run_benchmark(
        runner, ITEMS[:1], EXPECTED, tmp_path / "r.jsonl", progress=lambda s: None
    )
    assert not record.correct and "429" in record.error


# --- helpers -------------------------------------------------------------------------


def test_extract_question_from_every_prompt_type(small_dataset) -> None:
    q = "What is the total revenue?"
    plan = build_plan_prompt("dataset text", "memory", q)
    code = build_code_prompt(
        dataset_text="d",
        memory_text="",
        saved_results_text="",
        question=q,
        plan=[PlanStep(goal="g")],
        plan_status=[""],
        step_index=1,
    )
    single = build_user_prompt(small_dataset, q)
    assert extract_question(plan) == extract_question(code) == extract_question(single) == q


def test_retrying_llm_backs_off_then_succeeds() -> None:
    calls, sleeps = [], []

    def flaky(system, messages):
        calls.append(1)
        if len(calls) < 3:
            raise LLMError("rate limited")
        return "ok"

    llm = RetryingLLM(FakeLLMClient(responder=flaky), retries=5, sleep=sleeps.append)
    assert llm.complete("s", [ChatMessage(role="user", content="x")]).text == "ok"
    assert sleeps == [2.0, 4.0]  # exponential backoff
    assert llm.retried == 2


def test_retrying_llm_gives_up() -> None:
    def always_fail(system, messages):
        raise LLMError("down")

    llm = RetryingLLM(FakeLLMClient(responder=always_fail), retries=2, sleep=lambda s: None)
    with pytest.raises(LLMError):
        llm.complete("s", [ChatMessage(role="user", content="x")])
