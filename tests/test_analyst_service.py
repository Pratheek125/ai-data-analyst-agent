import pytest

from app.data.store import DatasetNotFoundError, DatasetStore
from app.executor.sandbox import CodeExecutor
from app.llm.providers import FakeLLMClient
from app.models import DatasetInfo, ScalarResult
from app.prompts.code_generation import SYSTEM_PROMPT
from app.services.analyst import AnalystService
from tests.conftest import code_reply


def make_service(store: DatasetStore, executor: CodeExecutor, llm: FakeLLMClient) -> AnalystService:
    return AnalystService(llm=llm, store=store, executor=executor)


def test_ask_end_to_end(store, executor, small_dataset: DatasetInfo) -> None:
    llm = FakeLLMClient(responder=code_reply("result = df['sales'].max()"))
    response = make_service(store, executor, llm).ask(small_dataset.dataset_id, "Highest sales?")

    assert response.code == "result = df['sales'].max()"
    assert response.execution.success
    assert response.execution.result == ScalarResult(value=300)
    assert response.provider == "fake"


def test_prompt_contains_schema_and_question(store, executor, small_dataset: DatasetInfo) -> None:
    llm = FakeLLMClient(responder=code_reply("result = 1"))
    make_service(store, executor, llm).ask(small_dataset.dataset_id, "Which city sells most?")

    system, messages = llm.calls[0]
    assert system == SYSTEM_PROMPT
    user_prompt = messages[0].content
    assert "Which city sells most?" in user_prompt
    for column in ["city", "month", "sales", "returns"]:
        assert column in user_prompt


def test_failing_code_is_returned_not_raised(store, executor, small_dataset: DatasetInfo) -> None:
    llm = FakeLLMClient(responder=code_reply("result = df['profit'].sum()"))
    response = make_service(store, executor, llm).ask(small_dataset.dataset_id, "Profit?")

    assert not response.execution.success
    assert "KeyError" in response.execution.error


def test_reply_without_code_is_a_failed_execution(store, executor, small_dataset) -> None:
    llm = FakeLLMClient(responder=lambda s, m: "")
    response = make_service(store, executor, llm).ask(small_dataset.dataset_id, "Anything?")
    assert not response.execution.success
    assert "did not contain any code" in response.execution.error


def test_unknown_dataset_raises(store, executor) -> None:
    with pytest.raises(DatasetNotFoundError):
        make_service(store, executor, FakeLLMClient()).ask("0" * 32, "Hi?")
