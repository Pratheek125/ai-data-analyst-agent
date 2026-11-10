import pytest

from app.llm.base import ChatMessage, LLMError
from app.llm.providers import DEMO_CHART_GOAL, DEMO_SUMMARY, FakeLLMClient

MSG = [ChatMessage(role="user", content="hi")]


def test_scripted_replies_in_order_then_fails_loudly() -> None:
    llm = FakeLLMClient.scripted(["one", "two"])
    assert llm.complete("sys", MSG, purpose="plan").text == "one"
    assert llm.complete("sys", MSG, purpose="code").text == "two"
    assert llm.purposes == ["plan", "code"]
    with pytest.raises(LLMError, match="exhausted"):
        llm.complete("sys", MSG)


def test_demo_mode_routes_by_purpose() -> None:
    llm = FakeLLMClient()
    assert '"steps"' in llm.complete("s", MSG, purpose="plan").text
    assert "describe" in llm.complete("s", MSG, purpose="code").text
    chart_prompt = [ChatMessage(role="user", content=f"Goal: {DEMO_CHART_GOAL}")]
    assert "px.histogram" in llm.complete("s", chart_prompt, purpose="code").text
    assert llm.complete("s", MSG, purpose="summary").text == DEMO_SUMMARY
