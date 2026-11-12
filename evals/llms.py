"""LLM clients used only by the evaluation: an oracle and a retry/throttle wrapper."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

from app.llm.base import ChatMessage, LLMClient, LLMError, LLMResponse
from evals.schema import BenchmarkItem

ORACLE_REFUSAL = '```python\nresult = "This dataset does not contain the data needed."\n```'

# Where each kind of prompt puts the user's question (see app/agent/prompts.py
# and app/prompts/code_generation.py).
_QUESTION_PATTERNS = [
    re.compile(r"## New question\n(.*)\Z", re.DOTALL),  # agent PLAN prompt
    re.compile(r"## Current question\n(.*?)\n\n## Plan", re.DOTALL),  # agent CODE prompt
    re.compile(r"\n\nQuestion: (.*)\Z", re.DOTALL),  # Phase 1 single-shot prompt
]


def extract_question(prompt: str) -> str | None:
    for pattern in _QUESTION_PATTERNS:
        match = pattern.search(prompt)
        if match:
            return match.group(1).strip()
    return None


class OracleLLM(LLMClient):
    """A fake LLM that answers every benchmark question with its reference code.

    It validates the evaluation machinery itself: with the oracle, every
    answerable question must score as correct and every unanswerable one as
    a refusal. If not, the bug is in the benchmark, scorer or runner, not in
    a model. Plans are always a single step; summaries are a fixed string.
    """

    provider = "oracle"

    def __init__(self, items: list[BenchmarkItem]) -> None:
        super().__init__(model="oracle")
        self.answers: dict[str, str | None] = {}
        for item in items:
            self.answers[item.question.strip()] = item.reference
            for turn in item.setup:
                self.answers[turn.question.strip()] = turn.reference

    def complete(self, system: str, messages: list[ChatMessage], purpose: str = "") -> LLMResponse:
        if purpose == "summary":  # the summary prompt has its own layout; no question needed
            return LLMResponse(text="Oracle answer.", model=self.model)
        question = extract_question(messages[0].content) if messages else None
        if question is None or question not in self.answers:
            raise LLMError(f"Oracle has no answer for question: {question!r}")
        if purpose == "plan":
            text = json.dumps({"steps": [{"goal": question, "needs_chart": False}]})
        else:  # "code", "fix", or "" (Phase 1 pipeline)
            reference = self.answers[question]
            text = f"```python\n{reference}\n```" if reference else ORACLE_REFUSAL
        return LLMResponse(text=text, model=self.model, input_tokens=0, output_tokens=0)


class RetryingLLM(LLMClient):
    """Wraps a real client for long benchmark runs.

    - Throttle: waits so calls are at least `min_interval` seconds apart
      (free tiers allow only a few requests per minute).
    - Retry: on LLMError (rate limit, timeout, 5xx) waits 2, 4, 8, ... seconds
      and tries again, up to `retries` times, then gives up for that question.
    """

    def __init__(
        self,
        inner: LLMClient,
        retries: int = 5,
        min_interval: float = 0.0,
        base_delay: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(model=inner.model)
        self.inner = inner
        self.provider = inner.provider
        self.retries = retries
        self.min_interval = min_interval
        self.base_delay = base_delay
        self._sleep = sleep
        self._last_call = 0.0
        self.retried = 0  # how many retries happened (reported by the runner)

    def complete(self, system: str, messages: list[ChatMessage], purpose: str = "") -> LLMResponse:
        for attempt in range(self.retries + 1):
            wait = self._last_call + self.min_interval - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.monotonic()
            try:
                return self.inner.complete(system, messages, purpose=purpose)
            except LLMError:
                if attempt == self.retries:
                    raise
                self.retried += 1
                self._sleep(self.base_delay * 2**attempt)
        raise AssertionError("unreachable")
