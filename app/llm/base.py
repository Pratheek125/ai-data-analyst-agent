"""The provider-agnostic LLM interface.

The rest of the app depends ONLY on `LLMClient`, never on the OpenAI /
Anthropic / Gemini SDKs directly. This is the "adapter" (or "ports and
adapters") pattern: each provider gets a small adapter class that translates
our simple types into that SDK's request format and back.

Benefits:
- Swap providers with one env var (`LLM_PROVIDER`).
- Tests use `FakeLLMClient`: no network, no cost, deterministic.
- Phase 4 can benchmark models against each other through the same interface.

Phase 2 keeps plain text completion: the agent loop's control flow lives in our
code (app/agent/), so no provider-specific tool-calling format is needed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel


class ChatMessage(BaseModel):
    """One turn of a conversation. The system prompt is passed separately,
    because providers handle it differently (OpenAI: a message with role
    "system"; Anthropic and Gemini: a dedicated parameter)."""

    role: Literal["user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Normalised response: just the text plus metadata we track for cost/latency."""

    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMError(RuntimeError):
    """Raised when a provider call fails (network, auth, rate limit, empty reply...).

    Adapters wrap SDK-specific exceptions in this, so callers only handle one type.
    """


class LLMClient(ABC):
    """Interface every provider adapter implements."""

    #: Short provider name, e.g. "openai". Set by each subclass.
    provider: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def complete(self, system: str, messages: list[ChatMessage], purpose: str = "") -> LLMResponse:
        """Send a system prompt + conversation and return the model's reply.

        `purpose` labels the call ("plan", "code", "fix", "summary"). Real
        providers ignore it; the fake uses it to pick a demo reply, and Phase 5
        will use it to name tracing spans (Langfuse).
        """
        raise NotImplementedError
