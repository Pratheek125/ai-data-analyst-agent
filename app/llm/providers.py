"""Concrete LLM adapters: OpenAI, Anthropic, Gemini, and a Fake one for tests/demo.

Each SDK is imported *inside* the adapter's constructor ("lazy import"). That
keeps app startup fast and means a missing/broken SDK only matters if you
actually select that provider.
"""

from __future__ import annotations

from collections.abc import Callable

from app.llm.base import ChatMessage, LLMClient, LLMError, LLMResponse


class OpenAIClient(LLMClient):
    """OpenAI, and any server that speaks the same API (e.g. Ollama for local models).

    `base_url` points the official OpenAI SDK at another server; Ollama serves
    an OpenAI-compatible API at http://localhost:11434/v1, so one adapter
    covers both.
    """

    provider = "openai"

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        base_url: str | None = None,
        provider_name: str = "openai",
    ) -> None:
        super().__init__(model)
        from openai import OpenAI

        self.provider = provider_name
        self._client = OpenAI(api_key=api_key, timeout=timeout, base_url=base_url)
        self._temperature = temperature
        self._max_tokens = max_tokens

    def complete(self, system: str, messages: list[ChatMessage], purpose: str = "") -> LLMResponse:
        # OpenAI takes the system prompt as the first message in the list.
        payload = [{"role": "system", "content": system}]
        payload += [{"role": m.role, "content": m.content} for m in messages]
        # Newer OpenAI models reject the older `max_tokens` name; OpenAI-compatible
        # servers such as Ollama document `max_tokens`.
        limit = (
            {"max_completion_tokens": self._max_tokens}
            if self.provider == "openai"
            else {"max_tokens": self._max_tokens}
        )
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=payload,  # type: ignore[arg-type]
                temperature=self._temperature,
                **limit,
            )
        except Exception as exc:  # SDK raises many exception types; normalise them.
            raise LLMError(self._explain(exc)) from exc

        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return LLMResponse(
            text=text,
            model=resp.model or self.model,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )

    def _explain(self, exc: Exception) -> str:
        """Error text with a hint for the usual local-model mistakes."""
        message = f"{self.provider.capitalize()} request failed: {exc}"
        if self.provider != "ollama":
            return message
        text = str(exc).lower()
        if "connection" in text or "connect" in text:
            message += (
                " | Is Ollama running? Start the Ollama app (or run `ollama serve`) "
                "and check OLLAMA_BASE_URL."
            )
        elif "not found" in text or "404" in text:
            message += f" | Download the model first: ollama pull {self.model}"
        return message


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(
        self, model: str, api_key: str, temperature: float, max_tokens: int, timeout: float
    ) -> None:
        super().__init__(model)
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        del temperature  # accepted for a uniform constructor, but unused (see complete())
        self._max_tokens = max_tokens

    def complete(self, system: str, messages: list[ChatMessage], purpose: str = "") -> LLMResponse:
        try:
            resp = self._client.messages.create(
                model=self.model,
                system=system,  # Anthropic: system prompt is a separate parameter
                messages=[{"role": m.role, "content": m.content} for m in messages],
                max_tokens=self._max_tokens,  # required by the Anthropic API
                # No `temperature`: current Claude models/SDK don't accept sampling params.
            )
        except Exception as exc:
            raise LLMError(f"Anthropic request failed: {exc}") from exc

        # The reply is a list of content blocks; join the text ones.
        text = "".join(block.text for block in resp.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=resp.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(
        self, model: str, api_key: str, temperature: float, max_tokens: int, timeout: float
    ) -> None:
        super().__init__(model)
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),  # milliseconds
        )
        self._temperature = temperature
        self._max_tokens = max_tokens

    def complete(self, system: str, messages: list[ChatMessage], purpose: str = "") -> LLMResponse:
        types = self._types
        # Gemini calls the assistant role "model".
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in messages
        ]
        try:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=self._temperature,
                    max_output_tokens=self._max_tokens,
                ),
            )
        except Exception as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc

        usage = resp.usage_metadata
        return LLMResponse(
            text=resp.text or "",
            model=self.model,
            input_tokens=usage.prompt_token_count if usage else None,
            output_tokens=usage.candidates_token_count if usage else None,
        )


# Default code returned by the fake provider when no custom responder is given.
# It ignores the question but exercises the whole pipeline (table + chart),
# so you can try the app before you have an API key.
FAKE_DEFAULT_RESPONSE = """\
```python
# Demo mode (LLM_PROVIDER=fake): the question is ignored.
# Shows summary statistics and a histogram of the first numeric column.
result = df.describe(include="all").T
numeric_cols = df.select_dtypes("number").columns
if len(numeric_cols) > 0:
    fig = px.histogram(df, x=numeric_cols[0], title=f"Distribution of {numeric_cols[0]}")
```"""

# --- Demo-mode replies for the Phase 2 agent, chosen by `purpose` -------------
DEMO_CHART_GOAL = "Distribution of the first numeric column"
DEMO_PLAN = (
    '{"steps": ['
    '{"goal": "Summary statistics for every column", "needs_chart": false}, '
    f'{{"goal": "{DEMO_CHART_GOAL}", "needs_chart": true}}'
    "]}"
)
DEMO_STATS_CODE = """\
```python
# Demo mode: summary statistics (the question is ignored).
result = df.describe(include="all").T
```"""
DEMO_CHART_CODE = """\
```python
# Demo mode: distribution of the first numeric column.
col = df.select_dtypes("number").columns[0]
result = df[col].describe()
fig = px.histogram(df, x=col, title=f"Distribution of {col}")
```"""
DEMO_SUMMARY = (
    "**Demo mode** (`LLM_PROVIDER=fake`): your question was not really analysed. "
    "The agent ran a scripted 2-step plan (summary statistics, then a distribution "
    "chart) so you can see the full trace. Set `LLM_PROVIDER` and an API key in `.env` "
    "for real answers."
)


def demo_responder(system: str, messages: list[ChatMessage], purpose: str) -> str:
    """Key-less demo: a plausible reply for each stage of the agent loop."""
    if purpose == "plan":
        return DEMO_PLAN
    if purpose in ("code", "fix"):
        first_prompt = messages[0].content if messages else ""
        return DEMO_CHART_CODE if f"Goal: {DEMO_CHART_GOAL}" in first_prompt else DEMO_STATS_CODE
    if purpose == "summary":
        return DEMO_SUMMARY
    return FAKE_DEFAULT_RESPONSE  # Phase 1 single-shot pipeline


class FakeLLMClient(LLMClient):
    """Deterministic, offline LLM for tests and key-less demos.

    Three ways to use it:
    - `FakeLLMClient()`: demo mode, a canned reply for each agent stage.
    - `FakeLLMClient(responder=lambda system, msgs: "...")`: compute each reply.
    - `FakeLLMClient.scripted(["reply 1", "reply 2", ...])`: replies in order.
      Ideal for agent-loop tests ("code fails, then the fix works").

    Every call is recorded: `calls` holds (system, messages) and `purposes` the
    stage label, so tests can assert on prompts and on the sequence of stages.
    """

    provider = "fake"

    def __init__(
        self,
        model: str = "fake-model",
        responder: Callable[[str, list[ChatMessage]], str] | None = None,
    ) -> None:
        super().__init__(model)
        self._responder = responder
        self.calls: list[tuple[str, list[ChatMessage]]] = []
        self.purposes: list[str] = []

    @classmethod
    def scripted(cls, replies: list[str], model: str = "fake-model") -> FakeLLMClient:
        """A fake that returns `replies` one by one and fails loudly if it runs out."""
        queue = list(replies)

        def next_reply(system: str, messages: list[ChatMessage]) -> str:
            if not queue:
                raise LLMError("FakeLLMClient script exhausted: more LLM calls than expected.")
            return queue.pop(0)

        return cls(model=model, responder=next_reply)

    def complete(self, system: str, messages: list[ChatMessage], purpose: str = "") -> LLMResponse:
        self.calls.append((system, list(messages)))
        self.purposes.append(purpose)
        if self._responder:
            text = self._responder(system, messages)
        else:
            text = demo_responder(system, messages, purpose)
        return LLMResponse(text=text, model=self.model, input_tokens=0, output_tokens=0)
