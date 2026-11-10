"""Concrete LLM adapters: OpenAI, Anthropic, Gemini, and a Fake one for tests/demo.

Each SDK is imported *inside* the adapter's constructor ("lazy import"). That
keeps app startup fast and means a missing/broken SDK only matters if you
actually select that provider.
"""

from __future__ import annotations

from collections.abc import Callable

from app.llm.base import ChatMessage, LLMClient, LLMError, LLMResponse


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(
        self, model: str, api_key: str, temperature: float, max_tokens: int, timeout: float
    ) -> None:
        super().__init__(model)
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._temperature = temperature
        self._max_tokens = max_tokens

    def complete(self, system: str, messages: list[ChatMessage]) -> LLMResponse:
        # OpenAI takes the system prompt as the first message in the list.
        payload = [{"role": "system", "content": system}]
        payload += [{"role": m.role, "content": m.content} for m in messages]
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=payload,  # type: ignore[arg-type]
                temperature=self._temperature,
                # Newer OpenAI models reject the older `max_tokens` name.
                max_completion_tokens=self._max_tokens,
            )
        except Exception as exc:  # SDK raises many exception types; normalise them.
            raise LLMError(f"OpenAI request failed: {exc}") from exc

        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return LLMResponse(
            text=text,
            model=resp.model,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )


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

    def complete(self, system: str, messages: list[ChatMessage]) -> LLMResponse:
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

    def complete(self, system: str, messages: list[ChatMessage]) -> LLMResponse:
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


class FakeLLMClient(LLMClient):
    """Deterministic, offline LLM for tests and key-less demos.

    Pass `responder` to control the reply, e.g. in tests:
        FakeLLMClient(responder=lambda system, msgs: "```python\\nresult = 42\\n```")
    Every call is recorded in `self.calls` so tests can assert on the prompt.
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

    def complete(self, system: str, messages: list[ChatMessage]) -> LLMResponse:
        self.calls.append((system, messages))
        text = self._responder(system, messages) if self._responder else FAKE_DEFAULT_RESPONSE
        return LLMResponse(text=text, model=self.model, input_tokens=0, output_tokens=0)
