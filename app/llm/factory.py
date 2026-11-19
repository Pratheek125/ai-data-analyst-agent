"""Build the right LLMClient from Settings (the "factory" pattern).

This is the ONLY place that knows the mapping provider name → adapter class
and which API key each provider needs (Ollama, a local model server, needs none).
"""

from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMClient
from app.llm.providers import AnthropicClient, FakeLLMClient, GeminiClient, OpenAIClient

# Sensible, inexpensive defaults. Override any of them with LLM_MODEL in .env.
# Model names change often; check the provider's docs if one is retired.
DEFAULT_MODELS: dict[str, str] = {
    "fake": "fake-model",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-haiku-5-5",
    "gemini": "gemini-3.8-flash",  # 2.5-flash was retired for new users (Nov 2026)
    # Local model via Ollama (no key): a 7B coding model, ~5 GB download, ~8 GB RAM.
    # Smaller machines: LLM_MODEL=qwen2.5-coder:3b. See https://ollama.com/library
    "ollama": "qwen2.5-coder:7b",
}

# Local models on a laptop CPU can take minutes per answer; never time out sooner.
MIN_LOCAL_TIMEOUT_SECONDS = 300


class ConfigError(ValueError):
    """Raised when settings are inconsistent, e.g. provider chosen but key missing."""


def create_llm_client(settings: Settings) -> LLMClient:
    provider = settings.llm_provider
    model = settings.llm_model or DEFAULT_MODELS[provider]

    if provider == "fake":
        return FakeLLMClient(model=model)

    if provider == "ollama":
        # Ollama runs on your own machine and needs no API key. Its server speaks
        # the OpenAI API, so the OpenAI adapter is reused with a different address.
        return OpenAIClient(
            model=model,
            api_key="ollama",  # required by the SDK, ignored by Ollama
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=max(settings.llm_timeout_seconds, MIN_LOCAL_TIMEOUT_SECONDS),
            base_url=settings.ollama_base_url,
            provider_name="ollama",
        )

    # Look up the matching key, e.g. provider "openai" → settings.openai_api_key.
    secret = getattr(settings, f"{provider}_api_key")
    if secret is None or not secret.get_secret_value().strip():
        raise ConfigError(
            f"LLM_PROVIDER={provider} but {provider.upper()}_API_KEY is not set. "
            "Add it to your .env file, or use LLM_PROVIDER=fake for demo mode."
        )

    adapter = {"openai": OpenAIClient, "anthropic": AnthropicClient, "gemini": GeminiClient}[
        provider
    ]
    return adapter(
        model=model,
        api_key=secret.get_secret_value(),
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
    )
