import pytest

from app.config import Settings
from app.llm.factory import DEFAULT_MODELS, ConfigError, create_llm_client
from app.llm.providers import FakeLLMClient, OpenAIClient


def test_fake_provider_is_default() -> None:
    client = create_llm_client(Settings(_env_file=None))
    assert isinstance(client, FakeLLMClient)
    assert client.model == DEFAULT_MODELS["fake"]


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_missing_api_key_raises_clear_error(provider: str) -> None:
    with pytest.raises(ConfigError, match=f"{provider.upper()}_API_KEY"):
        create_llm_client(Settings(_env_file=None, llm_provider=provider))


def test_builds_real_adapter_with_key_and_model_override() -> None:
    # Constructing the client makes no network call, so this is safe offline.
    settings = Settings(
        _env_file=None, llm_provider="openai", openai_api_key="sk-test", llm_model="my-model"
    )
    client = create_llm_client(settings)
    assert isinstance(client, OpenAIClient)
    assert client.model == "my-model"


def test_api_key_is_masked_when_printed() -> None:
    settings = Settings(_env_file=None, openai_api_key="sk-very-secret")
    assert "sk-very-secret" not in repr(settings)


def test_relative_upload_dir_is_anchored_to_project_root() -> None:
    from app.config import PROJECT_ROOT

    assert Settings(_env_file=None, upload_dir="uploads").upload_dir == PROJECT_ROOT / "uploads"
