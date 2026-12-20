"""A custom summary prompt (``cfg.summary_prompt``, passed as ``params["prompt"]``) is recorded as
the inline ``custom`` prompt, on every LLM summary provider.

The providers name it ``custom`` and call the model, then looked ``custom`` up in the prompt
store, which has no such template: ``PromptNotFoundError`` threw the paid summary away. Ollama
recorded it inline, ``{name: custom, file: None, sha256: None}``; every provider now does, through
``prompts.store.user_prompt_metadata``. Each provider runs against the E2E mock server over HTTP.
"""

from __future__ import annotations

from typing import Any, Callable, Dict
from unittest.mock import Mock, patch

import pytest

from podcast_scraper import config
from podcast_scraper.summarization.factory import create_summarization_provider

pytestmark = [pytest.mark.integration]

CUSTOM = "Summarize this episode, {{ title }}, in one paragraph:\n\n{{ transcript }}"
TEXT = "This is a long transcript that needs to be summarized. " * 10


def _openai(server: Any, _mp: Any) -> Dict[str, Any]:
    return {"openai_api_key": "sk-test123", "openai_api_base": server.urls.openai_api_base()}


def _anthropic(server: Any, _mp: Any) -> Dict[str, Any]:
    return {
        "anthropic_api_key": "test-api-key-123",
        "anthropic_api_base": server.urls.anthropic_api_base(),
    }


def _gemini(server: Any, _mp: Any) -> Dict[str, Any]:
    return {
        "gemini_api_key": "test-api-key-123",
        "gemini_api_base": server.urls.gemini_api_base(),
    }


def _grok(server: Any, _mp: Any) -> Dict[str, Any]:
    return {"grok_api_key": "test-api-key-123", "grok_api_base": server.urls.grok_api_base()}


def _mistral(server: Any, mp: Any) -> Dict[str, Any]:
    from tests.fixtures.mock_server.mistral_mock_client import create_fake_mistral_client

    base = server.urls.mistral_api_base()
    mp.setattr(
        "podcast_scraper.providers.mistral.mistral_provider.Mistral",
        create_fake_mistral_client(base),
    )
    return {"mistral_api_key": "test-api-key-123", "mistral_api_base": base}


def _ollama(server: Any, mp: Any) -> Dict[str, Any]:
    # The provider checks the server and its models with httpx before the OpenAI-SDK call.
    models = Mock()
    models.raise_for_status = Mock()
    models.json.return_value = {"models": [{"name": "llama3.3:latest"}, {"name": "llama3.1:8b"}]}
    httpx = Mock()
    httpx.get.return_value = models
    mp.setattr("podcast_scraper.providers.ollama.ollama_provider.httpx", httpx)
    return {"ollama_api_base": server.urls.ollama_api_base()}


PROVIDERS: Dict[str, Callable[[Any, Any], Dict[str, Any]]] = {
    "openai": _openai,
    "anthropic": _anthropic,
    "gemini": _gemini,
    "grok": _grok,
    "mistral": _mistral,
    "ollama": _ollama,
}


@pytest.mark.llm
@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_a_custom_summary_prompt_is_recorded_inline(
    name: str, e2e_server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    fields: Dict[str, Any] = {
        "summary_provider": name,
        "generate_summaries": True,
        "generate_metadata": True,
        **PROVIDERS[name](e2e_server, monkeypatch),
    }
    cfg = config.Config(**fields)
    provider = create_summarization_provider(cfg)
    provider.initialize()
    try:
        result = provider.summarize(
            text=TEXT, episode_title="Test Episode", params={"prompt": CUSTOM}
        )
    finally:
        provider.cleanup()
    assert result["summary"]
    assert result["metadata"]["prompts"]["user"] == {
        "name": "custom",
        "file": None,
        "sha256": None,
    }


def test_the_helper_reads_a_named_template_from_the_store() -> None:
    from podcast_scraper.prompts.store import get_prompt_metadata, user_prompt_metadata

    name = "openai/summarization/system_v1"
    assert user_prompt_metadata(name) == get_prompt_metadata(name)
    with patch("podcast_scraper.prompts.store.get_prompt_metadata") as lookup:
        assert user_prompt_metadata("custom")["name"] == "custom"
    lookup.assert_not_called()
