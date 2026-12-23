#!/usr/bin/env python3
"""``get_pricing`` reads the configured ``pricing_assumptions_file`` (batch 4)."""

from __future__ import annotations

import pytest

from podcast_scraper import pricing_assumptions as pa
from podcast_scraper.config import Config
from podcast_scraper.providers.anthropic.anthropic_provider import AnthropicProvider
from podcast_scraper.providers.gemini.gemini_provider import GeminiProvider
from podcast_scraper.providers.grok.grok_provider import GrokProvider
from podcast_scraper.providers.mistral.mistral_provider import MistralProvider
from podcast_scraper.providers.ollama.ollama_provider import OllamaProvider
from podcast_scraper.providers.openai.openai_provider import OpenAIProvider

pytestmark = [pytest.mark.unit]

_RATE = 987.65

CASES = [
    (OpenAIProvider, "openai", "gpt-distinct"),
    (AnthropicProvider, "anthropic", "claude-distinct"),
    (GeminiProvider, "gemini", "gemini-distinct"),
    (GrokProvider, "grok", "grok-distinct"),
    (MistralProvider, "mistral", "mistral-distinct"),
    (OllamaProvider, "ollama", "ollama-distinct"),
]


@pytest.fixture(autouse=True)
def _clear_cache():
    pa.clear_pricing_assumptions_cache()
    yield
    pa.clear_pricing_assumptions_cache()


@pytest.mark.parametrize("provider_cls,key,model", CASES)
def test_get_pricing_reads_configured_file(tmp_path, provider_cls, key, model) -> None:
    path = tmp_path / "other_pricing.yaml"
    path.write_text(
        "schema_version: 1\n"
        "providers:\n"
        f"  {key}:\n"
        "    text:\n"
        f"      {model}:\n"
        f"        input_cost_per_1m_tokens: {_RATE}\n"
        f"        output_cost_per_1m_tokens: {_RATE}\n"
    )
    cfg = Config.model_validate(
        {"rss_url": "https://example.com/feed.xml", "pricing_assumptions_file": str(path)}
    )

    rates = provider_cls.get_pricing(model, "summarization", cfg=cfg)

    assert rates.get("input_cost_per_1m_tokens") == _RATE


@pytest.mark.parametrize("provider_cls,key,model", CASES)
def test_get_pricing_without_cfg_uses_the_default_file(provider_cls, key, model) -> None:
    assert provider_cls.get_pricing(model, "summarization") == provider_cls.get_pricing(
        model,
        "summarization",
        cfg=Config.model_validate({"rss_url": "https://example.com/feed.xml"}),
    )
