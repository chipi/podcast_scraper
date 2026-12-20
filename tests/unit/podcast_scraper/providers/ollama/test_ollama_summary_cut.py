"""A summary Ollama cut at its reply budget is seen as cut, as on every other provider.

Ollama's ``summarize`` gave the response guardrail no ``finish_reason``, so a summary cut
mid-sentence passed as complete. Anthropic, Gemini, Grok, Mistral and the OpenAI-compatible path
all pass theirs.
All fixtures are synthetic.
"""

from __future__ import annotations

from typing import Any, Tuple
from unittest.mock import Mock, patch

import pytest

from podcast_scraper import config as cfgmod
from podcast_scraper.providers.guardrails.chat import REASON_CHAT_FINISH_LENGTH
from podcast_scraper.providers.guardrails.exceptions import GuardrailViolation

pytestmark = pytest.mark.unit

TRANSCRIPT = ("HOST: welcome back. GUEST: small teams ship reliable software. " * 20).strip()


def _reply(content: str, finish_reason: str) -> Mock:
    resp = Mock()
    resp.choices = [Mock()]
    resp.choices[0].message.content = content
    resp.choices[0].finish_reason = finish_reason
    resp.usage = Mock(prompt_tokens=900, completion_tokens=800)
    resp.usage.prompt_tokens_details = Mock(cached_tokens=0)
    resp.model = "m"
    return resp


def _ollama(reply: Mock) -> Tuple[Any, Mock]:
    from podcast_scraper.providers.ollama.ollama_provider import OllamaProvider

    cfg = cfgmod.Config(rss="https://x/f.xml", summary_provider="ollama", generate_summaries=True)
    with patch.object(OllamaProvider, "_validate_ollama_running", lambda self, base_url: None):
        provider = OllamaProvider(cfg)
    provider._summarization_initialized = True
    client = Mock()
    client.chat.completions.create.return_value = reply
    provider.client = client
    return provider, client


def test_a_cut_summary_is_a_length_violation() -> None:
    provider, _client = _ollama(_reply("The guest argues that small teams ship relia", "length"))
    with pytest.raises(GuardrailViolation) as caught:
        provider.summarize(text=TRANSCRIPT, episode_title="Ep")
    assert caught.value.service == "ollama"
    assert caught.value.reason == REASON_CHAT_FINISH_LENGTH


def test_an_intact_summary_is_returned() -> None:
    text = "The guest argues that small teams ship reliable software."
    provider, _client = _ollama(_reply(text, "stop"))
    out = provider.summarize(text=TRANSCRIPT, episode_title="Ep")
    assert out["summary"] == text
