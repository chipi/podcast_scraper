"""Speaker detection's ``complete_text`` refuses a reply cut at the token limit, at every provider.

Each provider's summary path passes the reply's finish reason to ``check_chat_response``, so a
reply cut at ``max_tokens`` is refused there; Gemini's ``complete_text`` does too. Anthropic's,
Grok's, Mistral's and Ollama's ``complete_text`` passed none, so a cut reply that still parses (a
JSON object closed early by the model's own budget) reached the speaker resolver as complete.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Iterator
from unittest.mock import Mock, patch

import pytest

from podcast_scraper.providers.guardrails.exceptions import GuardrailViolation

pytestmark = pytest.mark.unit

_JSON = '{"SPEAKER_00": "Ada"}'


@pytest.fixture(autouse=True)
def _unpriced() -> Iterator[None]:
    with patch("podcast_scraper.utils.provider_metrics.record_response_cost"):
        yield


def _openai_shaped(finish_reason: str) -> Any:
    message = SimpleNamespace(content=_JSON)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def _bare(cls: type, **attrs: Any) -> Any:
    provider: Any = object.__new__(cls)
    provider._summarization_initialized = True
    provider.summary_model = "a-model"
    provider.cfg = SimpleNamespace()
    for name, value in attrs.items():
        setattr(provider, name, value)
    return provider


def _anthropic(stop_reason: str) -> Any:
    from podcast_scraper.providers.anthropic.anthropic_provider import AnthropicProvider

    reply = SimpleNamespace(content=[SimpleNamespace(text=_JSON)], stop_reason=stop_reason)
    return _bare(AnthropicProvider, _messages_create=Mock(return_value=reply))


def _grok(finish_reason: str) -> Any:
    from podcast_scraper.providers.grok.grok_provider import GrokProvider

    client = Mock()
    client.chat.completions.create.return_value = _openai_shaped(finish_reason)
    return _bare(GrokProvider, client=client)


def _mistral(finish_reason: str) -> Any:
    from podcast_scraper.providers.mistral.mistral_provider import MistralProvider

    client = Mock()
    client.chat.complete.return_value = _openai_shaped(finish_reason)
    return _bare(MistralProvider, client=client)


def _ollama(finish_reason: str) -> Any:
    from podcast_scraper.providers.ollama.ollama_provider import OllamaProvider

    client = Mock()
    client.chat.completions.create.return_value = _openai_shaped(finish_reason)
    return _bare(OllamaProvider, client=client, summary_num_ctx=32768)


# Each provider's own word for "cut at the limit", and for a reply that ended on its own.
_CASES = [
    pytest.param(_anthropic, "max_tokens", "end_turn", id="anthropic"),
    pytest.param(_grok, "length", "stop", id="grok"),
    pytest.param(_mistral, "length", "stop", id="mistral"),
    pytest.param(_ollama, "length", "stop", id="ollama"),
]


@pytest.mark.parametrize("make, cut, _ended", _CASES)
def test_a_reply_cut_at_the_token_limit_is_refused(
    make: Callable[[str], Any], cut: str, _ended: str
) -> None:
    with pytest.raises(GuardrailViolation):
        make(cut).complete_text("Who speaks? Answer as JSON.")


@pytest.mark.parametrize("make, _cut, ended", _CASES)
def test_a_reply_that_ended_on_its_own_passes(
    make: Callable[[str], Any], _cut: str, ended: str
) -> None:
    assert make(ended).complete_text("Who speaks? Answer as JSON.") == _JSON
