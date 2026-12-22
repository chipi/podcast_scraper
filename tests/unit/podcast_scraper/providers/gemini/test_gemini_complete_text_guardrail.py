"""Gemini's ``complete_text`` checks its reply like every other provider's (batch 4 item 29a).

Anthropic, Grok, Mistral, Ollama and OpenAI run ``complete_text``'s reply through
``check_chat_response(..., expect_json=True)``; Gemini returned whatever came back, so an empty,
prose or truncated answer reached the speaker resolver as if it were one. Now the same check runs,
with the finish reason Gemini's summary path already passes, after the call is priced.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterator, List, Optional
from unittest.mock import Mock, patch

import pytest

from podcast_scraper import config
from podcast_scraper.providers.guardrails.exceptions import GuardrailViolation

pytestmark = pytest.mark.unit


def _response(text: str, finish_reason: Optional[str] = "STOP") -> Any:
    candidate = SimpleNamespace(finish_reason=finish_reason)
    return SimpleNamespace(text=text, candidates=[candidate], usage_metadata=None)


@pytest.fixture
def priced() -> Iterator[List[Any]]:
    calls: List[Any] = []
    with patch(
        "podcast_scraper.utils.provider_metrics.record_response_cost",
        side_effect=lambda cfg, response, **kw: calls.append(response),
    ):
        yield calls


def _complete(reply: Any) -> str:
    from podcast_scraper.providers.gemini.gemini_provider import GeminiProvider

    cfg = config.Config(
        transcription_provider="gemini",
        speaker_detector_provider="gemini",
        summary_provider="gemini",
        gemini_api_key="test-api-key-123",
        transcribe_missing=False,
        auto_speakers=True,
        generate_summaries=True,
    )
    with patch("podcast_scraper.providers.gemini.gemini_provider.genai") as genai:
        client = Mock()
        genai.Client.return_value = client
        client.models.generate_content.return_value = reply
        provider = GeminiProvider(cfg)
        provider.initialize()
        return provider.complete_text("Who speaks? Answer as JSON.")


def test_a_json_reply_passes_and_loses_its_fence(priced: List[Any]) -> None:
    assert _complete(_response('```json\n{"SPEAKER_00": "Ada"}\n```')) == '{"SPEAKER_00": "Ada"}'


@pytest.mark.parametrize(
    "reply",
    [
        _response(""),
        _response("Sure! The first voice is the host and the second is the guest."),
        _response('{"SPEAKER_00": "Ada"}', finish_reason="MAX_TOKENS"),
    ],
    ids=["empty", "prose_not_json", "truncated"],
)
def test_a_reply_the_guardrail_refuses_raises(priced: List[Any], reply: Any) -> None:
    with pytest.raises(GuardrailViolation):
        _complete(reply)


def test_a_refused_reply_is_still_priced(priced: List[Any]) -> None:
    reply = _response("")
    with pytest.raises(GuardrailViolation):
        _complete(reply)
    assert priced == [reply]
