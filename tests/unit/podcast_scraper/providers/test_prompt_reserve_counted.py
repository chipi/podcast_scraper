"""The reserve beside a transcript is the request's own prompt, counted (Common #195, step 2).

Every stage used to pass a fixed 1,024 tokens for the prompt around the transcript. The bundled
quote shell alone measures up to 2,476 tokens with prod's tokenizer, so the fixed figure let a
clipped prompt overflow. ``ExtensibleProvider.prompt_tokens`` is the one reserve now, the four
providers that had no summary clip get one, and the character budget survives only at the scrape
gate, which runs before any provider exists.

All text is synthetic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from podcast_scraper import config, config_constants
from podcast_scraper.providers.common.token_budget import CONTEXT_MARGIN_TOKENS, estimate_tokens
from podcast_scraper.providers.extensible import ExtensibleProvider

pytestmark = pytest.mark.unit


class _Counting(ExtensibleProvider):
    """A provider whose tokenizer answers from a table, and records what it was asked."""

    def __init__(self, answers: Optional[Dict[str, Optional[int]]] = None) -> None:
        self.answers = answers or {}
        self.asked: List[str] = []

    def count_tokens(self, text: str, model: Optional[str] = None) -> Optional[int]:
        self.asked.append(text)
        return self.answers.get(text)


# --- prompt_tokens ------------------------------------------------------------------------------


def test_each_part_is_counted_and_the_margin_added() -> None:
    provider = _Counting({"system": 700, "user": 1_200, "marker": 9})
    got = provider.prompt_tokens("system", "user", "marker")
    assert got == 700 + 1_200 + 9 + CONTEXT_MARGIN_TOKENS
    assert provider.asked == ["system", "user", "marker"]


def test_a_part_the_tokenizer_cannot_count_is_estimated_on_its_own() -> None:
    long_part = "word " * 400
    provider = _Counting({"counted": 50, long_part: None})
    got = provider.prompt_tokens("counted", long_part)
    assert got == 50 + estimate_tokens(long_part) + CONTEXT_MARGIN_TOKENS


@pytest.mark.parametrize("answer", [0, -3])
def test_a_count_of_zero_or_less_is_estimated(answer: int) -> None:
    part = "word " * 100
    provider = _Counting({part: answer})
    assert provider.prompt_tokens(part) == estimate_tokens(part) + CONTEXT_MARGIN_TOKENS


def test_no_tokenizer_means_every_part_is_estimated() -> None:
    parts = ("alpha " * 50, "beta " * 80)
    got = ExtensibleProvider().prompt_tokens(*parts)
    assert got == sum(estimate_tokens(p) for p in parts) + CONTEXT_MARGIN_TOKENS


def test_an_empty_part_counts_nothing_and_is_not_asked() -> None:
    provider = _Counting({"system": 10})
    assert provider.prompt_tokens("system", "", "") == 10 + CONTEXT_MARGIN_TOKENS
    assert provider.asked == ["system"]
    assert provider.prompt_tokens() == CONTEXT_MARGIN_TOKENS


def test_the_model_is_passed_to_the_tokenizer() -> None:
    seen: List[Optional[str]] = []

    class _Model(ExtensibleProvider):
        def count_tokens(self, text: str, model: Optional[str] = None) -> Optional[int]:
            seen.append(model)
            return 5

    _Model().prompt_tokens("a", "b", model="served-model")
    assert seen == ["served-model", "served-model"]


def test_the_clip_no_longer_has_a_default_reserve() -> None:
    provider = ExtensibleProvider()
    provider.max_context_tokens = 65_536  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        provider.clip_transcript_to_budget("text " * 10, response_tokens=1_024)  # type: ignore


def test_the_clip_takes_the_reserve_it_is_given() -> None:
    provider = ExtensibleProvider()
    provider.max_context_tokens = 65_536  # type: ignore[attr-defined]
    text = "word " * 100_000
    small = provider.clip_transcript_to_budget(text, response_tokens=1_024, instruction_tokens=100)
    large = provider.clip_transcript_to_budget(
        text, response_tokens=1_024, instruction_tokens=5_000
    )
    assert len(small) > len(large)


# --- the four summaries that had no clip -------------------------------------------------------

_FOUR = {
    "anthropic": "podcast_scraper.providers.anthropic.anthropic_provider.AnthropicProvider",
    "gemini": "podcast_scraper.providers.gemini.gemini_provider.GeminiProvider",
    "grok": "podcast_scraper.providers.grok.grok_provider.GrokProvider",
    "mistral": "podcast_scraper.providers.mistral.mistral_provider.MistralProvider",
}
_WINDOW = 20_000
_MAX_LENGTH = 650
_LONG = " ".join(f"word{i % 997}" for i in range(40_000))


class _Sent(Exception):
    """Raised by the stubbed API call once it has recorded the request."""


def _built(name: str) -> Any:
    import importlib

    module, _, cls = _FOUR[name].rpartition(".")
    klass = getattr(importlib.import_module(module), cls)
    data = {
        "rss_url": "https://example.com/feed.xml",
        "summary_provider": name,
        "speaker_detector_provider": name,
        "transcribe_missing": False,
        "generate_summaries": True,
        f"{name}_api_key": "test-api-key-123",
        f"{name}_max_context_tokens": _WINDOW,
    }
    try:
        provider = klass(config.Config.model_validate(data))
    except ImportError as exc:  # CI's unit job installs no llm extra: mistralai is missing there
        pytest.skip(f"cannot construct {cls} in this environment: {exc}")
    provider._summarization_initialized = True
    return provider


def _record(provider: Any, name: str) -> List[str]:
    sent: List[str] = []

    def stub(*args: Any, **kwargs: Any) -> Any:
        sent.append(repr((args, kwargs)))
        raise _Sent()

    if name == "anthropic":
        provider._messages_create = stub
    else:
        provider.client = MagicMock()
        if name == "gemini":
            provider.client.models.generate_content = stub
        elif name == "grok":
            provider.client.chat.completions.create = stub
        else:
            provider.client.chat.complete = stub
    return sent


#: Without its SDK a provider's retry helper falls back to retrying any exception
#: (``provider_metrics._safe_*_retryable``), so the stub's ``_Sent`` would be sent again.
_NOT_SENT = (ConnectionError, TimeoutError)


def _summarize(provider: Any, text: str) -> None:
    metrics = "podcast_scraper.utils.provider_metrics"
    with (
        patch("time.sleep"),
        patch(f"{metrics}._safe_anthropic_retryable", return_value=_NOT_SENT),
        patch(f"{metrics}._safe_gemini_retryable", return_value=_NOT_SENT),
        patch(f"{metrics}._safe_openai_retryable", return_value=_NOT_SENT),
        pytest.raises(Exception),
    ):
        provider.summarize(text=text, params={"max_length": _MAX_LENGTH})


@pytest.mark.parametrize("name", sorted(_FOUR))
def test_an_over_long_transcript_is_clipped_to_the_served_window(name: str) -> None:
    provider = _built(name)
    assert provider.served_context_tokens() == _WINDOW
    sent = _record(provider, name)
    asked: List[Dict[str, Any]] = []
    real = provider.clip_transcript_to_budget

    def spy(text: str, **kwargs: Any) -> str:
        asked.append(kwargs)
        return str(real(text, **kwargs))

    provider.clip_transcript_to_budget = spy
    _summarize(provider, _LONG)

    assert len(sent) == 1
    assert len(asked) == 1
    assert asked[0]["response_tokens"] == _MAX_LENGTH
    assert asked[0]["label"] == "summarization transcript"
    reserve = asked[0]["instruction_tokens"]
    assert reserve > CONTEXT_MARGIN_TOKENS + 100  # the prompt around the transcript, not a margin

    expected = real(_LONG, response_tokens=_MAX_LENGTH, instruction_tokens=reserve)
    assert 0 < len(expected) < len(_LONG)
    assert expected in sent[0]
    assert _LONG[: len(expected) + 40] not in sent[0]
    assert estimate_tokens(expected) + _MAX_LENGTH + reserve <= _WINDOW


@pytest.mark.parametrize("name", sorted(_FOUR))
def test_a_transcript_under_the_window_is_sent_whole(name: str) -> None:
    provider = _built(name)
    short = " ".join(f"word{i % 97}" for i in range(2_000))
    sent = _record(provider, name)
    _summarize(provider, short)
    assert short in sent[0]


@pytest.mark.parametrize("name", sorted(_FOUR))
def test_no_known_window_sends_the_transcript_whole(name: str) -> None:
    provider = _built(name)
    provider.max_context_tokens = None
    assert provider.served_context_tokens() is None
    sent = _record(provider, name)
    _summarize(provider, _LONG)
    assert _LONG in sent[0]


# --- the character budget is the scrape gate's alone ---------------------------------------------


def test_the_scrape_gate_budget_is_the_number_the_old_name_gave() -> None:
    assert config_constants.scrape_gate_budget_chars(65_536, response_tokens=2_048) == 196_761


def test_the_scrape_gate_reserve_is_its_own_constant() -> None:
    assert config_constants.SCRAPE_GATE_INSTRUCTION_TOKENS == 1_024
    assert config_constants.scrape_gate_budget_chars(
        65_536, response_tokens=2_048, instruction_tokens=1_024
    ) == config_constants.scrape_gate_budget_chars(65_536, response_tokens=2_048)


def test_the_scrape_gate_budget_is_none_when_no_window_is_known() -> None:
    assert config_constants.scrape_gate_budget_chars(0, response_tokens=2_048) is None
    assert config_constants.scrape_gate_budget_chars(None, response_tokens=2_048) is None


def test_the_character_budgets_the_stages_no_longer_use_are_gone() -> None:
    from podcast_scraper.providers.common import bundled_prompts
    from podcast_scraper.providers.openai.openai_provider import OpenAICompatibleProvider

    assert not hasattr(config_constants, "transcript_budget_chars")
    assert not hasattr(bundled_prompts, "transcript_clip")
    assert not hasattr(OpenAICompatibleProvider, "transcript_budget_chars")


# --- Ollama's summary reserves its own counted prompt ------------------------------------------


def _ollama(window: int = 8_192) -> Any:
    from podcast_scraper.providers.ollama.ollama_provider import OllamaProvider

    data = {
        "rss_url": "https://example.com/feed.xml",
        "summary_provider": "ollama",
        "speaker_detector_provider": "ollama",
        "transcribe_missing": False,
        "generate_summaries": True,
        "ollama_api_base": "http://localhost:11434/v1",
        "ollama_max_context_tokens": window,
    }
    with patch.object(OllamaProvider, "_validate_ollama_running", create=True, return_value=None):
        return OllamaProvider(config.Config.model_validate(data))


def test_ollama_summary_reserves_the_prompt_it_sends() -> None:
    provider = _ollama()
    asked: List[Dict[str, Any]] = []
    real = provider.clip_transcript_to_budget

    def spy(text: str, **kwargs: Any) -> str:
        asked.append(kwargs)
        return str(real(text, **kwargs))

    provider.clip_transcript_to_budget = spy
    user = provider._build_summarization_prompts(_LONG, "T", None, _MAX_LENGTH, 100)[1]
    first = list(asked)

    shell = provider._build_summarization_prompts("", "T", None, _MAX_LENGTH, 100)
    expected = provider.prompt_tokens(shell[0], shell[1], model=provider.summary_model)
    assert [k["instruction_tokens"] for k in first] == [expected]
    assert expected != config_constants.GI_QUOTE_INSTRUCTION_TOKEN_RESERVE
    assert first[0]["response_tokens"] == _MAX_LENGTH
    clipped = real(_LONG, response_tokens=_MAX_LENGTH, instruction_tokens=expected)
    assert 0 < len(clipped) < len(_LONG)
    assert clipped in user
    assert _LONG[: len(clipped) + 40] not in user


def test_ollama_summary_under_the_window_is_sent_whole() -> None:
    provider = _ollama(32_768)
    short = " ".join(f"word{i % 97}" for i in range(2_000))
    user = provider._build_summarization_prompts(short, "T", None, _MAX_LENGTH, 100)[1]
    assert short in user
