"""The KG prompt fits the served window, on every provider (#192).

Prod, 2026-12-19 04:40Z, prod_dgx_full (vLLM Qwen3-30B behind LiteLLM, a 65,536-token window): one
news article's KG call was refused twice. KG clipped the text by characters at 3.5 x 0.9 chars a
token from the declared window (196,761 chars) and reserved 1,024 tokens for a prompt that is about
1,900 on its own. The article ran at about 3.19 chars a token (the summary's measured clip of the
same item), so the clipped prompt was about 63,490 tokens. The retry clamped the reply to 2,047 from
the server's "at least 63489" and the server then counted 63,490: 65,537, one over.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, Optional

import pytest

from podcast_scraper.kg import llm_extract
from podcast_scraper.kg.llm_extract import kg_response_tokens
from podcast_scraper.providers.common.token_budget import new_token_count_cache
from podcast_scraper.providers.openai.openai_provider import _context_clamp_token_budget

pytestmark = pytest.mark.unit

_WINDOW = 65_536
_TOPICS = 10
_ENTITIES = 15
#: The reply every KG call here asks for and the clip reserves (#193d: sized, was 2,048).
KG_RESPONSE_TOKENS = kg_response_tokens(_TOPICS, _ENTITIES)
_TEXT = " ".join(f"word{i % 997} and" for i in range(25_000))

#: The 12-19 retry's own refusal; the first 400 was not logged, but the clamp line quoted its count.
_FIRST_REFUSAL = (
    "litellm.ContextWindowExceededError: maximum context length is 65536 tokens. However, you "
    "requested 2048 output tokens and your prompt contains at least 63489 input tokens"
)


def _dense(text: str) -> int:
    """Denser than the 3.184 chars a token at which the old 196,761-char clip still fits."""
    return math.ceil(len(text) / 3.0)


def _estimated(text: str) -> int:
    """The pessimistic estimate a provider without a tokenizer is held to (3.5 x 0.9)."""
    return math.ceil(len(text) / 3.15)


def _provider_classes() -> Dict[str, Any]:
    from podcast_scraper.providers.anthropic.anthropic_provider import AnthropicProvider
    from podcast_scraper.providers.gemini.gemini_provider import GeminiProvider
    from podcast_scraper.providers.grok.grok_provider import GrokProvider
    from podcast_scraper.providers.mistral.mistral_provider import MistralProvider
    from podcast_scraper.providers.ollama.ollama_provider import OllamaProvider
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider
    from podcast_scraper.providers.vllm.vllm_provider import VLLMProvider

    return {
        "openai": OpenAIProvider,
        "vllm": VLLMProvider,
        "anthropic": AnthropicProvider,
        "gemini": GeminiProvider,
        "grok": GrokProvider,
        "mistral": MistralProvider,
        "ollama": OllamaProvider,
    }


_PROVIDERS = ["openai", "vllm", "anthropic", "gemini", "grok", "mistral", "ollama"]


class _Built(Exception):
    """Raised once the user prompt exists, so no client is needed."""


def _bare(name: str, window: Optional[int]) -> Any:
    provider = object.__new__(_provider_classes()[name])
    provider._summarization_initialized = True
    provider.max_context_tokens = window
    provider.summary_model = "m"
    provider._context_limits = {}
    provider._token_count_cache = new_token_count_cache()
    provider.cfg = None
    return provider


def _prompt_of(provider: Any, text: str, monkeypatch: pytest.MonkeyPatch) -> Dict[str, str]:
    real = llm_extract.build_kg_user_prompt
    seen: Dict[str, str] = {}

    def capture(transcript: str, *args: Any, **kwargs: Any) -> str:
        if not transcript:
            return real(transcript, *args, **kwargs)  # the reserve's render of KG's own prompt
        seen["text"] = transcript
        seen["user"] = real(transcript, *args, **kwargs)
        raise _Built

    monkeypatch.setattr(llm_extract, "build_kg_user_prompt", capture)
    with pytest.raises(_Built):
        provider.extract_kg_graph(
            text, episode_title="An episode", max_topics=_TOPICS, max_entities=_ENTITIES
        )
    seen["system"] = llm_extract.build_kg_transcript_system_prompt(_TOPICS, _ENTITIES)
    return seen


def _prompt_tokens(seen: Dict[str, str], count: Callable[[str], int]) -> int:
    return count(seen["system"]) + count(seen["user"])


@pytest.mark.parametrize("name", _PROVIDERS)
def test_a_dense_text_fits_where_the_backend_counts(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _bare(name, _WINDOW)
    provider.count_tokens = lambda text, *a, **k: _dense(text)
    seen = _prompt_of(provider, _TEXT, monkeypatch)
    assert _prompt_tokens(seen, _dense) + KG_RESPONSE_TOKENS <= _WINDOW


@pytest.mark.parametrize("name", _PROVIDERS)
def test_the_whole_prompt_fits_the_estimate_where_nothing_counts(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _prompt_of(_bare(name, _WINDOW), _TEXT, monkeypatch)
    assert _prompt_tokens(seen, _estimated) + KG_RESPONSE_TOKENS <= _WINDOW


@pytest.mark.parametrize("name", ["openai", "vllm"])
def test_a_window_learned_from_a_400_shrinks_the_kg_clip(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _bare(name, _WINDOW)
    provider._context_limits["m"] = 32_768
    seen = _prompt_of(provider, _TEXT, monkeypatch)
    assert _prompt_tokens(seen, _estimated) + KG_RESPONSE_TOKENS <= 32_768


@pytest.mark.parametrize("name", _PROVIDERS)
def test_an_unknown_window_leaves_the_text_uncut(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _prompt_of(_bare(name, None), _TEXT, monkeypatch)
    assert seen["text"] == _TEXT.strip()


@pytest.mark.parametrize("name", _PROVIDERS)
def test_a_text_under_the_budget_is_sent_whole(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    short = _TEXT[:20_000].strip()
    seen = _prompt_of(_bare(name, _WINDOW), short, monkeypatch)
    assert seen["text"] == short


#: Tokens a chat template adds around the counted message contents; the clamp's margin covers it.
_TEMPLATE = 64

#: The registered margin (#192 v3/v4) for what no count sees: the template, a stray special token.
_CONTEXT_MARGIN_TOKENS = 96


def _counting_openai_provider(client: Any) -> Any:
    from unittest.mock import patch

    from podcast_scraper import config
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider

    cfg = config.Config(
        transcription_provider="whisper",
        speaker_detector_provider="openai",
        summary_provider="openai",
        transcribe_missing=False,
        auto_speakers=True,
        generate_summaries=True,
        openai_api_key="test-api-key-123",
    )
    with patch("openai.OpenAI", return_value=client):
        provider = OpenAIProvider(cfg)
        provider.initialize()
    provider.count_tokens = lambda text, *a, **k: _dense(text)  # type: ignore[method-assign]
    return provider


def test_the_up_front_clamp_counts_where_the_backend_can() -> None:
    from unittest.mock import Mock

    client = Mock()
    provider = _counting_openai_provider(client)
    provider._context_limits["m"] = _WINDOW
    # Counted 62,000; the 3.15 estimate sees 59,048 and would leave 4,096 alone.
    provider._chat_create(
        model="m", messages=[{"role": "user", "content": "x" * 186_000}], max_tokens=4096
    )
    sent = client.chat.completions.create.call_args.kwargs
    assert 62_000 + _TEMPLATE + sent["max_tokens"] <= _WINDOW


def test_the_retry_after_a_400_counts_where_the_backend_can() -> None:
    from unittest.mock import Mock

    client = Mock()
    client.chat.completions.create.side_effect = [Exception(_FIRST_REFUSAL), Mock()]
    provider = _counting_openai_provider(client)
    # Counted 64,500; the 3.15 estimate sees 61,429, under the server's bound N = 63,489.
    provider._chat_create(
        model="m", messages=[{"role": "user", "content": "x" * 193_500}], max_tokens=2048
    )
    assert client.chat.completions.create.call_count == 2
    retried = client.chat.completions.create.call_args.kwargs
    assert 64_500 + _TEMPLATE + retried["max_tokens"] <= _WINDOW


def _fits_or_refuses(kwargs: Dict[str, Any], clamped: bool, prompt: int) -> None:
    if clamped:
        assert prompt + _TEMPLATE + kwargs["max_tokens"] <= _WINDOW
    else:
        assert kwargs["max_tokens"] == 2048


def test_a_retry_whose_prompt_is_well_above_the_servers_bound_fits_or_refuses() -> None:
    # "at least N" is the server's own bound, limit - max_tokens + 1 (vLLM #42474), never the
    # prompt: 63,489 = 65,536 - 2,048 + 1. This prompt is 64,500 tokens at 3.15 chars a token,
    # far enough above N + the margin that only the estimate can size the retry.
    real = 64_500
    kwargs: Dict[str, Any] = {
        "max_tokens": 2048,
        "messages": [{"content": "x" * math.ceil(real * 3.15)}],
    }
    clamped = _context_clamp_token_budget(kwargs, _WINDOW, prompt_hint=_FIRST_REFUSAL)
    _fits_or_refuses(kwargs, clamped, real)


def test_a_retry_counts_the_prompt_where_the_backend_can() -> None:
    # 193,500 chars: 61,429 tokens at the 3.15 estimate, under N, but 64,500 counted.
    real = 64_500
    kwargs: Dict[str, Any] = {"max_tokens": 2048, "messages": [{"content": "x" * (real * 3)}]}
    clamped = _context_clamp_token_budget(
        kwargs, _WINDOW, prompt_hint=_FIRST_REFUSAL, count_tokens=_dense
    )
    _fits_or_refuses(kwargs, clamped, real)


def test_the_clamp_leaves_room_for_the_chat_template() -> None:
    # Counted contents of 60,000 tokens: the server also sees the template's tokens.
    kwargs: Dict[str, Any] = {"max_tokens": 8192, "messages": [{"content": "x" * 180_000}]}
    clamped = _context_clamp_token_budget(kwargs, _WINDOW, count_tokens=_dense)
    _fits_or_refuses(kwargs, clamped, 60_000)


def test_another_stage_is_clamped_up_front_by_the_pessimistic_estimate() -> None:
    from unittest.mock import Mock, patch

    from podcast_scraper import config
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider

    cfg = config.Config(
        transcription_provider="whisper",
        speaker_detector_provider="openai",
        summary_provider="openai",
        transcribe_missing=False,
        auto_speakers=True,
        generate_summaries=True,
        openai_api_key="test-api-key-123",
    )
    client = Mock()
    with patch("openai.OpenAI", return_value=client):
        provider = OpenAIProvider(cfg)
        provider.initialize()
    provider._context_limits["m"] = _WINDOW
    # 62,000 tokens at 3.15 chars a token; the old 3.5 estimate saw 55,800 and left 4,096 alone.
    prompt = 62_000
    provider._chat_create(
        model="m",
        messages=[{"role": "user", "content": "x" * (prompt * 315 // 100)}],
        max_tokens=4096,
        _lf_stage="summary",
    )
    sent = client.chat.completions.create.call_args.kwargs
    assert prompt + _TEMPLATE + sent["max_tokens"] <= _WINDOW


def test_the_kg_clip_reserves_its_prompt_the_marker_and_a_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper.providers.common import token_budget

    provider = _bare("vllm", _WINDOW)
    provider.count_tokens = lambda text, *a, **k: _dense(text)
    budgets = []
    fit = token_budget.fit_text_to_token_budget

    def spy(*args: Any, **kwargs: Any) -> str:
        bound = inspect.signature(fit).bind(*args, **kwargs)
        budgets.append(bound.arguments["max_tokens"])
        return fit(*args, **kwargs)

    monkeypatch.setattr(token_budget, "fit_text_to_token_budget", spy)
    empty_user = llm_extract.build_kg_user_prompt("", "An episode", _TOPICS, _ENTITIES)
    _prompt_of(provider, _TEXT, monkeypatch)
    own = _dense(llm_extract.build_kg_transcript_system_prompt(_TOPICS, _ENTITIES)) + _dense(
        empty_user
    )
    marker = _dense("\n\n[Transcript truncated.]")
    reserve = own + marker + _CONTEXT_MARGIN_TOKENS
    assert budgets == [_WINDOW - KG_RESPONSE_TOKENS - reserve]


@pytest.mark.parametrize("answered", [0, 1])
def test_a_dense_text_fits_when_the_tokenizer_goes_away_mid_run(
    answered: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The text is counted `answered` times, then the tokenizer is gone: 0 = before the clip's
    # first measure of the whole text (the shared clip counts it once and asks no second time),
    # 1 = inside the measure-and-shrink rounds.
    provider = _bare("vllm", _WINDOW)
    long_counts = []

    def count(text: str, *args: Any, **kwargs: Any) -> Optional[int]:
        if len(text) < 50_000:
            return _dense(text)
        long_counts.append(len(text))
        return _dense(text) if len(long_counts) <= answered else None

    provider.count_tokens = count
    seen = _prompt_of(provider, _TEXT, monkeypatch)
    assert len(long_counts) > answered
    assert _prompt_tokens(seen, _estimated) + KG_RESPONSE_TOKENS <= _WINDOW


@pytest.mark.parametrize("window", [2_500, 1_000])
def test_a_window_too_small_for_the_prompt_returns_none_and_says_so(
    window: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _bare("vllm", window)
    real = llm_extract.build_kg_user_prompt

    def refuse(transcript: str, *args: Any, **kwargs: Any) -> str:
        if transcript:
            pytest.fail("no prompt fits")
        return real(transcript, *args, **kwargs)

    monkeypatch.setattr(llm_extract, "build_kg_user_prompt", refuse)
    with caplog.at_level("WARNING"):
        assert provider.extract_kg_graph(_TEXT, max_topics=_TOPICS, max_entities=_ENTITIES) is None
    assert any("kg" in r.getMessage().lower() for r in caplog.records)


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_an_empty_text_asks_nothing(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _bare("vllm", _WINDOW)
    monkeypatch.setattr(
        llm_extract, "build_kg_user_prompt", lambda *a, **k: pytest.fail("nothing to ask")
    )
    assert provider.extract_kg_graph(text) is None


def test_a_kg_model_override_reads_its_own_window_and_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _bare("vllm", _WINDOW)
    provider._context_limits["kg-model"] = 32_768
    models = []

    def count(text: str, model: Optional[str] = None) -> int:
        models.append(model)
        return _dense(text)

    provider.count_tokens = count
    real = llm_extract.build_kg_user_prompt
    seen: Dict[str, str] = {}

    def capture(transcript: str, *args: Any, **kwargs: Any) -> str:
        if not transcript:
            return real(transcript, *args, **kwargs)
        seen["user"] = real(transcript, *args, **kwargs)
        raise _Built

    monkeypatch.setattr(llm_extract, "build_kg_user_prompt", capture)
    with pytest.raises(_Built):
        provider.extract_kg_graph(
            _TEXT,
            max_topics=_TOPICS,
            max_entities=_ENTITIES,
            params={"kg_extraction_model": "kg-model"},
        )
    seen["system"] = llm_extract.build_kg_transcript_system_prompt(_TOPICS, _ENTITIES)
    assert "kg-model" in models
    assert _prompt_tokens(seen, _dense) + KG_RESPONSE_TOKENS <= 32_768


@pytest.mark.parametrize("name", ["openai", "vllm"])
def test_a_learned_limit_above_the_declared_one_does_not_widen_it(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _bare(name, _WINDOW)
    provider._context_limits["m"] = 131_072
    seen = _prompt_of(provider, _TEXT, monkeypatch)
    assert _prompt_tokens(seen, _estimated) + KG_RESPONSE_TOKENS <= _WINDOW


def test_a_text_in_the_fallback_band_is_now_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    # Between the new clip and the old one at Ollama's default 32,768: sent whole before, and
    # the whole prompt then ran past the window at the pessimistic estimate.
    band = _TEXT[:92_000].strip()
    seen = _prompt_of(_bare("ollama", 32_768), band, monkeypatch)
    assert len(seen["text"]) < len(band)
    assert _prompt_tokens(seen, _estimated) + KG_RESPONSE_TOKENS <= 32_768


def test_the_assembled_messages_fit_the_window() -> None:
    from unittest.mock import Mock, patch

    from podcast_scraper import config
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider

    cfg = config.Config(
        transcription_provider="whisper",
        speaker_detector_provider="openai",
        summary_provider="openai",
        transcribe_missing=False,
        auto_speakers=True,
        generate_summaries=True,
        openai_api_key="test-api-key-123",
    )
    client = Mock()
    reply = Mock()
    reply.choices = [Mock(finish_reason="stop", message=Mock(content='{"topics": []}'))]
    reply.usage = Mock(prompt_tokens=1, completion_tokens=1)
    client.chat.completions.create.return_value = reply
    with patch("openai.OpenAI", return_value=client):
        provider = OpenAIProvider(cfg)
        provider.initialize()
    provider.max_context_tokens = _WINDOW
    provider.count_tokens = lambda text, *a, **k: _dense(text)  # type: ignore[method-assign]
    with patch(
        "podcast_scraper.utils.provider_metrics.retry_with_metrics",
        side_effect=lambda fn, **kwargs: fn(),
    ):
        provider.extract_kg_graph(_TEXT, max_topics=_TOPICS, max_entities=_ENTITIES)
    sent = client.chat.completions.create.call_args.kwargs
    budget = sent.get("max_tokens") or sent.get("max_completion_tokens")
    assert budget == KG_RESPONSE_TOKENS
    assert sum(_dense(str(m["content"])) for m in sent["messages"]) + budget <= _WINDOW


def test_a_learned_limit_above_the_declared_one_leaves_a_summary_clip_at_declared() -> None:
    provider = _bare("openai", _WINDOW)
    provider._context_limits["m"] = 131_072
    provider.count_tokens = lambda text, *a, **k: _dense(text)
    clipped = provider.clip_transcript_to_budget(
        _TEXT * 2, response_tokens=4096, instruction_tokens=1_024
    )
    assert _dense(clipped) + 4096 <= _WINDOW


def test_a_repeated_text_is_counted_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import json
    from types import SimpleNamespace

    provider = _bare("vllm", _WINDOW)
    provider.cfg = SimpleNamespace(vllm_api_base="http://dgx.example/v1", vllm_api_key_env="")
    provider._resolve_api_key = lambda cfg: "k"
    calls = []

    def answer(request: Any, timeout: float = 0) -> Any:
        calls.append(request.full_url)
        return io.BytesIO(json.dumps({"count": 7}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", answer)
    assert provider.count_tokens("the same message") == 7
    assert provider.count_tokens("the same message") == 7
    assert calls == ["http://dgx.example/tokenize"]


def test_a_tokenizer_outage_is_waited_on_once_not_per_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A KG call counts its system prompt, empty user prompt, marker and text in turn. During a
    # /tokenize hang each count could wait out the 30 s timeout, about 120 s a call (review of
    # 5eae065ba). One failure sends later counts straight to the estimate for a while.
    from types import SimpleNamespace

    provider = _bare("vllm", _WINDOW)
    provider.cfg = SimpleNamespace(vllm_api_base="http://dgx.example/v1", vllm_api_key_env="")
    provider._resolve_api_key = lambda cfg: "k"
    now = [1_000.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    calls = []

    def hang(request: Any, timeout: float = 0) -> Any:
        calls.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", hang)
    assert [provider.count_tokens(t) for t in ("system", "user", "marker", "text")] == [None] * 4
    assert len(calls) == 1
    now[0] += 61
    assert provider.count_tokens("text") is None
    assert len(calls) == 2
