"""One token budget for every LLM stage, read from the provider base (Common #195).

The budget used to exist in three forms: a counted clip on the OpenAI-compatible family, a
character cut at 3.5 x 0.9 on five other providers, and nothing on the rest. Every provider now
answers the same three questions from ``ExtensibleProvider``: ``count_tokens``,
``served_context_tokens`` and ``clip_transcript_to_budget``. A provider with no tokenizer answers
``None`` to the first and its clip falls back to the pessimistic estimate, quietly.

All text is synthetic.
"""

from __future__ import annotations

import inspect
import logging
import math
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from podcast_scraper import config, config_constants
from podcast_scraper.kg import llm_extract
from podcast_scraper.providers.common.token_budget import (
    CONTEXT_MARGIN_TOKENS,
    estimate_tokens,
    fit_text_to_token_budget,
    new_token_count_cache,
)
from podcast_scraper.providers.extensible import ExtensibleProvider

pytestmark = pytest.mark.unit

_NAMES = ("count_tokens", "served_context_tokens", "clip_transcript_to_budget")
_TEXT = " ".join(f"word{i % 997} and" for i in range(250_000))

#: provider -> (config key naming its key or base, the window it declares when nothing says)
_FOUR = {
    "anthropic": 200_000,
    "gemini": 2_000_000,
    "grok": 128_000,
    "mistral": 256_000,
}


def _class(name: str) -> Any:
    import importlib

    paths = {
        "anthropic": "podcast_scraper.providers.anthropic.anthropic_provider.AnthropicProvider",
        "gemini": "podcast_scraper.providers.gemini.gemini_provider.GeminiProvider",
        "grok": "podcast_scraper.providers.grok.grok_provider.GrokProvider",
        "mistral": "podcast_scraper.providers.mistral.mistral_provider.MistralProvider",
        "ollama": "podcast_scraper.providers.ollama.ollama_provider.OllamaProvider",
        "ml": "podcast_scraper.providers.ml.ml_provider.MLProvider",
        "openai": "podcast_scraper.providers.openai.openai_provider.OpenAIProvider",
        "compatible": "podcast_scraper.providers.openai.openai_provider.OpenAICompatibleProvider",
        "vllm": "podcast_scraper.providers.vllm.vllm_provider.VLLMProvider",
        "deepseek": "podcast_scraper.providers.deepseek.deepseek_provider.DeepSeekProvider",
        "groq": "podcast_scraper.providers.groq.groq_provider.GroqProvider",
        "litellm": "podcast_scraper.providers.litellm.litellm_provider.LiteLLMProvider",
        "qwen": "podcast_scraper.providers.qwen.qwen_provider.QwenProvider",
    }
    module, _, cls = paths[name].rpartition(".")
    return getattr(importlib.import_module(module), cls)


def _built(name: str, **extra: Any) -> Any:
    """The provider as the factory builds it (no client call is made)."""
    data: Dict[str, Any] = {
        "rss_url": "https://example.com/feed.xml",
        "summary_provider": name,
        "speaker_detector_provider": name,
        "transcribe_missing": False,
        "generate_summaries": True,
        **extra,
    }
    if name == "ollama":
        data["ollama_api_base"] = "http://localhost:11434/v1"
    else:
        data[f"{name}_api_key"] = "test-api-key-123"
    cls = _class(name)
    with patch.object(cls, "_validate_ollama_running", create=True, return_value=None):
        try:
            return cls(config.Config.model_validate(data))
        except ImportError as exc:  # CI's unit job has no llm extra, so no mistralai
            pytest.skip(f"cannot construct {cls.__name__} in this environment: {exc}")


def _bare(name: str, window: Optional[int]) -> Any:
    provider = object.__new__(_class(name))
    provider._summarization_initialized = True
    provider.max_context_tokens = window
    provider.summary_model = "m"
    provider._context_limits = {}
    provider._token_count_cache = new_token_count_cache()
    provider.cfg = None
    return provider


@pytest.mark.parametrize("name", ["anthropic", "gemini", "grok", "mistral", "ollama", "ml"])
def test_every_provider_class_has_the_three_methods(name: str) -> None:
    cls = _class(name)
    for method in _NAMES:
        assert callable(getattr(cls, method)), (name, method)


def test_the_openai_family_inherits_what_it_used_to_define() -> None:
    from podcast_scraper.providers.openai.openai_provider import OpenAICompatibleProvider

    for method in _NAMES:
        assert method not in OpenAICompatibleProvider.__dict__, method
    for name in ("openai", "deepseek", "groq", "litellm", "qwen"):
        for method in _NAMES:
            assert getattr(_class(name), method) is getattr(ExtensibleProvider, method), (
                name,
                method,
            )


def test_the_base_defines_all_three_and_the_vendors_without_a_tokenizer_do_not() -> None:
    for method in _NAMES:
        assert method in ExtensibleProvider.__dict__, method
    for name in ("anthropic", "gemini", "grok", "mistral", "ollama", "ml"):
        for method in _NAMES:
            assert method not in _class(name).__dict__, (name, method)


@pytest.mark.parametrize("name,window", sorted(_FOUR.items()))
def test_the_four_report_their_declared_window(name: str, window: int) -> None:
    provider = _built(name)
    assert provider.served_context_tokens() == window
    assert provider.served_context_tokens("any-model") == window
    assert provider.count_tokens("some text") is None


def test_ollama_reports_the_window_it_serves() -> None:
    assert _built("ollama").served_context_tokens() == 32_768
    assert _built("ollama", ollama_num_ctx=16_384).served_context_tokens() == 16_384
    declared = _built("ollama", ollama_max_context_tokens=8_192).served_context_tokens()
    assert declared == 8_192


def test_a_learned_limit_below_the_declared_window_wins_on_every_provider() -> None:
    provider = _built("anthropic")
    provider._context_limits = {provider.summary_model: 50_000}
    assert provider.served_context_tokens() == 50_000
    provider._context_limits = {provider.summary_model: 900_000}
    assert provider.served_context_tokens() == 200_000


@pytest.mark.parametrize("name", ["ml", "deepseek"])
def test_a_provider_with_no_window_reports_none_and_clips_nothing(name: str) -> None:
    provider = object.__new__(_class(name))
    assert provider.served_context_tokens() is None
    assert (
        provider.clip_transcript_to_budget(_TEXT, response_tokens=2_048, instruction_tokens=1_024)
        is _TEXT
    )


def test_a_base_window_leaves_capabilities_alone() -> None:
    # A class attribute ``max_context_tokens = None`` on the base would turn the 0 a provider with
    # no window yields at providers/capabilities.py into None.
    assert "max_context_tokens" not in ExtensibleProvider.__dict__
    assert getattr(object.__new__(_class("ml")), "max_context_tokens", 0) == 0


@pytest.mark.parametrize("name", sorted(_FOUR))
def test_the_shared_clip_is_the_one_budget_with_the_pessimistic_estimate(name: str) -> None:
    provider = _built(name)
    window = _FOUR[name]
    got = provider.clip_transcript_to_budget(
        _TEXT * 5, response_tokens=2_048, instruction_tokens=1_024
    )
    want = fit_text_to_token_budget(_TEXT * 5, window - 2_048 - 1_024, None)
    assert got == want
    assert 0 < len(got) < len(_TEXT * 5)


def test_the_reserve_beside_the_reply_is_the_callers_to_set() -> None:
    provider = _built("grok")
    a = provider.clip_transcript_to_budget(_TEXT, response_tokens=2_048, instruction_tokens=1_024)
    b = provider.clip_transcript_to_budget(_TEXT, response_tokens=2_048, instruction_tokens=5_000)
    assert len(a) == int((128_000 - 2_048 - 1_024) * 3.15)
    assert len(b) == int((128_000 - 2_048 - 5_000) * 3.15)


def test_a_counted_clip_asks_the_provider_to_count() -> None:
    provider = _bare("vllm", 65_536)
    asked: List[str] = []

    def count(text: str, model: Optional[str] = None) -> int:
        asked.append(text)
        return math.ceil(len(text) / 3.19)

    provider.count_tokens = count
    out = provider.clip_transcript_to_budget(_TEXT, response_tokens=2_048, instruction_tokens=1_024)
    assert asked and asked[0] == _TEXT
    assert math.ceil(len(out) / 3.19) <= 65_536 - 2_048 - 1_024


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_no_tokenizer_warning_where_nothing_counts(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _bare(name, 128_000) if name == "openai" else _built(name)
    caplog.set_level(logging.WARNING)
    provider.clip_transcript_to_budget(_TEXT * 5, response_tokens=2_048, instruction_tokens=1_024)
    assert not [r for r in caplog.records if "tokenizer unavailable" in r.getMessage()]


def test_a_counting_provider_is_asked_once_for_a_text_that_fits() -> None:
    provider = _bare("vllm", 65_536)
    asked: List[str] = []
    provider.count_tokens = lambda text, model=None: asked.append(text) or 10  # type: ignore
    provider.clip_transcript_to_budget(_TEXT, response_tokens=2_048, instruction_tokens=1_024)
    assert asked == [_TEXT]


def test_the_budget_names_are_never_wrapped_for_failover() -> None:
    from podcast_scraper.summarization.fallback import _NEVER_WRAPPED

    for method in _NAMES:
        assert method in _NEVER_WRAPPED, method


# --- the KG clip goes through the shared one ---------------------------------------------------


class _Recorder(ExtensibleProvider):
    """A provider whose clip is a recording stub, to see what the KG clip asks of it."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.max_context_tokens = 65_536
        self.summary_model = "m"

    def count_tokens(self, text: str, model: Optional[str] = None) -> Optional[int]:
        return max(1, len(text) // 4)

    def clip_transcript_to_budget(self, text: str, **kwargs: Any) -> str:
        self.calls.append({"text": text, **kwargs})
        return text[:100]


def test_clip_kg_text_goes_through_the_shared_clip() -> None:
    provider = _Recorder()
    body = "x" * 5_000
    out = llm_extract.clip_kg_text(
        provider, body, model="m", episode_title="Ep", max_topics=10, max_entities=15
    )
    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call["text"] == body
    assert call["label"] == "kg"
    assert call["model"] == "m"
    assert call["response_tokens"] == llm_extract.kg_response_tokens(10, 15)

    def tokens(part: str) -> int:
        return provider.count_tokens(part) or estimate_tokens(part)

    reserve = (
        tokens(llm_extract.build_kg_transcript_system_prompt(10, 15))
        + tokens(llm_extract.build_kg_user_prompt("", "Ep", 10, 15, prompt_version="v4"))
        + tokens(llm_extract.KG_TRUNCATION_MARKER)
        + CONTEXT_MARGIN_TOKENS
    )
    assert call["instruction_tokens"] == reserve
    assert out == "x" * 100 + llm_extract.KG_TRUNCATION_MARKER


# --- Ollama's summary is cut by the shared clip, at its counted prompt --------------------------


def _ollama_summary_prompt(provider: Any, text: str, max_length: int) -> str:
    return str(provider._build_summarization_prompts(text, "T", None, max_length, 100)[1])


def test_ollama_summarizes_through_the_shared_clip() -> None:
    provider = _built("ollama")
    seen: List[Dict[str, Any]] = []
    real = provider.clip_transcript_to_budget

    def spy(text: str, **kwargs: Any) -> str:
        seen.append(kwargs)
        return str(real(text, **kwargs))

    provider.clip_transcript_to_budget = spy
    _ollama_summary_prompt(provider, _TEXT, 650)
    assert [k["response_tokens"] for k in seen] == [650]


@pytest.mark.parametrize("max_length", [650, 1_536])
def test_ollama_summary_is_cut_at_its_counted_reserve(max_length: int) -> None:
    provider = _built("ollama")
    system_prompt, user_prompt = provider._build_summarization_prompts(
        "", "T", None, max_length, 100, clip=False
    )[:2]
    reserve = provider.prompt_tokens(system_prompt, user_prompt)
    # The prompt it sends, not the fixed 1,024 the clip used to hold back (#195 step 2).
    assert reserve > config_constants.GI_QUOTE_INSTRUCTION_TOKEN_RESERVE
    budget = len(fit_text_to_token_budget(_TEXT, 32_768 - max_length - reserve, None))
    assert 0 < budget < len(_TEXT)
    prompt = _ollama_summary_prompt(provider, _TEXT, max_length)
    assert _TEXT[:budget] in prompt
    assert _TEXT[: budget + 1] not in prompt


def test_ollama_summary_under_the_budget_is_sent_whole() -> None:
    provider = _built("ollama")
    short = _TEXT[:20_000].strip()
    assert short in _ollama_summary_prompt(provider, short, 650)


# --- no provider module holds a character budget -----------------------------------------------


def test_only_the_scrape_gate_calls_the_character_budget() -> None:
    import pathlib

    import podcast_scraper

    root = pathlib.Path(inspect.getfile(podcast_scraper)).parent
    callers = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if "config_constants.scrape_gate_budget_chars(" in p.read_text(encoding="utf-8")
        and p.name != "config_constants.py"
    )
    assert callers == ["workflow/stages/scraping.py"]


def test_a_window_the_reserves_alone_exhaust_clips_to_empty() -> None:
    provider = _built("anthropic")
    window = provider.served_context_tokens()
    clipped = provider.clip_transcript_to_budget(
        _TEXT, response_tokens=window, instruction_tokens=1_024
    )
    assert clipped == ""
