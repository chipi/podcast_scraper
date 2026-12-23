"""The staged summary call is a use case of ``summarize``: clipped like the episode prompts, and
retried once when cut (summary_prose D2, D4).

Record: ``docs/wip/changes/summary_prose.md``. The board and storyline use cases render their own
material and get no cut-retry; both stay as they are.
"""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, Mock, patch

import pytest

from podcast_scraper.config import Config
from podcast_scraper.providers.anthropic.anthropic_provider import AnthropicProvider
from podcast_scraper.providers.common.summary_use_case import (
    build_use_case_prompts,
    SummaryUseCase,
)
from podcast_scraper.providers.gemini.gemini_provider import GeminiProvider
from podcast_scraper.providers.grok.grok_provider import GrokProvider
from podcast_scraper.providers.mistral.mistral_provider import MistralProvider
from podcast_scraper.providers.ml.summllama_provider import SummLlamaProvider
from podcast_scraper.providers.ollama.ollama_provider import OllamaProvider
from podcast_scraper.providers.openai.openai_provider import OpenAICompatibleProvider
from podcast_scraper.summarization.summary_prompt import (
    summary_reply_tokens,
    summary_spec,
    summary_use_case,
)

pytestmark = pytest.mark.unit

_MODEL = "NVFP4/Qwen3-30B-A3B-Instruct-2507-FP4"
#: About 7,600 tokens at the 3.15 estimate.
_LONG = " ".join(f"word{i % 997}" for i in range(3_000))
_PROSE = "The guest explains why the ports moved north and what the crown did about it."
_BOARD = SummaryUseCase(
    system_prompt="summarization/board_system_v1",
    user_prompt="summarization/board_user_v1",
    stage="board_summary",
    max_length=700,
    params={"document": "The board's material."},
)


def _vllm(window: int = 65_536) -> Any:
    from podcast_scraper.providers.vllm import VLLMProvider

    with patch("openai.OpenAI", return_value=MagicMock()):
        provider = VLLMProvider(
            Config(
                rss="https://example.com/feed.xml",
                summary_provider="vllm",
                speaker_detector_provider="vllm",
                generate_summaries=True,
                generate_metadata=True,
                vllm_api_base="http://dgx:8003/v1",
                vllm_summary_model=_MODEL,
                vllm_speaker_model=_MODEL,
                vllm_verify_served_model=False,
            )
        )
    provider.count_tokens = lambda *a, **k: None  # type: ignore[method-assign]
    provider.max_context_tokens = window
    provider._summarization_initialized = True
    return provider


def _reply(content: str, finish: str) -> Mock:
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    response.choices[0].finish_reason = finish
    response.usage = Mock()
    response.usage.prompt_tokens = 2_458
    response.usage.completion_tokens = 512 if finish == "length" else 120
    response.usage.prompt_tokens_details = None
    response.model = _MODEL
    response.id = "r"
    return response


def _serve(provider: Any, *replies: Mock) -> List[Dict[str, Any]]:
    sent: List[Dict[str, Any]] = []
    queue = list(replies)

    def create(**kwargs: Any) -> Mock:
        sent.append(kwargs)
        return queue.pop(0)

    provider.client.chat.completions.create = create
    return sent


def _budget(kwargs: Dict[str, Any]) -> int:
    return int(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0)


@pytest.mark.parametrize("form", ["short", "long"])
def test_the_summary_use_case_names_the_shared_prompts_and_carries_the_spec(form: str) -> None:
    case = summary_use_case(form, transcript="T", title="A title")
    assert case.system_prompt == "summarization/summary_system_v1"
    assert case.user_prompt == "summarization/summary_v1"
    assert case.stage == "summarization"
    assert case.max_length == summary_reply_tokens(form)
    assert dict(case.params) == {
        "transcript": "T",
        "title": "A title",
        "summary_spec": summary_spec(form),
    }
    assert case.transcript_param == "transcript"
    assert case.retry_when_cut is True


def test_the_use_case_renders_the_transcript_it_is_handed() -> None:
    case = summary_use_case("short", transcript="THE WHOLE TRANSCRIPT", title=None)
    _system, user, _sn, _un = build_use_case_prompts("openai", case, transcript="THE CLIPPED ONE")
    assert "THE CLIPPED ONE" in user and "THE WHOLE TRANSCRIPT" not in user


def test_a_use_case_with_no_transcript_slot_renders_its_own_params() -> None:
    assert build_use_case_prompts("openai", _BOARD, transcript="IGNORED") == (
        build_use_case_prompts("openai", _BOARD)
    )


@pytest.mark.parametrize(
    "cls",
    [
        AnthropicProvider,
        GeminiProvider,
        GrokProvider,
        MistralProvider,
        OllamaProvider,
        OpenAICompatibleProvider,
    ],
)
def test_every_chat_provider_renders_its_own_transcript_into_the_use_case(cls: Any) -> None:
    case = summary_use_case("short", transcript="THE WHOLE TRANSCRIPT", title=None)
    provider = object.__new__(cls)
    if cls is OllamaProvider:
        provider.cfg = Config(rss="https://example.com/feed.xml", summary_provider="ollama")
        provider.summary_model = "llama3.1:8b"
    prompts = cls._build_summarization_prompts(
        provider, "THE CLIPPED ONE", None, None, 512, 0, None, use_case=case
    )
    assert "THE CLIPPED ONE" in prompts[1] and "THE WHOLE TRANSCRIPT" not in prompts[1]


def test_summllama_renders_its_own_transcript_into_the_use_case() -> None:
    case = summary_use_case("short", transcript="THE WHOLE TRANSCRIPT", title=None)
    provider = object.__new__(SummLlamaProvider)
    _system, user, _sn, _un = provider._build_summarization_prompts(
        "THE CLIPPED ONE", "paragraph", use_case=case
    )
    assert "THE CLIPPED ONE" in user and "THE WHOLE TRANSCRIPT" not in user


def test_the_summary_call_is_clipped_to_the_window() -> None:
    provider = _vllm(window=4_096)
    sent = _serve(provider, _reply(_PROSE, "stop"))
    case = summary_use_case("short", transcript=_LONG, title=None)
    provider.summarize(text=_LONG, params={"use_case": case})
    sent_chars = sum(len(str(m.get("content") or "")) for m in sent[0]["messages"])
    assert sent_chars < len(_LONG)


@pytest.mark.parametrize("form", ["short", "long"])
def test_a_cut_summary_reply_is_retried_once_at_twice_the_budget(form: str) -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_PROSE[:20], "length"), _reply(_PROSE, "stop"))
    case = summary_use_case(form, transcript=_LONG, title=None)
    result = provider.summarize(text=_LONG, params={"use_case": case})
    budget = summary_reply_tokens(form)
    assert [_budget(k) for k in sent] == [budget, budget * 2]
    assert result["summary"] == _PROSE


def test_the_board_use_case_still_has_no_floor() -> None:
    provider = _vllm()
    assert provider._summary_reply_floor(None, _BOARD) == 0
    case = summary_use_case("short", transcript=_LONG, title=None)
    assert provider._summary_reply_floor(None, case) == summary_reply_tokens("short")
