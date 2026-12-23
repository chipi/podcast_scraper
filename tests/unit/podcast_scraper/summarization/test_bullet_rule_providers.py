"""Each provider's staged bullets prompt carries the guide for the text it sends (#2797)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import pytest

from podcast_scraper.providers.common.token_budget import estimate_tokens
from podcast_scraper.summarization.bullet_rule import bullet_rule

pytestmark = pytest.mark.unit


def _cfg(ns: str) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            f"{ns}_summary_system_prompt": None,
            f"{ns}_summary_user_prompt": f"{ns}/summarization/bullets_json_v1",
        },
        summary_prompt_params={"bullet_min": 3, "max_words_per_bullet": 45},
    )


def _build(cls: Any, ns: str, text: str, count: Optional[int]) -> str:
    me = SimpleNamespace(
        cfg=_cfg(ns),
        _CONFIG_NS=ns,
        _PROMPT_NS=ns,
        _SUMMARY_PROMPT_NS=ns,
        summary_model="m",
        count_tokens=lambda t, model=None: count,
    )
    _, user, *_ = cls._build_summarization_prompts(me, text, None, None, 800, 100, None)
    return str(user)


def test_a_counting_provider_takes_the_guide_from_its_own_count() -> None:
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider

    user = _build(OpenAIProvider, "openai", "x" * 200_000, 2_000)
    assert bullet_rule(2_000) in user


def test_a_provider_with_no_count_takes_the_estimate() -> None:
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider

    text = "x" * 50_000
    user = _build(OpenAIProvider, "openai", text, None)
    assert bullet_rule(estimate_tokens(text)) in user
    assert bullet_rule(estimate_tokens(text)) != bullet_rule(2_000)
