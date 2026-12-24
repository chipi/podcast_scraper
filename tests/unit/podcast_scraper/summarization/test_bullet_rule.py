"""The bullet-count rule: one guide by length, the same in every bullets prompt (#2797)."""

from __future__ import annotations

from importlib import resources
from typing import Optional

import pytest

from podcast_scraper.prompts.store import render_prompt
from podcast_scraper.providers.common.token_budget import estimate_tokens
from podcast_scraper.summarization.bullet_rule import (
    bullet_guide,
    bullet_rule,
    bullet_template_params,
    transcript_tokens,
)

pytestmark = pytest.mark.unit

# The sentence the evaluation measured as #2797's option D, with the staged prompt's second line.
MEASURED = (
    "- Add one bullet per meaningful theme or beat. As a guide, aim for about {n} bullets for an "
    "episode of this length; use more or fewer if the episode's themes call for it;\n"
    "  fewer only if the content is genuinely sparse—do not pad weak points."
)

BUNDLE_PROVIDERS = (
    "shared",
    "anthropic",
    "deepseek",
    "gemini",
    "grok",
    "mistral",
    "ollama",
    "openai",
)


@pytest.mark.parametrize(
    "tokens, n",
    [(0, 4), (2_999, 4), (3_000, 6), (24_999, 6), (25_000, 8), (200_000, 8)],
)
def test_the_guide_follows_the_measured_bands(tokens: int, n: int) -> None:
    assert bullet_guide(tokens) == n


@pytest.mark.parametrize("tokens, n", [(1_000, 4), (10_000, 6), (40_000, 8)])
def test_the_rule_is_the_measured_sentence(tokens: int, n: int) -> None:
    assert bullet_rule(tokens) == MEASURED.format(n=n)
    assert bullet_template_params(tokens) == {"bullet_rule": MEASURED.format(n=n)}


class _Counts:
    def __init__(self, n: Optional[int]) -> None:
        self.n = n
        self.asked: list = []

    def count_tokens(self, text: str, model: Optional[str] = None) -> Optional[int]:
        self.asked.append((text, model))
        return self.n


def test_the_count_is_the_providers_own_when_it_has_one() -> None:
    provider = _Counts(2_000)
    assert transcript_tokens(provider, "x" * 30_000, model="m") == 2_000
    assert provider.asked == [("x" * 30_000, "m")]


def test_a_provider_with_no_count_falls_back_to_the_estimate() -> None:
    text = "x" * 30_000
    assert transcript_tokens(_Counts(None), text) == estimate_tokens(text)
    assert transcript_tokens(object(), text) == estimate_tokens(text)


def _staged(tokens: int) -> str:
    return render_prompt(
        "openai/summarization/bullets_json_v1",
        transcript="T",
        title="",
        bullet_min=3,
        max_words_per_bullet=45,
        **bullet_template_params(tokens),
    )


def _bundled(provider: str, tokens: int) -> str:
    from podcast_scraper.summarization.summary_prompt import summary_template_params

    return render_prompt(
        f"{provider}/summarization/bundled_clean_summary_user_v1",
        transcript="T",
        title=None,
        **summary_template_params(),
        **bullet_template_params(tokens),
    )


@pytest.mark.parametrize("tokens, n", [(1_000, 4), (10_000, 6), (40_000, 8)])
def test_the_staged_prompt_carries_the_rule_once_and_no_fixed_count(tokens: int, n: int) -> None:
    user = _staged(tokens)
    assert user.count(MEASURED.format(n=n)) == 1
    assert "Aim for 6" not in user


@pytest.mark.parametrize("provider", BUNDLE_PROVIDERS)
@pytest.mark.parametrize("tokens, n", [(1_000, 4), (10_000, 6), (40_000, 8)])
def test_every_bundled_prompt_carries_the_same_rule(provider: str, tokens: int, n: int) -> None:
    user = _bundled(provider, tokens)
    assert user.count(MEASURED.format(n=n)) == 1
    assert "Aim for 6" not in user and "6-8" not in user


def test_the_provider_list_is_the_bundled_templates_on_disk() -> None:
    """The rule test above covers only the providers it names: a bundled template missing from
    that list would carry an unchecked rule, and a listed name with no template renders shared's."""
    prompts = resources.files("podcast_scraper.prompts")
    on_disk = {
        child.name
        for child in prompts.iterdir()
        if child.joinpath("summarization", "bundled_clean_summary_user_v1.j2").is_file()
    }
    assert set(BUNDLE_PROVIDERS) == on_disk


def test_the_staged_prompt_is_todays_with_only_the_count_sentence_replaced() -> None:
    """The measured D arm cut today's count sentence and kept the rest byte for byte."""
    source = render_prompt("shared/summarization/bullets_json_v1", **bullet_template_params(10_000))
    assert source.count("\n- Add one bullet per meaningful theme or beat.") == 1
    before, after = source.split(MEASURED.format(n=6))
    assert before.endswith("fewer is acceptable only for very short or sparse content.\n")
    assert after.startswith("\n\n- Write each bullet as a single, complete sentence;")


def test_the_rule_renders_through_the_store_at_call_time() -> None:
    """A test that patches the store's ``render_prompt`` patches the rule too, and only while the
    patch lasts: the rule does not keep a copy bound at its first import, which made the providers'
    summarize tests pass or fail by which test imported the rule first."""
    from unittest.mock import patch

    with patch("podcast_scraper.prompts.store.render_prompt", return_value=" patched ") as mock:
        assert bullet_rule(100) == "patched"
    mock.assert_called_once_with("shared/summarization/bullet_rule_v1", n=4)
    assert bullet_rule(100) == MEASURED.format(n=4)
