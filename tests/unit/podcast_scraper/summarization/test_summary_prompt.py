"""The summary prompt: one spec, rendered the same into every summary prompt (#2818)."""

from __future__ import annotations

import pytest

from podcast_scraper.summarization.summary_prompt import (
    SUMMARY_FORMS,
    summary_prompts,
    summary_reply_tokens,
    summary_spec,
    summary_template_params,
)

pytestmark = pytest.mark.unit


def test_the_short_form_asks_for_three_sentences_in_todays_length() -> None:
    spec = summary_spec("short")
    assert "exactly 3 sentences in one paragraph" in spec and "at most 70 words" in spec
    assert "paragraphs" not in spec


def test_the_long_form_asks_for_paragraphs_in_order() -> None:
    spec = summary_spec("long")
    assert "4 to 5 paragraphs of 3 to 4 sentences each" in spec and "250 to 650 words" in spec
    assert "in the order it comes up" in spec
    assert "except recurring guests" in spec


@pytest.mark.parametrize("form", SUMMARY_FORMS)
def test_every_form_keeps_the_shared_rules(form: str) -> None:
    spec = summary_spec(form)
    for rule in (
        "exactly as the transcript uses them",
        "Use only what the transcript supports",
        "Leave out sponsorships, ads",
        "No lists, headings or bullet points",
        "No quotation marks",
    ):
        assert rule in spec


def test_an_unknown_form_is_refused() -> None:
    with pytest.raises(ValueError):
        summary_spec("medium")


@pytest.mark.parametrize("form", SUMMARY_FORMS)
def test_the_user_prompt_puts_the_transcript_first_and_carries_the_spec(form: str) -> None:
    system, user = summary_prompts(form, transcript="TRANSCRIPT-BODY", title="An episode")
    assert user.startswith("Transcript:\nTRANSCRIPT-BODY")
    assert summary_spec(form) in user
    assert "Episode title: An episode" in user
    assert "summary text only" in system


def test_no_title_leaves_no_title_line() -> None:
    _, user = summary_prompts("short", transcript="T", title=None)
    assert "Episode title" not in user


def test_the_summary_prompt_never_asks_for_bullets_or_json() -> None:
    for form in SUMMARY_FORMS:
        system, user = summary_prompts(form, transcript="T", title=None)
        for text in (system, user):
            assert "bullets" not in text.lower().replace("bullet points", "")
            assert '{"' not in text


def test_each_form_has_a_reply_budget_above_its_longest_reply() -> None:
    assert summary_reply_tokens("short") == 512
    assert summary_reply_tokens("long") == 1536
    with pytest.raises(ValueError):
        summary_reply_tokens("medium")


def test_the_bundle_params_carry_both_specs_for_the_measure() -> None:
    params = summary_template_params()
    assert params == {
        "summary_spec": summary_spec("short"),
        "summary_long_spec": summary_spec("long"),
    }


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


@pytest.mark.parametrize("provider", BUNDLE_PROVIDERS)
def test_every_bundled_prompt_asks_for_the_summary_by_the_shared_spec(provider: str) -> None:
    from podcast_scraper.prompts.store import render_prompt

    params = summary_template_params()
    user = render_prompt(
        f"{provider}/summarization/bundled_clean_summary_user_v1",
        transcript="T",
        title=None,
        **params,
    )
    system = render_prompt(f"{provider}/summarization/bundled_clean_summary_system_v1", **params)
    for line in summary_spec("short").splitlines() + summary_spec("long").splitlines():
        assert line in user
    assert '"summary_long"' in user
    for text in (system, user):
        assert (
            "paragraphs_min" not in text
            and "2-4 paragraphs" not in text
            and "4-6 paragraphs" not in text
        )


@pytest.mark.parametrize("form", SUMMARY_FORMS)
def test_the_prompt_itself_uses_no_quotation_marks(form: str) -> None:
    system, user = summary_prompts(form, transcript="T", title=None)
    assert '"' not in system + user
    assert "never use quotation marks" in system
