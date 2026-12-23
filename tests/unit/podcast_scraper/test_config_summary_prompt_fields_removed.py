"""The per-provider prose summary prompts and the custom ``summary_prompt`` are gone (#2818).

The episode summary's prose comes from one spec (``summarization/summary_prompt.py``); nothing
selects a summary prompt any more. A config that still sets a removed key fails with an error that
names it, rather than being ignored.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from podcast_scraper import cli
from podcast_scraper.config import Config
from podcast_scraper.prompts import store

pytestmark = pytest.mark.unit

_PROVIDERS = (
    "openai",
    "vllm",
    "qwen",
    "groq",
    "litellm",
    "gemini",
    "anthropic",
    "ollama",
    "deepseek",
    "grok",
    "mistral",
)
REMOVED_FIELDS = [
    f"{provider}_summary_{kind}_prompt" for provider in _PROVIDERS for kind in ("system", "user")
]
REMOVED_KEYS = [*REMOVED_FIELDS, "summary_prompt"]

#: Other uses of ``summarize``, not the episode's prose: these stay.
KEPT_FIELDS = [
    "board_summary_system_prompt",
    "board_summary_user_prompt",
    "storyline_summary_system_prompt",
    "storyline_summary_user_prompt",
    "summary_prompt_params",
]

REMOVED_TEMPLATES = [
    f"{provider}/summarization/{name}"
    for provider, names in {
        "openai": ("long_v1", "long_v1_substantive_focus_v1", "system_v1", "long_v2"),
        "gemini": ("long_v1", "system_v1", "long_v2"),
        "anthropic": ("long_v1", "system_v1", "long_v2"),
        "deepseek": ("long_v1", "system_v1", "long_v2"),
        "ollama": ("long_v1", "system_v1", "long_v2"),
        "grok": ("long_v1", "system_v1"),
        "mistral": ("long_v1", "system_v1"),
    }.items()
    for name in names
]


@pytest.mark.parametrize("key", REMOVED_KEYS)
def test_a_removed_key_is_not_a_config_field(key: str) -> None:
    assert key not in Config.model_fields


@pytest.mark.parametrize("key", KEPT_FIELDS)
def test_the_other_summary_use_cases_keep_their_fields(key: str) -> None:
    assert key in Config.model_fields


@pytest.mark.parametrize(
    "key",
    ["openai_summary_user_prompt", "gemini_summary_system_prompt", "ollama_summary_user_prompt"]
    + ["summary_prompt"],
)
def test_a_config_that_sets_a_removed_key_fails_naming_it(key: str) -> None:
    payload: Dict[str, Any] = {"rss": "https://example.com/feed.xml", key: "x"}
    with pytest.raises(ValidationError) as err:
        Config(**payload)
    assert key in str(err.value)


@pytest.mark.parametrize("key", ["vllm_summary_user_prompt", "summary_prompt"])
def test_a_config_file_that_sets_a_removed_key_is_refused_naming_it(key: str) -> None:
    parser = argparse.ArgumentParser()
    cli._add_common_arguments(parser)
    with patch("podcast_scraper.cli.config.load_config_file", return_value={key: "x"}):
        with pytest.raises(ValueError, match=f"Unknown config option.*{key}"):
            cli._load_and_merge_config(parser, "config.yaml", None)


def test_the_summary_prompt_flag_is_not_accepted() -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(["https://example.com/feed.xml", "--summary-prompt", "Summarize this"])


@pytest.mark.parametrize("name", REMOVED_TEMPLATES)
def test_a_deleted_prose_template_does_not_resolve(name: str) -> None:
    store.clear_cache()
    assert not store.template_exists(name)
    with pytest.raises(store.PromptNotFoundError):
        store.render_prompt(name)


@pytest.mark.parametrize(
    "name",
    [
        "openai/summarization/bullets_json_v1",
        "openai/summarization/system_bullets_v1",
        "deepseek/summarization/bullets_json_v1",
        "deepseek/summarization/system_bullets_v1",
        "shared/summarization/summary_v1",
    ],
)
def test_the_templates_the_providers_still_name_resolve(name: str) -> None:
    store.clear_cache()
    assert store.get_prompt_source(name)
