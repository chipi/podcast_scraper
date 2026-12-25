"""The bullets summary's reply floor holds for every prompt namespace (batch 4 item 64, #193a).

The floor was keyed to the name ``openai/summarization/bullets_json_v1``. DeepSeek's namespace
names ``deepseek/summarization/bullets_json_v1``, which the prompt store resolves to the same
``prompts/shared/summarization/bullets_json_v1.j2``, so DeepSeek sent the same prompt with no
floor: its reply could be cut at the 650-token budget #193a raised for OpenAI.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.prompts import store
from podcast_scraper.providers.deepseek.deepseek_provider import DeepSeekProvider
from podcast_scraper.providers.openai.openai_provider import (
    _bullets_prompt_names,
    OpenAIProvider,
    SUMMARY_BULLETS_REPLY_TOKENS,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("cls", [OpenAIProvider, DeepSeekProvider], ids=["openai", "deepseek"])
def test_the_bullets_reply_gets_its_floor(cls: type) -> None:
    assert object.__new__(cls)._summary_reply_floor(None) == SUMMARY_BULLETS_REPLY_TOKENS


def test_both_namespaces_send_the_same_bullets_template() -> None:
    def template(ns: str) -> Path:
        _system, user = _bullets_prompt_names(ns)
        return Path(store._find_template(Path(user + ".j2"))[0])

    assert template("deepseek") == template("openai")
    assert template("openai").parts[-3:] == ("shared", "summarization", "bullets_json_v1.j2")
