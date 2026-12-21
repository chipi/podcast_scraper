"""A summary reply keeps its words: page furniture goes only as whole bullets, after parsing.

2026-12-07, prod item 886 (``Buzzsprout-20227990``): the model's reply, stored in Langfuse
``podcast-prod`` (trace ``169073ee30c30343a915327e71cec5a2``), held 8 whole bullets. The pipeline
ran ``sanitize_summary`` on the raw JSON before parsing it, and its ``\\bTranscript\\b[^.]*\\.?``
deleted from each "transcript" to the next period, inside the bullet strings: the JSON still
parsed, and bullets 0-2 were stored as "A fabricated", "The rapid spread of the fake" and "The"
(batch 3 item 9, finding 3). The operator's decision (2026-12-10): the sanitiser moves after
parsing and drops only bullets that are page furniture as a whole.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.preprocessing.core import drop_furniture_bullets
from podcast_scraper.workflow.metadata_generation import parse_summary_reply

pytestmark = pytest.mark.unit

_REPLY = (
    Path(__file__).resolve().parents[3]
    / "fixtures"
    / "summary"
    / "vllm_reply_mentions_transcript.txt"
).read_text(encoding="utf-8")


def test_prod_reply_keeps_its_eight_whole_bullets() -> None:
    result = parse_summary_reply(_REPLY, provider=None)

    assert result.success and result.schema is not None
    bullets = result.schema.bullets
    assert [len(b) for b in bullets] == [256, 279, 270, 274, 219, 271, 232, 265]
    assert bullets[0].startswith("A fabricated transcript purporting to show a conversation")
    assert bullets[2].startswith("The transcript’s core narrative")


def test_a_bullet_that_mentions_furniture_words_survives() -> None:
    reply = (
        '{"title": "T", "bullets": ['
        '"The leaked transcript was read on air.", '
        '"Her newsletter broke the story before the paper did.", '
        '"Read more widely, he argued, and advertisement loses its grip."]}'
    )

    result = parse_summary_reply(reply, provider=None)

    assert result.schema is not None
    assert result.schema.bullets == [
        "The leaked transcript was read on air.",
        "Her newsletter broke the story before the paper did.",
        "Read more widely, he argued, and advertisement loses its grip.",
    ]


def test_a_bullet_that_is_only_furniture_is_dropped() -> None:
    reply = (
        '{"title": "T", "bullets": ['
        '"A real point about the episode.", "Continue Reading", "Advertisement", '
        '"Read more about this topic.", "Subscribe to our newsletter.", "Transcript:"]}'
    )

    result = parse_summary_reply(reply, provider=None)

    assert result.schema is not None
    assert result.schema.bullets == ["A real point about the episode."]


def test_a_reply_of_only_furniture_fails_so_the_episode_rerolls() -> None:
    assert drop_furniture_bullets(["Continue Reading", "Advertisement"]) == []

    result = parse_summary_reply('{"title": "T", "bullets": ["Read more", "Newsletter"]}', None)

    assert not result.success
    assert result.error == "every bullet is page furniture"
