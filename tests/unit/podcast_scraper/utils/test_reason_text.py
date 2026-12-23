"""``cap_reason``: the shared cap every bounded error text goes through (audit D24)."""

from __future__ import annotations

import pytest

from podcast_scraper.utils.reason_text import cap_reason

pytestmark = pytest.mark.unit


def test_a_text_within_the_cap_is_unchanged() -> None:
    assert cap_reason("short", 10) == "short"


def test_a_long_path_loses_its_middle_and_the_words_after_it_stay() -> None:
    reason = "/a/" + "b" * 400 + "/episode.json is unreadable"
    capped = cap_reason(reason, 120)
    assert len(capped) <= 120
    assert capped.startswith("/a/")
    assert capped.endswith("/episode.json is unreadable")
    assert "…" in capped


def test_a_long_value_with_no_slash_loses_its_middle_not_the_reason() -> None:
    # jsonschema's shape, from Ingestion's D24 review: the value first, the reason last.
    reason = "'" + "v" * 1000 + "' is not of type 'object'"
    capped = cap_reason(reason, 300)
    assert len(capped) <= 300
    assert capped.startswith("'vvv")
    assert capped.endswith("' is not of type 'object'")


def test_many_short_words_keep_their_start_and_their_end() -> None:
    reason = "ERROR: " + "word " * 200 + "and then the disk was full"
    capped = cap_reason(reason, 120)
    assert len(capped) <= 120
    assert capped.startswith("ERROR: word")
    assert capped.endswith("and then the disk was full")
    assert "\u2026" in capped


def test_a_cap_too_small_for_an_elision_is_a_plain_cut() -> None:
    assert cap_reason("x" * 50, 1) == "x"


def test_each_cap_is_honoured() -> None:
    reason = "failed at /" + "/".join(["segment"] * 80) + " after 3 tries"
    for cap in (200, 300, 400, 500, 600):
        capped = cap_reason(reason, cap)
        assert len(capped) <= cap
        assert capped.endswith(" after 3 tries")
