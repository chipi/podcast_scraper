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


def test_text_with_no_path_is_cut_at_the_end() -> None:
    assert cap_reason("x" * 50, 20) == "x" * 20


def test_each_cap_is_honoured() -> None:
    reason = "failed at /" + "/".join(["segment"] * 80) + " after 3 tries"
    for cap in (200, 300, 400, 500, 600):
        capped = cap_reason(reason, cap)
        assert len(capped) <= cap
        assert capped.endswith(" after 3 tries")
