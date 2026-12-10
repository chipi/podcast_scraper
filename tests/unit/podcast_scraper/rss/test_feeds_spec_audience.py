"""A show's audience on its feeds.spec entry (RFC-138 §2): ``public`` or ``review``, never merged
into the run's Config. Required on every write (the API and the editors); a spec read without one
is accepted for now (the operator's amendment to RFC-138 §8 Q8, 2026-12-10), the rows keeping
what they have."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from podcast_scraper.rss.feeds_spec import (
    append_normalized_feed_items,
    dump_feeds_spec_yaml,
    FeedsSpecDocument,
    load_feeds_spec_file,
    require_audience,
    RssFeedEntry,
)

_URL = "https://example.com/feed.xml"


def test_a_spec_entry_carries_public_or_review() -> None:
    doc = FeedsSpecDocument.model_validate(
        {"feeds": [{"url": _URL, "audience": "public"}, {"url": _URL + "?2", "audience": "review"}]}
    )
    assert [e.audience for e in doc.feeds] == ["public", "review"]


def test_a_spec_read_without_an_audience_is_accepted_for_now(tmp_path: Path) -> None:
    """Prod's unstamped spec keeps working after the deploy; the stamp is a tidy-up after it."""
    path = tmp_path / "feeds.spec.yaml"
    path.write_text(yaml.safe_dump({"feeds": [{"url": _URL}, _URL + "?2"]}), encoding="utf-8")
    assert [e.audience for e in load_feeds_spec_file(path).feeds] == [None, None]


def test_a_write_without_an_audience_is_refused() -> None:
    doc = FeedsSpecDocument.model_validate(
        {"feeds": [{"url": _URL, "audience": "public"}, _URL + "?2"]}
    )
    with pytest.raises(ValueError, match=r"audience.*\?2"):
        require_audience(doc)


def test_a_write_with_every_audience_passes() -> None:
    doc = FeedsSpecDocument.model_validate({"feeds": [{"url": _URL, "audience": "review"}]})
    assert require_audience(doc) is doc


def test_another_audience_is_refused() -> None:
    with pytest.raises(ValidationError):
        FeedsSpecDocument.model_validate({"feeds": [{"url": _URL, "audience": "private"}]})


def test_an_entry_outside_a_spec_needs_none() -> None:
    """A run over ``rss_urls`` or one ``--rss`` has no spec: its rows default to review."""
    assert RssFeedEntry(url=_URL).audience is None


def test_the_audience_is_not_a_config_override() -> None:
    entry = RssFeedEntry(url=_URL, audience="review", max_episodes=3)
    assert entry.override_update_dict() == {"max_episodes": 3}


def test_the_audience_survives_a_dump_and_a_reload(tmp_path: Path) -> None:
    doc = FeedsSpecDocument.model_validate({"feeds": [{"url": _URL, "audience": "public"}]})
    path = tmp_path / "feeds.spec.yaml"
    path.write_text(dump_feeds_spec_yaml(doc), encoding="utf-8")
    assert load_feeds_spec_file(path).feeds[0].audience == "public"


def test_normalising_feed_items_keeps_the_audience() -> None:
    bucket: list[dict] = []
    append_normalized_feed_items(bucket, [{"url": _URL, "audience": "review"}])
    assert bucket == [{"url": _URL, "audience": "review"}]
