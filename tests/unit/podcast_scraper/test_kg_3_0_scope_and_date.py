"""A podcast item's join scope and publish date read from a KG in either naming: KG 2.x's
``Episode`` node (``podcast_id``, ``publish_date``) or KG 3.0's ``ContentItem`` (``feed_id``,
``published_at``), so a reader that holds KG 3.0 asks the type's own declaration (RFC-139 §8)
instead of branching on the type (batch 4 item 70, step 2)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from podcast_scraper import content_types as ct
from podcast_scraper.enrichment.enrichers._loaders import publish_date

pytestmark = pytest.mark.unit

_DATE = "2026-01-02T00:00:00Z"


def _kg_2x(show: Optional[str], date: Optional[str] = _DATE) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    if show:
        props["podcast_id"] = show
    if date:
        props["publish_date"] = date
    return {
        "schema_version": "2.1",
        "episode_id": "e1",
        "nodes": [{"id": "episode:e1", "type": "Episode", "properties": props}],
    }


def _kg_3_0(show: Optional[str], date: Optional[str] = _DATE) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    if show:
        props["feed_id"] = show
    if date:
        props["published_at"] = date
    return {
        "schema_version": "3.0",
        "item_id": "e1",
        "content_type": "podcast_episode",
        "nodes": [{"id": "episode:e1", "type": "ContentItem", "properties": props}],
    }


@pytest.mark.parametrize("make", [_kg_2x, _kg_3_0], ids=["2.x", "3.0"])
def test_a_podcast_item_names_its_show_in_either_naming(make: Any) -> None:
    assert ct.join_scope(make("show-a")) == "show-a"
    assert ct.join_scope(make(None)) is None


def test_a_2x_episode_node_may_carry_feed_id_as_before() -> None:
    kg = _kg_2x(None)
    kg["nodes"][0]["properties"]["feed_id"] = "show-b"
    assert ct.join_scope(kg) == "show-b"


def test_the_first_item_node_decides_the_scope() -> None:
    kg = _kg_3_0("show-a")
    kg["nodes"].append({"id": "episode:e2", "type": "ContentItem", "properties": {"feed_id": "x"}})
    assert ct.join_scope(kg) == "show-a"


@pytest.mark.parametrize("make", [_kg_2x, _kg_3_0], ids=["2.x", "3.0"])
def test_the_publish_date_reads_in_either_naming(make: Any) -> None:
    assert publish_date(make("show-a")) == _DATE
    assert publish_date(make("show-a", None)) is None


def test_a_news_item_is_not_given_a_show() -> None:
    kg = {
        "schema_version": "3.0",
        "item_id": "item:news_article:1",
        "content_type": "news_article",
        "nodes": [{"id": "i", "type": "ContentItem", "properties": {"feed_id": "show-a"}}],
        "edges": [],
    }
    assert ct.join_scope(kg) is None
