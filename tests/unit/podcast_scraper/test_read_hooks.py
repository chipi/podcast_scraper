"""The server's read side reaches the speaker, ad and identity stages through read_hooks
(E04 S3), kept out of the registry corpus migrations reach."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pytest

from podcast_scraper import builtin_read_hooks, read_hooks
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.read_hooks import ReadHooks

pytestmark = pytest.mark.unit

_NONE = ReadHooks(name="builtin")


@pytest.fixture(autouse=True)
def _no_extensions() -> Iterator[None]:
    """The hooks each test patches in are the only owners; an installed extension answers first."""
    with use_extensions([]):
        yield


def test_without_any_stage_each_hook_answers_its_plain_default() -> None:
    with patch.object(builtin_read_hooks, "BUILTIN", _NONE):
        assert read_hooks.segment_speaker({"speaker": "SPEAKER_00"}) == (None, None)
        assert read_hooks.unidentified_label() == "Unidentified speaker"
        assert read_hooks.ad_reads([{"start": 0.0, "end": 1.0}]) == []
        assert read_hooks.looks_like_publisher("NPR") is False
        assert read_hooks.entity_id_map(Path("/c")) == {}
        assert read_hooks.gi_integrity(Path("/c")) is None
        assert read_hooks.topic_perspectives(
            Path("/c"), ["topic:ai"], keep_episode_ids=None, slug_by_episode={}
        ) == {"perspective_count": 0, "perspectives": []}
        assert read_hooks.group_borrows(Path("/c"), []) == ({}, {})
        assert read_hooks.served_id_map(Path("/c")) == {}


def test_without_the_built_in_an_extension_owns_the_hook() -> None:
    ext = Extension(name="x", read_hooks=ReadHooks(name="x", unidentified_label=lambda: "Voice"))
    with patch.object(builtin_read_hooks, "BUILTIN", _NONE), use_extensions([ext]):
        assert read_hooks.unidentified_label() == "Voice"


def test_without_an_insight_stage_a_topic_has_no_perspectives(tmp_path: Path) -> None:
    from podcast_scraper.server.relational_view import build_topic_perspectives

    with patch.object(builtin_read_hooks, "BUILTIN", _NONE):
        assert build_topic_perspectives(tmp_path, "topic:ai", viewer=Viewer.PUBLIC) is None


def test_without_the_stages_search_reads_kg_alone(tmp_path: Path) -> None:
    rows = [{"metadata": {"doc_type": "transcript", "episode_id": "e1"}}]
    with patch.object(builtin_read_hooks, "BUILTIN", _NONE):
        read_hooks.lift_transcript_hits(rows, tmp_path, {"e1": tmp_path / "e1.gi.json"})
        assert rows == [{"metadata": {"doc_type": "transcript", "episode_id": "e1"}}]
        assert list(read_hooks.graph_artifacts(tmp_path)) == []
        assert read_hooks.host_variants("Erica Barris", "Erika Barris") is False


def test_lift_transcript_hits_hands_the_owner_the_gi_view_only_when_asked(tmp_path: Path) -> None:
    seen: list[dict] = []

    def lift(rows, corpus_root, gi_paths, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(kwargs)

    owner = ReadHooks(name="owner", lift_transcript_hits=lift)

    def gi_for(_episode_id: str) -> None:
        return None

    with patch.object(builtin_read_hooks, "BUILTIN", owner):
        read_hooks.lift_transcript_hits([], tmp_path, {})
        read_hooks.lift_transcript_hits([], tmp_path, {}, gi_for=gi_for)
    assert "gi_for" not in seen[0]
    assert seen[1]["gi_for"] is gi_for


def _page(root: Path, topic_ids: list[str], **kwargs: object) -> dict[str, object]:
    """A stand-in owner's page: what it was asked, so a test can see each topic asked alone."""
    n = 0 if topic_ids == ["topic:none"] else len(topic_ids[0])
    groups = [
        {
            "person_id": "person:ann",
            "person_name": "Ann",
            "insight_count": n,
            "episode_count": 1,
            "insights": [],
        }
    ]
    return {"perspective_count": n, "perspectives": groups if n else [], "asked": topic_ids}


def test_topics_perspectives_each_answers_each_topic_as_it_alone_is_answered() -> None:
    """Without a batch owner each topic is asked alone; with one, the owner is asked once with
    every topic and its answer is returned as it is (database's review R10)."""
    asked: list[list[str]] = []

    def each(root: Path, topic_ids: list[str], **kwargs: Any) -> dict[str, dict[str, Any]]:
        asked.append(topic_ids)
        return {t: _page(root, [t], **kwargs) for t in topic_ids}

    kw: dict[str, Any] = {"keep_episode_ids": None, "slug_by_episode": {}, "speakers_limit": 3}
    topics = ["topic:ai", "topic:law", "topic:ai", "topic:none"]
    single = ReadHooks(name="x", topic_perspectives=_page)
    with patch.object(builtin_read_hooks, "BUILTIN", single):
        alone = {t: read_hooks.topic_perspectives(Path("/c"), [t], **kw) for t in topics}
        assert read_hooks.topics_perspectives_each(Path("/c"), topics, **kw) == alone
        assert list(alone) == ["topic:ai", "topic:law", "topic:none"]
    both = ReadHooks(name="x", topic_perspectives=_page, topics_perspectives_each=each)
    with patch.object(builtin_read_hooks, "BUILTIN", both):
        assert read_hooks.topics_perspectives_each(Path("/c"), topics, **kw) == alone
    assert asked == [topics]
    with patch.object(builtin_read_hooks, "BUILTIN", _NONE):
        assert read_hooks.topics_perspectives_each(Path("/c"), ["topic:ai"], **kw) == {
            "topic:ai": {"perspective_count": 0, "perspectives": []}
        }


def test_build_topics_perspectives_is_build_topic_perspectives_per_topic(tmp_path: Path) -> None:
    from podcast_scraper.server.relational_view import (
        build_topic_perspectives,
        build_topics_perspectives,
    )

    hooks = ReadHooks(name="x", topic_perspectives=_page)
    topics = ["topic:ai", "topic:none", "topic:law"]
    with patch.object(builtin_read_hooks, "BUILTIN", hooks):
        for mine in (None, {"slug-1"}):
            many = build_topics_perspectives(
                tmp_path, topics, mine_slugs=mine, speakers_limit=2, viewer=Viewer.PUBLIC
            )
            assert list(many) == topics
            for t in topics:
                assert many[t] == build_topic_perspectives(
                    tmp_path, t, mine_slugs=mine, speakers_limit=2, viewer=Viewer.PUBLIC
                )
            assert many["topic:none"] is None and many["topic:ai"] is not None
