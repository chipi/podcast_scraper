"""The GI explore reads (db.intents_explore): what each finds, its order, bounds and statements."""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any, Optional

import pytest
from sqlalchemy import exc as sa_exc, insert, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents_explore as explore
from podcast_scraper.db.cluster_seeds import write_seed
from podcast_scraper.db.schema import identity_clusters, insight_mentions
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _build,
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import (
    _insight,
    _named,
    _quote,
    _statements,
    _typed,
    T0,
)


def _gi(
    conn: Connection, source: int, n: str, path: str, **kw: Any  # noqa: F811
) -> tuple[int, int]:
    """A served item with GI whose metadata is at ``path``, and its document."""
    fields: dict[str, Any] = {
        "served": 1,
        "has_gi": True,
        "type_attrs": {"metadata_relative_path": f"{path}.metadata.json"},
        **kw,
    }
    item = _item(conn, source, n, **fields)
    return item, _document(conn, item)


def _shown(
    conn: Connection,  # noqa: F811
    item: int,
    doc: int,
    n: str,
    rank: int,
    speaker: Optional[int] = None,
    **kw: Any,
) -> int:
    """An insight explore shows: grounded, with one current quote, spoken by ``speaker``."""
    insight = _insight(conn, item, doc, n, rank, **kw)
    _quote(conn, item, doc, n, insight, 1, speaker_id=speaker)
    return insight


def _about(
    conn: Connection, insight: int, entity: int, item: int, kind: str = "ABOUT"  # noqa: F811
) -> None:
    conn.execute(
        insert(insight_mentions).values(
            insight_id=insight, entity_id=entity, kind=kind, item_id=item, rank=0
        )
    )


def _keys(rows: list[dict[str, Any]]) -> list[str]:
    return [r["insight"] for r in rows]


def test_explore_finds_the_shown_insights_of_served_gi_items_best_first_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    """Confidence descending with none last, ties in the files' scan order: the GI path part by
    part, bytewise (``a/b`` before ``a-b``, as ``Path`` sorts), then rank, then insight id."""
    source = _source(conn)
    ab, ab_doc = _gi(conn, source, "ab", "a/b", published_at=T0)
    dash, dash_doc = _gi(conn, source, "dash", "a-b", published_at=T0 + timedelta(days=2))
    late, late_doc = _gi(conn, source, "late", "z", published_at=T0 + timedelta(days=1))
    _shown(conn, dash, dash_doc, "dash-1", 1, grounding_confidence=0.5)
    _shown(conn, ab, ab_doc, "ab-2", 2, grounding_confidence=0.5)
    _shown(conn, ab, ab_doc, "ab-1", 1, grounding_confidence=0.5)
    _shown(conn, late, late_doc, "late-1", 1, grounding_confidence=0.9)
    _shown(conn, late, late_doc, "late-none", 2)
    # Not shown: hidden, dropped, ungrounded, unquoted; then items explore does not read.
    _shown(conn, ab, ab_doc, "hidden", 3, visible=False, grounding_confidence=1.0)
    _shown(conn, ab, ab_doc, "dropped", 4, routing_tag="drop", grounding_confidence=1.0)
    _shown(conn, ab, ab_doc, "ungrounded", 5, grounded=False, grounding_confidence=1.0)
    _insight(conn, ab, ab_doc, "unquoted", 6, grounding_confidence=1.0)
    unserved, unserved_doc = _gi(conn, source, "unserved", "u", served=0)
    no_gi, no_gi_doc = _gi(conn, source, "no-gi", "n", has_gi=False)
    other, other_doc = _gi(conn, source, "other", "o", content_type="video")
    for item, doc in ((unserved, unserved_doc), (no_gi, no_gi_doc), (other, other_doc)):
        _shown(conn, item, doc, f"x-{item}", 1, grounding_confidence=1.0)
    with _statements(conn) as seen:
        rows = explore.explore_insight_keys(conn, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert _keys(rows) == [
        "insight:late-1",
        "insight:ab-1",
        "insight:ab-2",
        "insight:dash-1",
        "insight:late-none",
    ]
    assert rows[0] == {"item_id": late, "insight": "insight:late-1"}
    by_time = explore.explore_insight_keys(conn, order="time", limit=3, viewer=Viewer.ADMIN)
    assert _keys(by_time) == ["insight:dash-1", "insight:late-1", "insight:late-none"]
    conn.rollback()


def test_explore_orders_an_undated_item_last_by_time(conn: Connection) -> None:  # noqa: F811
    source = _source(conn)
    undated, undated_doc = _gi(conn, source, "undated", "a")
    dated, dated_doc = _gi(conn, source, "dated", "b", published_at=T0)
    _shown(conn, undated, undated_doc, "undated", 1)
    _shown(conn, dated, dated_doc, "dated", 1)
    assert _keys(explore.explore_insight_keys(conn, order="time", viewer=Viewer.ADMIN)) == [
        "insight:dated",
        "insight:undated",
    ]
    conn.rollback()


def test_explore_topic_is_an_about_topics_written_label_or_the_insight_text(
    conn: Connection,  # noqa: F811
) -> None:
    """Case-insensitive and stripped; the written label, not a published display name; ABOUT
    only, a topic only; blank is no filter."""
    source = _source(conn)
    item, doc = _gi(conn, source, "1", "a")
    climate = _typed(conn, "topic:climate-policy", "topic", "Climate Policy")
    renamed = _typed(conn, "topic:weather", "topic", "Weather")
    person = _typed(conn, "person:climate-kid", "person", "Climate Kid")
    conn.execute(
        insert(identity_clusters),
        [_named(_build(conn, "published"), renamed, "Climate Weather", {"rule": "x"}, "topic")],
    )
    about = _shown(conn, item, doc, "about", 1)
    _about(conn, about, climate, item)
    mentioned = _shown(conn, item, doc, "mentioned", 2)
    _about(conn, mentioned, climate, item, kind="MENTIONS_ORG")
    shown_name = _shown(conn, item, doc, "shown-name", 3)
    _about(conn, shown_name, renamed, item)
    of_person = _shown(conn, item, doc, "of-person", 4)
    _about(conn, of_person, person, item)
    _shown(conn, item, doc, "text", 5, text="On CLIMATE and markets")
    _shown(conn, item, doc, "neither", 6)
    found = explore.explore_insight_keys(conn, topic_substring="  cLiMaTe ", viewer=Viewer.ADMIN)
    assert sorted(_keys(found)) == ["insight:about", "insight:text"]
    assert len(explore.explore_insight_keys(conn, topic_substring="   ", viewer=Viewer.ADMIN)) == 6
    assert (
        explore.explore_insight_keys(conn, topic_substring="nothing-like-it", viewer=Viewer.ADMIN)
        == []
    )
    conn.rollback()


def test_explore_speaker_is_the_canonicals_id_or_shown_name_with_raw_labels_withheld(
    conn: Connection,  # noqa: F811
) -> None:
    """The quote speaker's canonical: its written id unless a raw voice's, its shown name unless
    blank or a raw label; never an alias's own spelling. ``speaker_ids`` match that id exactly."""
    source = _source(conn)
    item, doc = _gi(conn, source, "1", "a")
    tom = _typed(conn, "person:tom-holland", "person", "Tom Holland")
    alias = _typed(conn, "person:th-alias", "person", "Mr Tee", canonical_id=tom)
    voice = _typed(conn, "person:speaker-3", "person", "SPEAKER_03")
    named_voice = _typed(conn, "person:speaker-ann-lee", "person", "Ann Lee")
    guest = _typed(conn, "person:unknown-guest-2", "person", "Ruth")
    blank = _typed(conn, "person:quiet", "person", "  ")
    shown_as = _typed(conn, "person:chip", "person", "chip")
    conn.execute(
        insert(identity_clusters),
        [_named(_build(conn, "published"), shown_as, "Chip Huyen", {"rule": "publisher"})],
    )
    _shown(conn, item, doc, "by-alias", 1, speaker=alias)
    _shown(conn, item, doc, "by-voice", 2, speaker=voice)
    _shown(conn, item, doc, "by-named-voice", 3, speaker=named_voice)
    _shown(conn, item, doc, "by-guest", 4, speaker=guest)
    _shown(conn, item, doc, "by-blank", 5, speaker=blank)
    _shown(conn, item, doc, "by-chip", 6, speaker=shown_as)
    _shown(conn, item, doc, "unspoken", 7)

    def by(**kw: Any) -> list[str]:
        return sorted(_keys(explore.explore_insight_keys(conn, **kw, viewer=Viewer.ADMIN)))

    assert by(speaker_substring=" HOLLAND ") == ["insight:by-alias"]
    assert by(speaker_substring="tom-holland") == ["insight:by-alias"]
    assert by(speaker_substring="mr tee") == []
    assert by(speaker_substring="th-alias") == []
    assert by(speaker_substring="speaker") == ["insight:by-named-voice"]
    assert by(speaker_substring="ann lee") == ["insight:by-named-voice"]
    assert by(speaker_substring="unknown-guest") == []
    assert by(speaker_substring="ruth") == ["insight:by-guest"]
    assert by(speaker_substring="quiet") == ["insight:by-blank"]
    assert by(speaker_substring="huyen") == ["insight:by-chip"]
    assert by(speaker_ids=["person:tom-holland", "person:th-alias"]) == ["insight:by-alias"]
    assert by(speaker_ids=["person:speaker-3"]) == []
    assert by(speaker_ids=[]) == []
    assert by(speaker_ids=["person:chip"], speaker_substring="holland") == []
    assert len(by(speaker_substring=" ")) == 7
    conn.rollback()


def test_explore_speaker_counts_only_a_current_quote(conn: Connection) -> None:  # noqa: F811
    """A quote of a superseded document names no speaker, though the insight stays shown by its
    current quote."""
    source = _source(conn)
    item, doc = _gi(conn, source, "1", "a")
    newer = _document(conn, item, version=2, supersedes_id=doc)
    ada = _typed(conn, "person:ada", "person", "Ada")
    insight = _insight(conn, item, newer, "i", 1)
    _quote(conn, item, newer, "now", insight, 1)
    _quote(conn, item, doc, "then", insight, 2, speaker_id=ada)
    assert _keys(explore.explore_insight_keys(conn, viewer=Viewer.ADMIN)) == ["insight:i"]
    assert explore.explore_insight_keys(conn, speaker_substring="ada", viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_explore_min_confidence_above_zero_keeps_those_that_reach_it(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    item, doc = _gi(conn, source, "1", "a")
    _shown(conn, item, doc, "high", 1, grounding_confidence=0.8)
    _shown(conn, item, doc, "edge", 2, grounding_confidence=0.5)
    _shown(conn, item, doc, "low", 3, grounding_confidence=0.2)
    _shown(conn, item, doc, "none", 4)
    assert _keys(explore.explore_insight_keys(conn, min_confidence=0.5, viewer=Viewer.ADMIN)) == [
        "insight:high",
        "insight:edge",
    ]
    for unbounded in (None, 0, -1.0):
        assert (
            len(explore.explore_insight_keys(conn, min_confidence=unbounded, viewer=Viewer.ADMIN))
            == 4
        )
    conn.rollback()


@pytest.mark.parametrize("stored", [0.9, 0.95])
def test_explore_min_confidence_keeps_a_value_stored_exactly_at_it(
    conn: Connection, stored: float  # noqa: F811
) -> None:
    """The column is REAL: a stored 0.9 is float4's 0.899999976, below the float8 0.9 a caller
    passes, so an uncast threshold dropped the insight that sits exactly on it (batch 4 A43)."""
    source = _source(conn)
    item, doc = _gi(conn, source, "1", "a")
    _shown(conn, item, doc, "on", 1, grounding_confidence=stored)
    _shown(conn, item, doc, "below", 2, grounding_confidence=stored - 0.01)
    assert _keys(
        explore.explore_insight_keys(conn, min_confidence=stored, viewer=Viewer.ADMIN)
    ) == ["insight:on"]
    conn.rollback()


@pytest.mark.parametrize("limit", [0, -1, 501])
def test_explore_and_the_leaderboard_refuse_a_limit_outside_1_to_500(
    conn: Connection, limit: int  # noqa: F811
) -> None:
    with _statements(conn) as seen:
        with pytest.raises(ValueError, match=r"1\.\.500"):
            explore.explore_insight_keys(conn, limit=limit, viewer=Viewer.ADMIN)
        with pytest.raises(ValueError, match=r"1\.\.500"):
            explore.topic_insight_leaderboard(
                conn, {"podcast_episode"}, limit=limit, viewer=Viewer.ADMIN
            )
        with pytest.raises(ValueError, match="order"):
            explore.explore_insight_keys(conn, order="salience", viewer=Viewer.ADMIN)
    assert seen == []


def test_the_leaderboard_counts_each_insight_once_per_written_label_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    """By insight count, then ``lower(label)`` bytewise (``(`` before letters), then label; an
    insight ABOUT no topic (or only a blank one) under ``(untagged)``; ``topic_count`` before the
    limit; ``item_count`` every served GI item of the types, with a shown insight or not."""
    source = _source(conn)
    one, one_doc = _gi(conn, source, "1", "a")
    two, two_doc = _gi(conn, source, "2", "b")
    _gi(conn, source, "empty", "c")
    _gi(conn, source, "article", "d", content_type="news_article")
    ai = _typed(conn, "topic:ai", "topic", "AI")
    lower_ai = _typed(conn, "topic:ai-2", "topic", "ai")
    bio = _typed(conn, "topic:bio", "topic", "Bio")
    blank = _typed(conn, "topic:blank", "topic", "")
    a = _shown(conn, one, one_doc, "a", 1)
    _about(conn, a, ai, one)
    _about(conn, a, bio, one)
    b = _shown(conn, two, two_doc, "b", 1)
    _about(conn, b, ai, two)
    c = _shown(conn, two, two_doc, "c", 2)
    _about(conn, c, lower_ai, two)
    d = _shown(conn, two, two_doc, "d", 3)
    _about(conn, d, blank, two)
    _shown(conn, two, two_doc, "e", 4)
    hidden = _shown(conn, two, two_doc, "hidden", 5, visible=False)
    _about(conn, hidden, bio, two)
    with _statements(conn) as seen:
        board = explore.topic_insight_leaderboard(
            conn, {"podcast_episode"}, limit=3, viewer=Viewer.ADMIN
        )
    assert len(seen) == 1
    assert board == {
        "topics": [
            {"label": explore.UNTAGGED, "insight_count": 2, "item_count": 1},
            {"label": "AI", "insight_count": 2, "item_count": 2},
            {"label": "ai", "insight_count": 1, "item_count": 1},
        ],
        "topic_count": 4,
        "insight_count": 5,
        "item_count": 3,
    }
    both = explore.topic_insight_leaderboard(
        conn, {"podcast_episode", "news_article"}, viewer=Viewer.ADMIN
    )
    assert both["item_count"] == 4 and both["topic_count"] == 4
    conn.rollback()


def test_the_leaderboard_and_the_count_of_no_items_run_nothing(
    conn: Connection,  # noqa: F811
) -> None:
    with _statements(conn) as seen:
        assert explore.topic_insight_leaderboard(conn, set(), viewer=Viewer.ADMIN) == {
            "topics": [],
            "topic_count": 0,
            "insight_count": 0,
            "item_count": 0,
        }
        assert explore.served_gi_count(conn, set(), viewer=Viewer.ADMIN) == 0
    assert seen == []
    assert explore.topic_insight_leaderboard(conn, {"podcast_episode"}, viewer=Viewer.ADMIN) == {
        "topics": [],
        "topic_count": 0,
        "insight_count": 0,
        "item_count": 0,
    }


def test_served_gi_count_counts_the_served_items_with_gi_of_the_types(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    _gi(conn, source, "1", "a")
    _gi(conn, source, "2", "b", content_type="news_article")
    _gi(conn, source, "unserved", "c", served=0)
    _gi(conn, source, "no-gi", "d", has_gi=False)
    with _statements(conn) as seen:
        assert (
            explore.served_gi_count(conn, {"podcast_episode", "news_article"}, viewer=Viewer.ADMIN)
            == 2
        )
    assert len(seen) == 1
    assert explore.served_gi_count(conn, {"news_article"}, viewer=Viewer.ADMIN) == 1
    conn.rollback()


def test_the_pending_registry_seed_is_the_oldest_pending_read_by_a_select_only_role(
    conn: Connection,  # noqa: F811
) -> None:
    """Prod reads it as ``corpus_ro``: a role here with that role's rights on the table (USAGE on
    ``corpus``, SELECT only) reads it, and cannot write it. A withdrawn seed is not pending; ties
    on ``written_at`` go by ``seed_id``."""
    assert explore.pending_registry_seed(conn) is None
    for seed in ("s-3", "s-2", "s-1", "s-0"):
        assert write_seed(conn, seed, {"next_id": 1})
    conn.execute(
        text(
            "UPDATE corpus.cluster_registry_seeds SET written_at = :t"
            " WHERE seed_id IN ('s-1', 's-2', 's-3')"
        ),
        {"t": T0},
    )
    conn.execute(
        text("UPDATE corpus.cluster_registry_seeds SET withdrawn_at = now() WHERE seed_id = 's-1'")
    )
    role = f"corpus_ro_probe_{uuid.uuid4().hex[:10]}"
    conn.execute(text(f"CREATE ROLE {role} NOLOGIN"))
    conn.execute(text(f"GRANT USAGE ON SCHEMA corpus TO {role}"))
    conn.execute(text(f"GRANT SELECT ON corpus.cluster_registry_seeds TO {role}"))
    conn.execute(text(f"SET LOCAL ROLE {role}"))
    with _statements(conn) as seen:
        assert explore.pending_registry_seed(conn) == "s-2"
    assert len(seen) == 1
    with pytest.raises(sa_exc.ProgrammingError, match="permission denied"):
        with conn.begin_nested():
            conn.execute(text("DELETE FROM corpus.cluster_registry_seeds"))
    conn.rollback()
