"""Canonical insights in the groupings publish (plan row 27, CRFC-007 §3.4): the ``canonical``
payload's checks, counts, carry-over, emptied-kind refusal, id history and retention."""

from __future__ import annotations

import warnings
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import insert, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SAWarning

from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_groupings import (
    CANONICAL,
    CanonicalConflict,
    EmptiedKind,
    Groupings,
    INSIGHT_CLUSTERS,
    publish_groupings,
)
from podcast_scraper.db.schema import insight_attribution
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import (
    _insight,
    _quote,
    _statements,
    _typed,
    T0,
)

C1 = "019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c11"
C2 = "019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c22"
C3 = "019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c33"
C4 = "019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c44"


def _rows(conn: Connection, sql: str) -> list[tuple[Any, ...]]:  # noqa: F811
    return [tuple(r) for r in conn.execute(text(sql)).all()]


def _served(conn: Connection, item: int, doc: int, n: str, **kw: Any) -> int:  # noqa: F811
    insight = _insight(conn, item, doc, n, 0, **kw)
    _quote(conn, item, doc, n, insight, 1)
    return insight


def _corpus(conn: Connection) -> dict[str, int]:  # noqa: F811
    """Three served items over two sources, one unserved; served insights a, b, c (one per item,
    a and c attributed to two people), a ungrounded one and one on the unserved item."""
    one, two = _source(conn, "source:a"), _source(conn, "source:b")
    items = [
        _item(conn, one, "1", served=1, published_at=T0),
        _item(conn, one, "2", served=1, published_at=T0 + timedelta(days=3)),
        _item(conn, two, "3", served=1, published_at=T0 + timedelta(days=1)),
        _item(conn, two, "4", served=0, published_at=T0),
    ]
    docs = [_document(conn, item) for item in items]
    ids = {
        "a": _served(conn, items[0], docs[0], "a"),
        "b": _served(conn, items[1], docs[1], "b"),
        "c": _served(conn, items[2], docs[2], "c"),
        "d": _served(conn, items[0], docs[0], "d"),
        "ungrounded": _served(conn, items[1], docs[1], "ungrounded", grounded=False),
        "hidden": _served(conn, items[3], docs[3], "hidden"),
    }
    for n, person in (("a", "person:p1"), ("c", "person:p2")):
        p = _typed(conn, person, "person", person)
        conn.execute(
            insert(insight_attribution).values(
                insight_id=ids[n], person_id=p, item_id=items[{"a": 0, "c": 2}[n]]
            )
        )
    return ids


def _canonical(cid: str, rep: str, *members: str, **kw: Any) -> dict[str, Any]:
    return {
        "id": cid,
        "insight_type": "claim",
        "representative": f"insight:{rep}",
        "members": [{"insight": f"insight:{m}", "similarity": 0.9} for m in members],
        **kw,
    }


def _doc(*canonicals: dict[str, Any], history: Any = ()) -> dict[str, Any]:
    return {"canonicals": list(canonicals), "history": list(history)}


def _published(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return _rows(
        conn,
        "SELECT n.natural_id::text, r.natural_id, c.insight_type, c.member_count, c.item_count,"
        " c.speaker_count, c.publisher_count, c.first_published_at, c.last_published_at"
        " FROM corpus.canonical_insights c JOIN corpus.cluster_builds b USING (build_id)"
        " JOIN corpus.canonical_insight_ids n USING (canonical_insight_id)"
        " JOIN corpus.insights r ON r.insight_id = c.representative_insight_id"
        " WHERE b.state = 'published' ORDER BY 1",
    )


def _members(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return _rows(
        conn,
        "SELECT n.natural_id::text, i.natural_id FROM corpus.canonical_insight_members m"
        " JOIN corpus.cluster_builds b USING (build_id)"
        " JOIN corpus.canonical_insight_ids n USING (canonical_insight_id)"
        " JOIN corpus.insights i USING (insight_id) WHERE b.state = 'published' ORDER BY 1, 2",
    )


def test_a_canonical_keeps_its_served_members_and_counts_them_in_sql(
    conn: Connection,  # noqa: F811
) -> None:
    """Unserved members (ungrounded, on an unserved item, with no row) are left out and counted;
    the counts are over the kept members, not the payload's."""
    _corpus(conn)
    payload = _doc(
        _canonical(C1, "a", "a", "b", "c", "ungrounded", "hidden", "nowhere", member_count=99)
    )
    written = publish_groupings(conn, Groupings(payloads={CANONICAL: payload}))
    assert written.build_id is not None
    assert (written.groups["canonical"], written.canonical_members) == (1, 3)
    assert _published(conn) == [(C1, "insight:a", "claim", 3, 3, 2, 2, T0, T0 + timedelta(days=3))]
    assert _members(conn) == [(C1, "insight:a"), (C1, "insight:b"), (C1, "insight:c")]
    assert (
        CANONICAL,
        "3 members are not served insights, e.g. insight:ungrounded",
    ) in written.refused
    conn.rollback()


def test_a_canonical_with_one_kept_member_or_an_unkept_representative_is_refused(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    payload = _doc(
        _canonical(C1, "a", "a", "hidden"),
        _canonical(C2, "ungrounded", "b", "c", "ungrounded"),
        {"id": "not-a-uuid", "members": []},
    )
    written = publish_groupings(conn, Groupings(payloads={CANONICAL: payload}))
    assert [r[0] for r in _published(conn)] == []
    refused = dict(written.refused)
    assert refused[CANONICAL]  # every reason is under the one key; read them all
    reasons = [why for rel, why in written.refused if rel == CANONICAL]
    assert any(why.startswith("a canonical has no UUID id") for why in reasons)
    assert f"1 canonicals keep fewer than 2 members, e.g. {C1}" in reasons
    assert f"1 canonicals' representative is not a kept member, e.g. {C2}" in reasons
    conn.rollback()


def test_an_insight_in_two_canonicals_refuses_the_document_whole(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    payload = _doc(_canonical(C1, "a", "a", "b"), _canonical(C2, "c", "c", "a"))
    with pytest.raises(CanonicalConflict, match="insight:a is in canonicals"):
        publish_groupings(conn, Groupings(payloads={CANONICAL: payload}))
    conn.rollback()


def test_an_enveloped_canonical_document_is_read_and_its_scalars_kept(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    envelope = {
        "enricher_id": "canonical_insights",
        "status": "ok",
        "data": {**_doc(_canonical(C1, "a", "a", "b")), "model": "m-1"},
    }
    publish_groupings(conn, Groupings(payloads={CANONICAL: envelope}))
    assert [r[0] for r in _published(conn)] == [C1]
    stats = _rows(
        conn,
        "SELECT stats->'canonical'->>'model', stats->'canonical'->'envelope'->>'status',"
        " inputs ? 'canonical' FROM corpus.cluster_builds WHERE state = 'published'",
    )
    assert stats == [("m-1", "ok", True)]
    conn.rollback()


def test_a_payload_without_canonicals_carries_the_published_ones_over(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    history = [{"old_id": C3, "new_id": C1, "kind": "merge"}]
    publish_groupings(
        conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b"), history=history)})
    )
    before = (_published(conn), _members(conn))
    written = publish_groupings(
        conn, Groupings(payloads={INSIGHT_CLUSTERS: {"clusters": []}}), carry_over=True
    )
    assert (written.carried["canonical"], written.carried["canonical_members"]) == (1, 2)
    assert written.carried["canonical_history"] == 1
    assert (_published(conn), _members(conn)) == before
    assert _rows(
        conn,
        "SELECT h.old_id::text, h.new_id::text, h.kind FROM corpus.canonical_insight_id_history h"
        " JOIN corpus.cluster_builds b USING (build_id) WHERE b.state = 'published'",
    ) == [(C3, C1, "merge")]
    conn.rollback()


def test_an_empty_canonical_document_over_published_canonicals_is_refused(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    publish_groupings(conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b"))}))
    empty = Groupings(payloads={CANONICAL: _doc()})
    with conn.begin_nested():
        with pytest.raises(EmptiedKind, match="canonical holds no canonical group"):
            publish_groupings(conn, empty, carry_over=True)
    assert [r[0] for r in _published(conn)] == [C1]
    publish_groupings(conn, empty, carry_over=True, allow_empty_kinds=frozenset({"canonical"}))
    assert _published(conn) == []
    conn.rollback()


def test_the_id_history_accumulates_across_builds_and_a_bad_line_is_refused(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    first = [{"old_id": C3, "new_id": C1, "kind": "merge"}]
    publish_groupings(
        conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b"), history=first)})
    )
    second = [
        {"old_id": C1, "new_id": C2, "kind": "split"},
        {"old_id": C1, "new_id": C4, "kind": "split"},
        {"old_id": C1, "new_id": C2, "kind": "renamed"},
        {"old_id": "x", "new_id": C2, "kind": "merge"},
    ]
    written = publish_groupings(
        conn,
        Groupings(
            payloads={
                CANONICAL: _doc(
                    _canonical(C2, "a", "a", "b"), _canonical(C4, "c", "c", "d"), history=second
                )
            }
        ),
    )
    assert written.canonical_history == 3
    assert (
        CANONICAL,
        "2 history lines name no old and new UUID or no merge or split kind",
    ) in written.refused
    assert _rows(
        conn,
        "SELECT h.old_id::text, h.new_id::text, h.kind FROM corpus.canonical_insight_id_history h"
        " JOIN corpus.cluster_builds b USING (build_id) WHERE b.state = 'published' ORDER BY 1, 2",
    ) == sorted([(C3, C1, "merge"), (C1, C2, "split"), (C1, C4, "split")])
    conn.rollback()


def test_canonicals_are_kept_for_the_published_build_and_the_newest_retired_only(
    conn: Connection,  # noqa: F811
) -> None:
    """Retention follows the cluster builds by ``ON DELETE CASCADE``; the durable id is kept."""
    _corpus(conn)
    for _ in range(3):
        publish_groupings(
            conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b"))})
        )
    assert _rows(
        conn,
        "SELECT b.state, count(*) FROM corpus.canonical_insights c"
        " JOIN corpus.cluster_builds b USING (build_id) GROUP BY 1 ORDER BY 1",
    ) == [("published", 1), ("retired", 1)]
    assert _rows(conn, "SELECT count(*) FROM corpus.canonical_insight_ids") == [(1,)]
    conn.rollback()


def test_canonical_of_counts_the_other_served_episodes_in_one_statement_per_chunk(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """a's other episodes are b's and c's (two shows); d shares a's item, so it adds none. An
    item unserved after the build drops out of the count at once."""
    # The statements counted are chunks of the real cap, which PODCAST_TEST_INTENT_CAP lowers.
    monkeypatch.setattr(intents, "MAX_KEYS", 500)
    _corpus(conn)
    publish_groupings(
        conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b", "c", "d"))})
    )
    asked = ["insight:a", "insight:d", "insight:b", "insight:ungrounded"]
    with _statements(conn) as seen:
        got = intents.canonical_of(conn, asked, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert got == {
        "insight:a": {"canonical_id": C1, "other_episode_count": 2, "show_count": 2},
        "insight:d": {"canonical_id": C1, "other_episode_count": 2, "show_count": 2},
        "insight:b": {"canonical_id": C1, "other_episode_count": 2, "show_count": 2},
    }
    conn.execute(
        text(
            "UPDATE corpus.content_items SET served = 0, withheld = true"
            " WHERE natural_id = 'item:3'"
        )
    )
    assert (
        intents.canonical_of(conn, ["insight:a"], viewer=Viewer.ADMIN)["insight:a"][
            "other_episode_count"
        ]
        == 1
    )
    with _statements(conn) as seen:
        asked = ["insight:a"] * 3 + [f"insight:none-{n}" for n in range(600)]
        assert intents.canonical_of(conn, asked, viewer=Viewer.ADMIN) != {}
    assert len(seen) == 2
    with _statements(conn) as seen:
        assert intents.canonical_of(conn, [], viewer=Viewer.ADMIN) == {}
    assert seen == []
    conn.rollback()


def test_canonical_members_are_the_shown_members_newest_first_with_their_episode(
    conn: Connection,  # noqa: F811
) -> None:
    ids = _corpus(conn)
    publish_groupings(
        conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "b", "a", "b", "c"))})
    )
    conn.execute(text("UPDATE corpus.insights SET visible = false WHERE natural_id = 'insight:c'"))
    with _statements(conn) as seen:
        got = intents.canonical_members(conn, C1.upper(), viewer=Viewer.ADMIN)
    assert len(seen) == 3  # the head, the members, their counts
    assert got is not None
    # The hidden insight:c is no member now: the count is of the members shown, not the stored 3.
    assert (got["canonical_id"], got["representative"], got["member_count"]) == (
        C1,
        "insight:b",
        2,
    )
    assert [
        (m["natural_id"], m["item_natural_id"], m["source_title"], m["quote_count"])
        for m in got["members"]
    ] == [("insight:b", "item:2", "A", 1), ("insight:a", "item:1", "A", 1)]
    assert got["members"][0]["similarity"] == pytest.approx(0.9)
    assert ids["b"] == got["members"][0]["insight_id"]
    with _statements(conn) as seen:
        assert intents.canonical_members(conn, C2, viewer=Viewer.ADMIN) is None
    assert len(seen) == 1
    assert intents.canonical_members(conn, "not-a-uuid", viewer=Viewer.ADMIN) is None
    conn.rollback()


def test_canonical_successors_follow_merges_and_splits_to_the_published_ids(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    publish_groupings(
        conn,
        Groupings(
            payloads={
                CANONICAL: _doc(
                    _canonical(C1, "a", "a", "b"),
                    history=[{"old_id": C3, "new_id": C1, "kind": "merge"}],
                )
            }
        ),
    )
    publish_groupings(
        conn,
        Groupings(
            payloads={
                CANONICAL: _doc(
                    _canonical(C2, "a", "a", "b"),
                    _canonical(C4, "c", "c", "d"),
                    history=[
                        {"old_id": C1, "new_id": C2, "kind": "split"},
                        {"old_id": C1, "new_id": C4, "kind": "split"},
                    ],
                )
            }
        ),
    )
    with _statements(conn) as seen, warnings.catch_warnings():
        warnings.simplefilter("error", SAWarning)  # a unary distinct() warned (Player, row 27)
        assert intents.canonical_successors(conn, C3, viewer=Viewer.ADMIN) == [C2, C4]
    assert len(seen) == 1
    assert intents.canonical_successors(conn, C1, viewer=Viewer.ADMIN) == [C2, C4]
    assert intents.canonical_successors(conn, C2, viewer=Viewer.ADMIN) == []
    assert intents.canonical_successors(conn, "nope", viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_a_split_names_the_public_no_canonical_only_a_show_in_review_carries(
    conn: Connection,  # noqa: F811
) -> None:
    """Player's seventh review, database's ruling (2026-12-13): a split id's 409 listed every id
    it became, for every viewer, so the public learnt the id of a canonical whose members are all on
    a show in review. A successor is the viewer's when some member is on an item it may see."""
    _corpus(conn)
    conn.execute(text("update corpus.content_items set audience = 'public'"))
    conn.execute(
        text("update corpus.content_items set audience = 'review' where natural_id = 'item:1'")
    )
    publish_groupings(conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b"))}))
    publish_groupings(
        conn,
        Groupings(
            payloads={
                CANONICAL: _doc(
                    _canonical(C2, "b", "b", "c"),
                    _canonical(C4, "a", "a", "d"),  # a and d are item 1's, in review
                    history=[
                        {"old_id": C1, "new_id": C2, "kind": "split"},
                        {"old_id": C1, "new_id": C4, "kind": "split"},
                    ],
                )
            }
        ),
    )
    assert intents.canonical_successors(conn, C1, viewer=Viewer.ADMIN) == [C2, C4]
    assert intents.canonical_successors(conn, C1, viewer=Viewer.PUBLIC) == [C2]
    conn.rollback()


def test_a_canonicals_head_counts_are_its_served_members_read_now(
    conn: Connection,  # noqa: F811
) -> None:
    """The counts stored at publish go stale when an item is rolled back (corpus_0050) or becomes
    unusable: the head counts the members the reader is shown, as ``canonical_of`` counts the
    other episodes, and the dates are theirs."""
    _corpus(conn)
    publish_groupings(
        conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b", "c"))})
    )

    def head() -> tuple[Any, ...]:
        got = intents.canonical_members(conn, C1, viewer=Viewer.ADMIN)
        assert got is not None
        return tuple(
            got[k]
            for k in (
                "member_count",
                "item_count",
                "speaker_count",
                "publisher_count",
                "first_published_at",
                "last_published_at",
            )
        )

    assert head() == (3, 3, 2, 2, T0, T0 + timedelta(days=3))
    conn.execute(
        text(
            "UPDATE corpus.content_items SET rolled_back = true, served = 0"
            " WHERE natural_id = 'item:3'"
        )
    )
    assert head() == (2, 2, 1, 1, T0, T0 + timedelta(days=3))
    conn.execute(
        text(
            "UPDATE corpus.content_items SET rolled_back = true, served = 0"
            " WHERE natural_id = 'item:2'"
        )
    )
    assert head() == (1, 1, 1, 1, T0, T0)
    conn.rollback()
