"""A few clusters, and a few ids' history, without the whole build (prod #46): the board
summarizer's reference pass judges a listener's followed storylines and themes. They are the
whole read's clusters of those ids, under the same read rules."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

pytestmark = [pytest.mark.integration]

_CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


def _counted(db: Connection) -> list[str]:
    seen: list[str] = []

    def on(*a: object) -> None:
        seen.append(str(a[2]))

    event.listen(db, "before_cursor_execute", on)
    db.info["_counted"] = on
    return seen


def _stop(db: Connection) -> None:
    event.remove(db, "before_cursor_execute", db.info.pop("_counted"))


def _review_one_show(db: Connection) -> None:
    """One show in review (served, not public): its episodes reach a cluster for ADMIN only, so
    the read rules' unseen paths answer differently per viewer."""
    db.exec_driver_sql(
        "UPDATE corpus.content_items SET audience = 'review' WHERE source_id = ("
        " SELECT min(source_id) FROM corpus.content_items WHERE content_type = 'podcast_episode')"
    )


@pytest.mark.parametrize("kind", ["storyline", "theme"])
def test_clusters_by_ids_are_the_whole_reads_clusters_of_those_ids(
    conn: Connection, kind: str  # noqa: F811
) -> None:
    import_corpus(conn, _CORPUS, unlisted="public")
    _review_one_show(conn)
    keyed: dict[Viewer, list] = {}
    statements: dict[Viewer, int] = {}
    asked: list[str] = []
    for viewer in (Viewer.ADMIN, Viewer.PUBLIC):
        if not asked:
            listed = intents._clusters(conn, kind, None, shown=False, viewer=Viewer.ADMIN)
            asked = [c["natural_id"] for c in listed[::2]] + ["thc:no-such", "tc:no-such"]
        # The keyed read first, so it pays for whatever it reads itself.
        seen = _counted(conn)
        try:
            keyed[viewer] = intents.clusters_by_ids(conn, kind, asked, viewer=viewer)
            assert intents.clusters_by_ids(conn, kind, [], viewer=viewer) == []
        finally:
            _stop(conn)
        statements[viewer] = len(seen)
        whole = intents.clusters_of_kind(conn, kind, viewer=viewer)
        assert len(whole) >= 3, f"the fixture must hold several {kind}s, or this proves nothing"
        assert keyed[viewer] == [c for c in whole if c["natural_id"] in set(asked)]
    assert keyed[Viewer.PUBLIC] != keyed[Viewer.ADMIN], "the review show must change an answer"
    # Its own statements, whatever the build holds: four for the admin (the items the members'
    # lists name, read for their served flag: corpus_0050), ten for a viewer who does not see
    # review (the unseen clusters' naming and the not-public items, as for the whole,
    # and carried_by's JIT guard: read jit, set it off, put it back; a6c0bab64, the operator's
    # choice over a guard on large asks only, 2026-12-30).
    assert statements == {Viewer.ADMIN: 4, Viewer.PUBLIC: 10}, statements
    conn.rollback()


def test_cluster_id_history_of_is_the_whole_historys_rows_of_those_ids(
    conn: Connection,  # noqa: F811
) -> None:
    import_corpus(conn, _CORPUS, unlisted="public")
    # The fixture's build records no id change: four, two successors and two gone.
    build = conn.exec_driver_sql(
        "SELECT build_id FROM corpus.cluster_builds WHERE state = 'published'"
    ).scalar_one()
    theme = intents.clusters_of_kind(conn, "theme", viewer=Viewer.ADMIN)[0]["natural_id"]
    story = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)[0]["natural_id"]
    for old, new in (("tc:a", theme), ("tc:c", None), ("thc:d", story), ("thc:f", None)):
        conn.exec_driver_sql(
            "INSERT INTO corpus.cluster_id_history (build_id, old_natural_id, new_natural_id,"
            " change) VALUES (%s, %s, %s, %s)",
            (build, old, new, "gone" if new is None else "successor"),
        )
    whole = intents.cluster_id_history(conn)
    assert len(whole) == 4
    asked = [h["old_natural_id"] for h in whole[::2]] + ["tc:no-such"]
    seen = _counted(conn)
    try:
        found = intents.cluster_id_history_of(conn, asked)
        none = intents.cluster_id_history_of(conn, [])
    finally:
        _stop(conn)
    assert found == [h for h in whole if h["old_natural_id"] in set(asked)]
    assert none == []
    assert len(seen) == 1, seen
    conn.rollback()


def test_cluster_kind_shown_is_whether_the_whole_read_shows_one(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Pages of one id, so the read must page past every cluster the rules hide: the first theme
    in id order has its members joined into one topic, which M4 hides. ``super_theme`` is never
    shown (P3), though the build holds some."""
    import_corpus(conn, _CORPUS, unlisted="public")
    _review_one_show(conn)
    first_theme = _ids(conn, "theme")[0]
    conn.exec_driver_sql(
        "WITH m AS (SELECT cm.entity_id FROM corpus.cluster_members cm"
        " JOIN corpus.cluster_ids i ON i.cluster_id = cm.cluster_id"
        " JOIN corpus.cluster_builds b ON b.build_id = cm.build_id"
        " WHERE b.state = 'published' AND i.natural_id = %s)"
        " UPDATE corpus.entities SET canonical_id = (SELECT min(entity_id) FROM m)"
        " WHERE entity_id IN (SELECT entity_id FROM m)",
        (first_theme,),
    )
    monkeypatch.setattr(intents, "SHOWN_PAGE", 1)
    paged_past = 0
    for kind in ("theme", "storyline", "super_theme"):
        ids = _ids(conn, kind)
        assert ids, f"the fixture must hold {kind}s, or this proves nothing"
        for viewer in (Viewer.PUBLIC, Viewer.ADMIN):
            whole = {c["natural_id"] for c in intents.clusters_of_kind(conn, kind, viewer=viewer)}
            seen = _counted(conn)
            try:
                shown = intents.cluster_kind_shown(conn, kind, viewer=viewer)
            finally:
                _stop(conn)
            assert shown == bool(whole), (kind, viewer)
            # Every page up to the first shown cluster is judged, and none after it.
            first = next((i for i, n in enumerate(ids) if n in whole), len(ids) - 1)
            paged_past += first if whole else 0
            if kind == "super_theme":
                assert len(seen) == 0, seen  # P3: answered without a read
                continue
            pages = sum(len(_counted_call(conn, kind, [n], viewer)) for n in ids[: first + 1])
            assert len(seen) == 1 + pages, (kind, viewer, len(seen), pages)
    assert paged_past, "no kind's first cluster was hidden: the paging is not proven"
    with pytest.raises(ValueError):
        intents.cluster_kind_shown(conn, "no-such-kind", viewer=Viewer.PUBLIC)
    conn.exec_driver_sql(
        "UPDATE corpus.cluster_builds SET state = 'retired' WHERE state = 'published'"
    )
    assert intents.clusters_of_kind(conn, "theme", viewer=Viewer.ADMIN) == []
    for kind in ("theme", "storyline"):
        assert intents.cluster_kind_shown(conn, kind, viewer=Viewer.ADMIN) is False
    conn.rollback()


def _ids(db: Connection, kind: str) -> list[str]:
    return list(
        db.exec_driver_sql(
            "SELECT i.natural_id FROM corpus.cluster_ids i JOIN corpus.clusters c"
            " ON c.cluster_id = i.cluster_id JOIN corpus.cluster_builds b ON b.build_id = c.build_id"
            " WHERE b.state = 'published' AND c.kind = %s ORDER BY i.natural_id",
            (kind,),
        ).scalars()
    )


def _counted_call(db: Connection, kind: str, ids: list[str], viewer: Viewer) -> list[str]:
    seen = _counted(db)
    try:
        intents.clusters_by_ids(db, kind, ids, viewer=viewer)
    finally:
        _stop(db)
    return seen
