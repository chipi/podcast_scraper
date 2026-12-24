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
    # Its own statements, whatever the build holds: three for the admin, seven for a viewer who
    # does not see review (the unseen clusters' naming and the not-public items, as for the whole).
    assert statements == {Viewer.ADMIN: 3, Viewer.PUBLIC: 7}, statements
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
