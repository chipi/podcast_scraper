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


@pytest.mark.parametrize("kind", ["storyline", "theme"])
@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_clusters_by_ids_are_the_whole_reads_clusters_of_those_ids(
    conn: Connection, kind: str, viewer: Viewer  # noqa: F811
) -> None:
    import_corpus(conn, _CORPUS, unlisted="public")
    seen = _counted(conn)
    try:
        whole = intents.clusters_of_kind(conn, kind, viewer=viewer)
    finally:
        _stop(conn)
    whole_statements = len(seen)
    assert len(whole) >= 3, f"the fixture must hold several {kind}s, or this proves nothing"
    asked = [c["natural_id"] for c in whole[::2]] + ["thc:no-such", "tc:no-such"]
    seen = _counted(conn)
    try:
        found = intents.clusters_by_ids(conn, kind, asked, viewer=viewer)
        none = intents.clusters_by_ids(conn, kind, [], viewer=viewer)
    finally:
        _stop(conn)
    assert found == [c for c in whole if c["natural_id"] in set(asked)]
    assert none == []
    # At most the whole read's statements, not one an id: the keyed read only narrows them.
    assert len(seen) <= whole_statements, (len(seen), whole_statements)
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
