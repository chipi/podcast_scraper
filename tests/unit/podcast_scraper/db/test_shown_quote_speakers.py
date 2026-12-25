"""``intents.shown_quote_speakers`` is the speakers the served GI graph names, in one statement.

The oracle is the GI graph of every served item with GI, built from rows as Common's
``graph_artifacts`` hook builds it (``gi_artifacts_from_rows`` over ``catalog_items``): each Person
node a ``SPOKEN_BY`` edge reaches, with its name. The corpus graph's host facts read the
statement in place of those docs, so a speaker is one the graph would have, and no other."""

from __future__ import annotations

from typing import Any, Dict

from sqlalchemy import event
from sqlalchemy.engine import Connection

from podcast_scraper.content_types import gi_content_types
from podcast_scraper.db import intents
from podcast_scraper.db.artifacts_from_rows import gi_artifacts_from_rows
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _insight, _quote, _typed
from tests.unit.podcast_scraper.search.test_insight_scope_prefilter import _fixture


def _graph_speakers(conn: Connection) -> Dict[str, str]:  # noqa: F811
    ids = sorted(
        i["item_id"]
        for i in intents.catalog_items(conn, gi_content_types(), viewer=Viewer.ADMIN)
        if i["has_gi"]
    )
    out: Dict[str, str] = {}
    for doc in gi_artifacts_from_rows(conn, ids, viewer=Viewer.ADMIN).values():
        names = {n["id"]: n["properties"]["name"] for n in doc["nodes"] if n["type"] == "Person"}
        for edge in doc["edges"]:
            if edge["type"] == "SPOKEN_BY":
                out[edge["to"]] = names[edge["to"]]
    return out


def test_the_speakers_are_the_served_gi_graphs_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    _fixture(conn)
    other = _source(conn, "source:b")
    # Speakers the graph does not have: only on an unserved item, only on a hidden insight, only
    # under a raw label; and one with no shown label, whom the graph names "".
    grace = _typed(conn, "person:grace-hopper", "person", "Grace Hopper")
    alan = _typed(conn, "person:alan-turing", "person", "Alan Turing")
    raw = _typed(conn, "person:speaker-09", "person", "SPEAKER_09")
    blank = _typed(conn, "person:blank", "person", "")
    gone = _item(conn, other, "9", served=0, has_gi=True)
    dg = _document(conn, gone)
    _quote(conn, gone, dg, "g-1", _insight(conn, gone, dg, "g1", 1), 1, speaker_id=grace)
    shown = _item(conn, other, "10", has_gi=True)
    ds = _document(conn, shown)
    _quote(
        conn,
        shown,
        ds,
        "h-1",
        _insight(conn, shown, ds, "h1", 1, visible=False),
        1,
        speaker_id=alan,
    )
    _quote(conn, shown, ds, "h-2", _insight(conn, shown, ds, "h2", 2), 1, speaker_id=raw)
    _quote(conn, shown, ds, "h-3", _insight(conn, shown, ds, "h3", 3), 1, speaker_id=blank)

    expected = _graph_speakers(conn)
    assert "person:blank" in expected
    assert not {"person:grace-hopper", "person:alan-turing", "person:speaker-09"} & set(expected)

    statements = []

    def count(*args: object) -> None:
        statements.append(args[2])

    event.listen(conn, "before_cursor_execute", count)
    try:
        assert intents.shown_quote_speakers(conn, viewer=Viewer.ADMIN) == expected
    finally:
        event.remove(conn, "before_cursor_execute", count)
    assert len(statements) == 1


def test_host_facts_read_the_speakers_without_parallel_hash_and_the_setting_ends_there(
    url: str, monkeypatch: Any  # noqa: F811
) -> None:
    """Plan item 50 (f): on a full corpus the statement's 26 Parallel Hash nodes outgrew the dev
    container's 64 MB /dev/shm ("could not resize shared memory segment"), and every relational
    route answered 500 on the host facts' first build. The read connection is autocommit, where a
    ``SET LOCAL`` does nothing, so the statement gets a transaction of its own."""
    from sqlalchemy import create_engine, text

    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.search import scoped_graph

    seen = []

    def speakers(c: Connection, **_k: Any) -> Dict[str, str]:
        seen.append(c.execute(text("SHOW enable_parallel_hash")).scalar())
        return {}

    monkeypatch.setattr(intents, "shown_quote_speakers", speakers)
    engine = create_engine(normalize_url(url), pool_size=1, max_overflow=0)
    try:
        assert scoped_graph._shown_speakers(engine) == {}
        assert seen == ["off"]
        with engine.connect() as after:
            assert after.execute(text("SHOW enable_parallel_hash")).scalar() == "on"
    finally:
        engine.dispose()
