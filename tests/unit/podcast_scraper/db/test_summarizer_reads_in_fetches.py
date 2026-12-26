"""The board summarizer's corpus reads that move megabytes are read in FETCHes of a cursor
(``engines.bulk_rows``), so the statement_timeout limits each FETCH, not the whole transfer.

Prod #46 (item 73): the summarizer's corpus_ro reads hit the 5 s statement_timeout 9 times in the
2026-12-23 nightly. On rhx_clone_rebuild4 every suspect is cheap on the server (22-172 ms) and
moves megabytes: item_insights per storyline (117 a cycle, up to 8.9 MB), undecided_canonicals
(5.6 MB), item_entities_of (4.7 MB), entity_id_map (3.4 MB) and shown_labels_by_type (2026-12-26).
A read that has to arrive whole inside 5 s is cancelled when its client is slow to take it."""

from __future__ import annotations

from typing import Any, Callable

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import engines, intents
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import Corpus

pytestmark = pytest.mark.integration


def _items(c: Corpus) -> list[int]:
    return sorted(i for i, _ in c.items.values())


READS: dict[str, Callable[[Connection, Corpus], Any]] = {
    "item_insights": lambda db, c: intents.item_insights(db, _items(c), viewer=Viewer.PUBLIC),
    "item_entities_of": lambda db, c: intents.item_entities_of(db, _items(c)),
    "entity_id_map": lambda db, c: intents.entity_id_map(db, ("org", "topic")),
    "shown_labels_by_type": lambda db, c: intents.shown_labels_by_type(db, ("org", "topic")),
    "undecided_canonicals": lambda db, c: intents.undecided_canonicals(db),
}


@pytest.mark.parametrize("name", sorted(READS))
def test_the_read_is_in_fetches_and_unchanged(
    name: str, conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    c = Corpus(conn)
    before = READS[name](conn, c)
    fetched: list[int] = []
    read = engines.bulk_rows

    def counted(conn: Any, statement: Any, **kw: Any) -> list[tuple[Any, ...]]:
        rows = read(conn, statement, **kw)
        fetched.append(len(rows))
        return rows

    monkeypatch.setattr(engines, "bulk_rows", counted)
    assert READS[name](conn, c) == before
    assert fetched, f"{name} read as one statement"
