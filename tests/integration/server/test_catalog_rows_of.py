"""The catalog's rows of a few keys, without the whole catalog (prod #46): the board summarizer reads
a board's episodes by slug and a storyline's by natural id. They are the catalog's own rows."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.catalog_rows import catalog_from_rows, catalog_rows_of
from podcast_scraper.server.slugs import slug_for_row
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

pytestmark = [pytest.mark.integration]

_CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_catalog_rows_of_slugs_and_natural_ids_are_the_catalogs_rows(
    conn: Connection,  # noqa: F811
    viewer: Viewer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests._small_intent_cap import at_the_real_cap

    # One statement up to the real cap; its callers chunk by it (``tests._small_intent_cap``).
    at_the_real_cap(monkeypatch)
    import_corpus(conn, _CORPUS, unlisted="public")
    whole = catalog_from_rows(conn, viewer=viewer)
    assert len(whole) >= 6, "the fixture must hold several episodes, or this proves nothing"
    chosen = whole[1::3]
    slugs = [slug_for_row(r) for r in chosen] + ["no-such-slug"]
    natural = {r.item_id: r for r in whole}
    ids = list(
        conn.exec_driver_sql(
            "SELECT natural_id FROM corpus.content_items WHERE item_id = ANY(%s)",
            ([r.item_id for r in chosen],),
        )
        .scalars()
        .all()
    ) + ["no-such-id"]
    seen: list[str] = []

    def on(*a: object) -> None:
        seen.append(str(a[2]))

    event.listen(conn, "before_cursor_execute", on)
    try:
        by_slug = catalog_rows_of(conn, slugs=slugs, viewer=viewer)
        by_natural = catalog_rows_of(conn, natural_ids=ids, viewer=viewer)
    finally:
        event.remove(conn, "before_cursor_execute", on)
    assert len(seen) == 2, seen
    assert by_slug == chosen
    assert by_natural == chosen
    assert all(natural[r.item_id] == r for r in by_slug)
    conn.rollback()
