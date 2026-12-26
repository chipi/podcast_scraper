"""The search of a registered written type (#2835 WP6c): its items are found when the
``content_types`` filter names it, and each hit is built from the item's served row at read time,
by its type's own rule, with no indexed text."""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List

import anyio
import pytest
from sqlalchemy import update
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper import content_types as ct  # noqa: E402
from podcast_scraper.db import engines  # noqa: E402
from podcast_scraper.db.schema import content_items  # noqa: E402
from podcast_scraper.db.viewer import Viewer  # noqa: E402
from podcast_scraper.search import two_tier_indexer, written_index  # noqa: E402
from podcast_scraper.search.hybrid_search import lance_index_dir  # noqa: E402
from podcast_scraper.search.two_tier_rows import build_two_tier_index_from_rows  # noqa: E402
from podcast_scraper.server.routes import search as search_route  # noqa: E402
from tests.integration.search.test_written_index import (  # noqa: E402,F401
    _corpus,
    _Embed,
    _filing,
    _installed,
    engine,
    FILINGS,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401

MODEL = "a-model"


@pytest.fixture
def served_from(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Engine:  # noqa: F811
    """The route's reads go to the test database; the query is embedded as the build's rows."""

    @contextmanager
    def read(_engine: Any) -> Iterator[Any]:
        with engine.connect() as conn:
            yield conn

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: engine)
    monkeypatch.setattr(engines, "read_connection", read)
    embed = _Embed()
    monkeypatch.setattr(
        two_tier_indexer, "_embed", lambda text, _model, allow_download: list(embed([text])[0])
    )
    return engine


def _built(engine: Engine, root: Path, **spec: Any) -> dict[str, int]:  # noqa: F811
    with _installed(_filing(part=ct.written_index_part, **spec)):
        ids = _corpus(engine, root)
        build_two_tier_index_from_rows(root, lance_index_dir(root), engine=engine, embed=_Embed())
    return ids


def _hits(root: Path, q: str, viewer: Viewer = Viewer.ADMIN, **spec: Any) -> List[Any]:
    with _installed(_filing(part=ct.written_index_part, **spec)):
        return search_route._written_hits(root, q, FILINGS, 5, None, MODEL, viewer=viewer)


def test_a_written_types_items_are_found_by_its_hybrid_search(
    served_from: Engine, tmp_path: Path
) -> None:
    _built(served_from, tmp_path, searchable=True)
    hits = _hits(tmp_path, "Interest", searchable=True)
    assert [h.doc_id for h in hits][0] == f"item:{FILINGS}:1"
    hit = hits[0]
    assert (hit.content_type, hit.source_tier, hit.text) == (FILINGS, "written", "")
    assert hit.written_item is not None
    assert (hit.written_item.item_id, hit.written_item.title) == (f"item:{FILINGS}:1", "Filing 1")
    assert hit.metadata["doc_type"] == FILINGS


def test_an_item_withheld_after_the_build_is_no_hit(served_from: Engine, tmp_path: Path) -> None:
    ids = _built(served_from, tmp_path, searchable=True)
    with served_from.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.item_id == ids[f"item:{FILINGS}:1"])
            .values(served=0, unusable=True)
        )
    assert f"item:{FILINGS}:1" not in {h.doc_id for h in _hits(tmp_path, "Interest")}


def _sealing() -> ct.ContentType:
    """The filing type with its own rule: an item whose stored attrs say ``sealed`` is not shown."""
    return dataclasses.replace(
        _filing(part=ct.written_index_part, searchable=True),
        is_shown=lambda doc: not doc.get("sealed"),
    )


def test_an_item_in_review_is_no_hit_for_the_public(served_from: Engine, tmp_path: Path) -> None:
    _built(served_from, tmp_path, searchable=True)
    assert _hits(tmp_path, "Interest", viewer=Viewer.ADMIN, searchable=True)
    assert _hits(tmp_path, "Interest", viewer=Viewer.PUBLIC, searchable=True) == []


def test_the_types_own_rule_hides_an_item_from_the_index_and_from_the_hits(
    served_from: Engine, tmp_path: Path
) -> None:
    with _installed(_sealing()):
        ids = _corpus(served_from, tmp_path)
        with served_from.begin() as c:
            c.execute(
                update(content_items)
                .where(content_items.c.item_id == ids[f"item:{FILINGS}:2"])
                .values(type_attrs={"sealed": True})
            )
        build_two_tier_index_from_rows(
            tmp_path, lance_index_dir(tmp_path), engine=served_from, embed=_Embed()
        )
    import lancedb

    rows = lancedb.connect(str(lance_index_dir(tmp_path))).open_table(written_index.TABLE)
    assert {r["item_id"] for r in rows.to_arrow().to_pylist()} == {f"item:{FILINGS}:1"}
    # Sealed after the build too: the read-time rule drops a hit the index still holds.
    with served_from.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.item_id == ids[f"item:{FILINGS}:1"])
            .values(type_attrs={"sealed": True})
        )
    with _installed(_sealing()):
        hits = search_route._written_hits(
            tmp_path, "Interest", FILINGS, 5, None, MODEL, viewer=Viewer.ADMIN
        )
    assert hits == []


def test_only_a_registered_searchable_type_that_opts_in_is_searched() -> None:
    with _installed(_filing(part=ct.written_index_part, searchable=True)):
        assert search_route.searchable_written_types(
            {FILINGS, "podcast_episode", "news_article", "no_such_type"}
        ) == [FILINGS]
    with _installed(_filing(part=ct.written_index_part, searchable=False)):
        assert search_route.searchable_written_types({FILINGS}) == []
    with _installed(_filing(searchable=True)):
        assert search_route.searchable_written_types({FILINGS}) == []


def test_a_search_that_names_only_the_written_type_answers_with_its_hits(
    served_from: Engine, tmp_path: Path
) -> None:
    _built(served_from, tmp_path, searchable=True)
    with _installed(_filing(part=ct.written_index_part, searchable=True)):

        async def ask() -> Any:
            return await search_route._news_only_response(
                tmp_path,
                "Energy",
                1,
                None,
                MODEL,
                False,
                viewer=Viewer.ADMIN,
                written_types=[FILINGS],
            )

        response = anyio.run(ask)
    assert [h.doc_id for h in response.results] == [f"item:{FILINGS}:2"]


def test_the_search_reads_only_its_own_types_rows(served_from: Engine, tmp_path: Path) -> None:
    """The table holds every written type's rows; a type's search reads its own only."""
    import lancedb

    _built(served_from, tmp_path, searchable=True)
    table = lancedb.connect(str(lance_index_dir(tmp_path))).open_table(written_index.TABLE)
    other = dict(table.to_arrow().to_pylist()[0])
    other.update(id="item:other:1#title", item_id="item:other:1", content_type="other_type")
    table.add([other])
    with _installed(_filing(part=ct.written_index_part, searchable=True)):
        found = written_index.search_written(
            lance_index_dir(tmp_path), other["text"], MODEL, FILINGS
        )
    assert found and all(item.startswith(f"item:{FILINGS}:") for item, _ in found)


def test_types_hits_merge_by_score_to_top_k(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each type brings up to ``top_k``; the answer is the best ``top_k`` of them all by score."""
    from podcast_scraper.server.schemas import SearchHitModel

    made = [
        SearchHitModel(doc_id=d, score=s, content_type=t, text="", source_tier="written")
        for d, s, t in (("a:1", 0.1, "a"), ("b:1", 0.3, "b"), ("a:2", 0.2, "a"))
    ]
    monkeypatch.setattr(search_route, "_other_type_hits", lambda *_a, **_k: list(made))

    async def ask() -> Any:
        return await search_route._news_only_response(
            tmp_path, "q", 2, None, MODEL, False, viewer=Viewer.ADMIN, written_types=["a", "b"]
        )

    assert [h.doc_id for h in anyio.run(ask).results] == ["b:1", "a:2"]
