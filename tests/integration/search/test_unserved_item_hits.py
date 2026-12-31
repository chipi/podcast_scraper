"""An item that is no longer served has no search hit, of any doc type, before the index is rebuilt.

The index is built over every item; a hit's item is read from the rows when the page is hydrated
(``corpus_search._fill_from_catalog``), and an item with ``served`` 0 (unusable, withheld or rolled
back by an operator, corpus_0050) is dropped there, counted as ``not_served``. Quotes, transcript
chunks and insight hits are filtered by their own paths.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest
from sqlalchemy import create_engine, update

from podcast_scraper.db.schema import content_items
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.upgrade.rows import bump_corpus_revision
from tests._corpus_rows import corpus_rows_settled
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"
_EPISODE = "ep-26eaa57651247221"
#: A person of the episode's KG (a kg_entity hit and a kg_topic hit), a topic of it (kg_topic,
#: summary, episode_title), its own title (episode_title, summary) and its description.
_QUERIES = ("Liam", "code switching", "__title__", "Testing relative URL resolution")
_WANTED = {"episode_title", "episode_description", "summary", "kg_topic", "kg_entity"}


def _hits(queries: List[str], viewer: Viewer) -> Counter[str]:
    from podcast_scraper.search.capability import structured_corpus_search

    found: Counter[str] = Counter()
    for query in queries:
        out: Dict[str, Any] = structured_corpus_search(_FIXTURE, query, viewer=viewer, top_k=50)
        for hit in out.get("results") or []:
            meta = hit.get("metadata") or {}
            if meta.get("episode_id") == _EPISODE:
                found[str(meta.get("doc_type"))] += 1
    return found


@pytest.fixture
def episode(
    app_validation_search_index: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Dict[str, Any]]:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    row = next(r for r in cached_catalog(_FIXTURE, viewer=Viewer.ADMIN) if r.episode_id == _EPISODE)
    yield {
        "item_id": row.item_id,
        "queries": [row.episode_title if q == "__title__" else q for q in _QUERIES],
    }


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN], ids=["public", "admin"])
@pytest.mark.parametrize("how", ["unusable", "rolled_back"])
def test_an_item_that_is_not_served_has_no_hit_of_any_doc_type(
    episode: Dict[str, Any], how: str, viewer: Viewer
) -> None:
    before = _hits(episode["queries"], viewer)
    assert _WANTED <= set(before), before

    url = worker_database_url()
    assert url
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                update(content_items)
                .where(content_items.c.item_id == episode["item_id"])
                .values(**{how: True}, served=0)
            )
            assert bump_corpus_revision(conn)
    finally:
        engine.dispose()
    dropped = corpus_search.HYDRATION_DROPS["not_served"]
    with corpus_rows_settled():
        after = _hits(episode["queries"], viewer)

    assert after == Counter(), after
    assert corpus_search.HYDRATION_DROPS["not_served"] > dropped
