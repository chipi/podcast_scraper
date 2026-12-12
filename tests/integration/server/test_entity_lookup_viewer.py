"""An admin's entity lookups find what only a show in review carries; a listener's never do (RFC-138
§3; Player's ask G5, 2026-12-12). ``resolve_entity`` and ``search_interests`` take the viewer,
public by default, as the cards do.

The committed corpus with its biggest show in review, as ``test_audience_filter_routes`` puts it.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Literal

import pytest
from sqlalchemy import create_engine, func, select, update

from podcast_scraper import perf_cache
from podcast_scraper.content_types import shown_types
from podcast_scraper.db.schema import content_items, corpus_revision, sources
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import relational_view
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.kg_index import get_kg_index
from tests._corpus_rows import corpus_rows_settled
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


def _put_in_review(item_ids: list[int]) -> None:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            source_ids = {
                r.source_id
                for r in conn.execute(
                    select(content_items.c.source_id).where(content_items.c.item_id.in_(item_ids))
                )
            }
            conn.execute(
                update(sources).where(sources.c.source_id.in_(source_ids)).values(audience="review")
            )
            conn.execute(
                update(content_items)
                .where(content_items.c.source_id.in_(source_ids))
                .values(audience="review")
            )
            conn.execute(
                update(corpus_revision)
                .where(corpus_revision.c.id == 1)
                .values(revision=corpus_revision.c.revision + 1, updated_at=func.now())
            )
    finally:
        engine.dispose()
    perf_cache.clear()


@pytest.fixture
def root(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    by_feed: dict[str, list[Any]] = defaultdict(list)
    for row in cached_catalog(_FIXTURE, viewer=Viewer.ADMIN):
        by_feed[row.feed_id].append(row)
    feed = sorted(by_feed, key=lambda f: (-len(by_feed[f]), f))[0]
    _put_in_review([r.item_id for r in by_feed[feed] if r.item_id is not None])
    with corpus_rows_settled():
        yield _FIXTURE


def _review_only_spelling(root: Path, kind: str) -> str:
    every = set(get_kg_index(root, viewer=Viewer.ADMIN).spellings.get(kind, {}))
    public = set(get_kg_index(root, viewer=Viewer.PUBLIC).spellings.get(kind, {}))
    only = sorted(every - public)
    assert only, f"the review show carries no {kind} of its own: no case"
    return only[0]


@pytest.mark.parametrize("kind", ["person", "topic"])
def test_only_the_admin_resolves_an_entity_only_the_review_show_carries(
    root: Path, kind: Literal["person", "topic"]
) -> None:
    spelling = _review_only_spelling(root, kind)

    assert relational_view.resolve_entity(root, spelling) is None
    assert relational_view.resolve_entity(root, spelling, viewer=Viewer.PUBLIC) is None
    found = relational_view.resolve_entity(root, spelling, viewer=Viewer.ADMIN)
    assert found is not None and found.kind == kind


@pytest.mark.parametrize("kind", ["person", "topic"])
def test_only_the_admins_interest_search_finds_an_entity_only_the_review_show_carries(
    root: Path, kind: Literal["person", "topic"]
) -> None:
    spelling = _review_only_spelling(root, kind)
    own = get_kg_index(root, viewer=Viewer.ADMIN).resolve(kind, spelling, shown_types(news=False))
    assert own is not None

    admin = {
        h.id for h in relational_view.search_interests(root, kind, spelling, viewer=Viewer.ADMIN)
    }
    listener = {h.id for h in relational_view.search_interests(root, kind, spelling)}

    assert own.id in admin
    assert own.id not in listener
