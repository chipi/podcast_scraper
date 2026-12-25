"""The shows list aggregated the whole catalog into feeds on every call: podcasts_list, the board,
favourites, the OG cards and Common's trending show labels each paid for it (2.7 s of the GIL on
podcasts_list in one cold load-gate pass, py-spy 2026-12-25). It is built once per catalog and per
set of items not public, per viewer class, and is what aggregating the viewer's catalog gives."""

from __future__ import annotations

from typing import Any

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.corpus_catalog import aggregate_feeds
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

ROOT = APP_VALIDATION_CORPUS


@pytest.mark.parametrize("viewer", [Viewer.ADMIN, Viewer.PUBLIC])
def test_the_feeds_are_the_catalogs_and_built_once(
    monkeypatch: pytest.MonkeyPatch, viewer: Viewer
) -> None:
    want = aggregate_feeds(catalog_cache.cached_catalog(ROOT, viewer=viewer))
    assert want, "no feeds in the fixture, so the equality proves nothing"
    builds: list[int] = []
    real = catalog_cache.aggregate_feeds

    def counted(rows: Any) -> list[dict[str, Any]]:
        builds.append(1)
        return real(rows)

    monkeypatch.setattr(catalog_cache, "aggregate_feeds", counted)
    first = catalog_cache.cached_feeds(ROOT, viewer=viewer)
    assert first == want
    assert catalog_cache.cached_feeds(ROOT, viewer=viewer) is first
    assert len(builds) <= 1, "the catalog had not changed"


def test_a_listener_never_gets_a_feed_built_before_its_show_went_into_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Player's review-show guard: the first read after an unpublish must not name the show. The
    catalog is served stale while it rebuilds; what is not public is read on the token, and a new
    set builds the listener's feeds again."""
    before = catalog_cache.cached_feeds(ROOT, viewer=Viewer.PUBLIC)
    rows = catalog_cache.cached_catalog(ROOT, viewer=Viewer.ADMIN)
    feed = next(f["feed_id"] for f in before if f.get("feed_id"))
    gone = frozenset(r.item_id for r in rows if r.feed_id == feed)
    monkeypatch.setattr(catalog_cache, "not_public_items", lambda root: gone)
    after = catalog_cache.cached_feeds(ROOT, viewer=Viewer.PUBLIC)
    assert feed not in {f.get("feed_id") for f in after}
    assert after == aggregate_feeds(catalog_cache.cached_catalog(ROOT, viewer=Viewer.PUBLIC))
    admin = catalog_cache.cached_feeds(ROOT, viewer=Viewer.ADMIN)
    assert feed in {f.get("feed_id") for f in admin}, "an admin sees the show in review"
