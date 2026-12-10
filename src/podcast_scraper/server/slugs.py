"""Episode slug contract for the consumer Learning Platform API (#1067).

Derives a stable, URL-safe ``slug`` per episode from *stable* inputs — the feed id
and episode id — so the consumer API (``/api/app/*``) can address episodes by slug
rather than the opaque internal ``episode_id``. Keying on ``(feed_id, episode_id)``
(both stable across re-scrapes) keeps a slug valid when an episode is re-processed.

Slugs are computed from the catalog, which is read from the corpus rows
(``catalog_cache``); ``content_items.slug`` holds the same derivation
(``corpus_keys.item_slug``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from podcast_scraper import perf_cache
from podcast_scraper.db.corpus_keys import item_slug
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow

_SLUG_INDEX_NS = "app_slug_index"


@lru_cache(maxsize=65536)
def episode_slug(feed_id: str, episode_id: str | None, metadata_relpath: str) -> str:
    """Deterministic, URL-safe slug ``{feed-slug}-{hash}`` for one episode (the derivation lives in
    :func:`podcast_scraper.db.corpus_keys.item_slug`, memoised here for the per-request scans)."""
    return item_slug(feed_id, episode_id, metadata_relpath)


def slug_for_row(row: CatalogEpisodeRow) -> str:
    """Slug for a catalog row (thin wrapper over :func:`episode_slug`)."""
    return episode_slug(row.feed_id, row.episode_id, row.metadata_relative_path)


def _slug_index(corpus_root: Path) -> dict[str, CatalogEpisodeRow]:
    """``{slug: row}`` for the whole catalog, cached by the catalog's row token (moves on ingest).

    Built once per ingest over the shared cached catalog, so ``resolve_slug`` is O(1) instead of an
    O(episodes) scan + per-row hash on every ``/episodes/{slug}/*`` call (a Player load fires ~9 of
    those). Read-only — shared as-is, no copy.
    """
    index: dict[str, CatalogEpisodeRow] = perf_cache.get_or_compute(
        _SLUG_INDEX_NS,
        str(Path(corpus_root).resolve()),
        catalog_cache.catalog_token(),
        # Every served row, each with its audience: resolve_slug decides per viewer.
        lambda: {
            slug_for_row(row): row for row in cached_catalog(corpus_root, viewer=Viewer.ADMIN)
        },
        stale_ok=True,
    )
    return index


def resolve_slug(corpus_root: Path, slug: str, *, viewer: Viewer) -> CatalogEpisodeRow | None:
    """Return the (deduplicated) catalog row whose slug matches ``slug`` and that ``viewer`` may
    see, else ``None``.

    A show in review answers a public viewer exactly as an unknown slug does (RFC-138 §3: slugs
    are computable from a feed and a guid, so the two must not differ). O(1) via the
    corpus-mtime-cached :func:`_slug_index`.
    """
    want = (slug or "").strip()
    if not want:
        return None
    row = _slug_index(corpus_root).get(want)
    if row is None or (row.audience != "public" and not viewer.sees_review):
        return None
    return row
