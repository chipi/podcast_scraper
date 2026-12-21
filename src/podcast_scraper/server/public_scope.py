"""What the public catalog names, for routes that screen by allow-list (RFC-138 §3).

A route handing a non-admin files or records keyed by a show (audio under a run directory, cost
events naming an episode or a feed) keeps only what a public show names: anything else, a show in
review's or a show no served item names yet, is left out. A show's audience is its items', so a
feed directory, an RSS URL and an episode id each belong to one audience. Built once per catalog
token (the fable advisor's router sweep, 2026-12-14).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.catalog_cache import cached_catalog, catalog_token


@dataclass(frozen=True)
class PublicScope:
    """The public catalog's episode ids, feed ids, RSS URLs and feed directories
    (``feeds/<feed>/``; ``""`` for an item at the corpus root, a single-feed corpus)."""

    episode_ids: frozenset[str]
    feed_ids: frozenset[str]
    rss_urls: frozenset[str]
    feed_dirs: frozenset[str]

    def holds_path(self, relpath: str) -> bool:
        """Whether ``relpath`` (corpus-relative) lies in a public show's feed directory, or at the
        corpus root of a single-feed corpus whose show is public."""
        norm = relpath.strip().replace("\\", "/").lstrip("/")
        for prefix in self.feed_dirs:
            if norm.startswith(prefix) if prefix else not norm.startswith("feeds/"):
                return True
        return False


def public_scope(root: Path) -> PublicScope:
    """The :class:`PublicScope` of ``root``'s public catalog."""

    def _build() -> PublicScope:
        episodes: set[str] = set()
        feeds: set[str] = set()
        urls: set[str] = set()
        dirs: set[str] = set()
        for row in cached_catalog(root, viewer=Viewer.PUBLIC):
            if row.episode_id:
                episodes.add(row.episode_id)
            if row.feed_id:
                feeds.add(row.feed_id.strip())
            if row.feed_rss_url:
                urls.add(row.feed_rss_url.strip())
            parts = row.metadata_relative_path.replace("\\", "/").lstrip("/").split("/")
            dirs.add(f"feeds/{parts[1]}/" if parts[0] == "feeds" and len(parts) > 2 else "")
        return PublicScope(frozenset(episodes), frozenset(feeds), frozenset(urls), frozenset(dirs))

    scope: PublicScope = perf_cache.get_or_compute(
        "public_scope", str(root), catalog_token(), _build
    )
    return scope
