"""Pluggable content source for the consumer catalog (#1078).

The catalog list endpoints read episodes through a :class:`ContentSource` so the backend
can evolve without reshaping the API. The MVP implementation, :class:`LocalCorpusSource`,
enumerates the **already-processed local corpus** (the local-content MVP) — every
episode it lists is effectively *ready*. When scrape-on-demand (#1069) lands, a
``DiscoverySource`` can implement the same Protocol to surface not-yet-processed content,
with **no change** to the routes or the ``/api/app/episodes`` response shape.

No new persistence: everything is derived from the per-request corpus scan
the catalog/slug layers already perform.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, Optional, Protocol

from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.app_moments import episode_has_moments
from podcast_scraper.server.artwork import artwork_url
from podcast_scraper.server.audience_filter import audience_for, AudienceFilter, narrowed
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.corpus_catalog import (
    _load_metadata_doc,
    CatalogEpisodeRow,
    episode_list_topics,
    filter_rows,
)
from podcast_scraper.server.schemas import AppEpisodeSummary
from podcast_scraper.server.slugs import slug_for_row

#: Max bullets surfaced on a card's expand-on-demand insights view.
_MAX_CARD_BULLETS = 8


def _lede_key(s: str) -> str:
    """Comparison key for "is this just the title again?".

    Ignores case, spacing and edge punctuation.
    """
    return " ".join(s.lower().split()).strip(" .,:;!?-–—\"'")


def _card_lede(row: CatalogEpisodeRow, *, max_len: int = 150) -> str | None:
    """The episode's ``summary_title`` — the ONE thing that goes in a small space.

    This used to be a fallback chain: summary title, else the first bullet, else the prose body's
    first sentence, truncated to 150. Every branch is a different SHAPE, so the same slot rendered a
    headline on one card, a bullet on the next and half a sentence with an ellipsis on a third.
    Marko's report was that the line "feels like it has 2 parts sometimes" — that is the chain, seen
    from the outside.

    So the slot has one source. ``summary.title`` is generated for every episode (36/36 on the
    validation corpus), is short by construction (median 56 chars, max 77 — it never reaches the
    cap), and is the field written to be read at a glance. The bullets and the prose body are the
    BIG summary and belong on the episode detail surface, not squeezed into a card line.

    A title that merely restates the episode title is still skipped rather than returned. The card
    renders the episode title directly above this line, so echoing it prints the same sentence twice
    and spends the card's only descriptive line saying nothing new. Comparison ignores case, spacing
    and edge punctuation, so "Risk Is a Systems Property." still counts as a restatement. It fires
    rarely — 1 of 36 on the validation corpus — but the one case is exactly the one that looks
    broken.
    """
    ep_key = _lede_key(row.episode_title or "")
    candidate = (row.summary_title or "").strip()
    if not candidate or (ep_key and _lede_key(candidate) == ep_key):
        return None
    return candidate if len(candidate) <= max_len else candidate[: max_len - 1].rstrip() + "…"


def _clean_bullets(row: CatalogEpisodeRow) -> list[str]:
    """All non-empty summary bullets (uncapped)."""
    return [str(b).strip() for b in row.summary_bullets if str(b).strip()]


def _card_bullets(row: CatalogEpisodeRow) -> list[str]:
    """The summary bullets for the card, capped for card size (see `summary_bullet_count`)."""
    return _clean_bullets(row)[:_MAX_CARD_BULLETS]


@dataclass(frozen=True)
class EpisodeListResult:
    """A page of catalog episodes plus the total matching the filter."""

    items: list[AppEpisodeSummary]
    total: int


class ContentSource(Protocol):
    """Catalog backend the consumer list routes depend on (the #1069 swap seam)."""

    def list_episodes(
        self,
        *,
        feed_id: Optional[str] = None,
        status: Optional[str] = None,
        has_video: Optional[bool] = None,
        offset: int = 0,
        limit: int = 20,
        audience: AudienceFilter = "all",
        viewer: Viewer,
    ) -> EpisodeListResult:
        """Return a newest-first page of episodes and the total matching the filter."""
        ...


def transcript_relpath(content: dict) -> str | None:
    """Episode transcript relpath from a metadata ``content`` block, or ``None``.

    Canonical key is ``transcript_file_path`` (written by the pipeline, read by the search
    indexer); ``transcript_file`` is accepted as a defensive fallback.
    """
    tr = content.get("transcript_file_path") or content.get("transcript_file")
    return tr.strip() if isinstance(tr, str) and tr.strip() else None


def transcript_corpus_relpath(metadata_relpath: str, transcript_rel: str) -> str:
    """Resolve a run-relative ``transcript_file_path`` to a corpus-root-relative path.

    ``transcript_file_path`` is stored relative to the **run directory** (the parent of the
    metadata dir): e.g. metadata ``feeds/F/run_R/metadata/ep.metadata.json`` → transcript
    ``feeds/F/run_R/transcripts/ep.txt``. For a flat corpus (``metadata/ep.metadata.json``)
    the run dir is ``""`` and the result is just ``transcript_rel``.

    SOME RUNS WROTE IT ABSOLUTE (``/app/output/feeds/F/run_R/transcripts/ep.txt``; 129 served
    prod episodes from 2026-08 runs). Joined onto the run dir that became ``feeds/F/run_R/app/
    output/feeds/F/run_R/…``, nothing resolved, and every one of those episodes 404'd its
    transcript segments (operator, 2026-10-07). An absolute path is taken from the episode's own
    run dir — or from ``feeds/`` — onward, which is corpus-relative whatever root it was written
    under.
    """
    run_dir = posixpath.dirname(posixpath.dirname(metadata_relpath))
    if transcript_rel.startswith("/"):
        for anchor in (f"/{run_dir}/" if run_dir else None, "/feeds/"):
            at = transcript_rel.find(anchor) if anchor else -1
            if at >= 0:
                return posixpath.normpath(transcript_rel[at + 1 :])
    return posixpath.normpath(posixpath.join(run_dir, transcript_rel.lstrip("/")))


def _rows_content_block(row: CatalogEpisodeRow) -> dict[str, Any]:
    """An episode's ``content`` block from its item row: ``media_url``, ``media_type`` and
    ``media_id`` (``type_attrs``) and, when it has a transcript, the run-relative
    ``transcript_file_path`` the files' metadata names (the derived
    ``transcripts/<stem>.txt``, ``rows_transcript_files.derived_transcript_relpath``)."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import item_type_attrs
    from podcast_scraper.server.rows_transcript_files import derived_transcript_relpath

    assert row.item_id is not None
    with read_connection(corpus_ro_engine()) as conn:
        found = item_type_attrs(conn, [row.item_id])
    attrs = (found[0]["type_attrs"] if found else None) or {}
    block: dict[str, Any] = {
        k: attrs[k] for k in ("media_url", "media_type", "media_id") if attrs.get(k) is not None
    }
    derived = derived_transcript_relpath(row.metadata_relative_path) if row.has_transcript else None
    if derived:
        block["transcript_file_path"] = f"transcripts/{derived.partition('/transcripts/')[2]}"
    return block


def episode_content_block(corpus_root: Path, row: CatalogEpisodeRow) -> dict[str, Any]:
    """The episode's metadata ``content`` block (empty when absent): served from rows its item
    row's (:func:`_rows_content_block`), with no file read; else the metadata file's."""
    if corpus_served_from_rows() and row.item_id is not None:
        return _rows_content_block(row)
    doc = _load_metadata_doc(corpus_root / row.metadata_relative_path)
    content = doc.get("content") if isinstance(doc, dict) else None
    return content if isinstance(content, dict) else {}


def _has_transcript(corpus_root: Path, metadata_relpath: str) -> bool:
    """Whether the episode's metadata references a transcript file (playable signal)."""
    doc = _load_metadata_doc(corpus_root / metadata_relpath)
    content = doc.get("content") if isinstance(doc, dict) else None
    if not isinstance(content, dict):
        return False
    return transcript_relpath(content) is not None


def row_to_summary(
    corpus_root: Path, row: CatalogEpisodeRow, *, viewer: Optional[Viewer] = None
) -> AppEpisodeSummary:
    """Map a catalog row to the consumer card shape (one metadata read for transcript).

    Served from rows, the transcript and moments flags are the row's, with no file read. With
    ``viewer``, the card says its audience to an admin (RFC-138 §6.1)."""
    from_rows = corpus_served_from_rows() and row.has_transcript is not None
    if from_rows:
        has_transcript = bool(row.has_transcript)
        has_moments = bool(row.has_moments)
    else:
        has_transcript = _has_transcript(corpus_root, row.metadata_relative_path)
        has_moments = episode_has_moments(corpus_root, row)
    has_summary = bool(row.summary_title or row.summary_bullets or row.summary_text)
    local_art = row.episode_image_local_relpath or row.feed_image_local_relpath
    return AppEpisodeSummary(
        slug=slug_for_row(row),
        title=row.episode_title,
        feed_id=row.feed_id,
        language=row.episode_language,
        podcast_title=row.feed_title,
        publish_date=row.publish_date,
        published_at=row.published_at,
        duration_seconds=row.duration_seconds,
        episode_image_url=row.episode_image_url,
        feed_image_url=row.feed_image_url,
        artwork_url=artwork_url(local_art, "thumb"),
        feed_artwork_url=artwork_url(row.feed_image_local_relpath, "thumb"),
        status="ready" if has_transcript else "pending",
        summary_preview=_card_lede(row),
        summary_text=(row.summary_text or "").strip() or None,
        description=row.episode_description,
        summary_bullets=_card_bullets(row),
        summary_bullet_count=len(_clean_bullets(row)),
        topics=episode_list_topics(row.summary_bullets),
        has_transcript=has_transcript,
        has_summary=has_summary,
        has_gi=row.has_gi,
        has_moments=has_moments,
        has_kg=row.has_kg,
        has_bridge=row.has_bridge,
        has_video=row.has_video,
        audience=audience_for(viewer, row.audience) if viewer is not None else None,
    )


class LocalCorpusSource:
    """ContentSource over the already-processed local corpus (MVP backend)."""

    def __init__(self, corpus_root: Path) -> None:
        self._root = Path(corpus_root)

    def list_episodes(
        self,
        *,
        feed_id: Optional[str] = None,
        status: Optional[str] = None,
        has_video: Optional[bool] = None,
        offset: int = 0,
        limit: int = 20,
        audience: AudienceFilter = "all",
        viewer: Viewer,
    ) -> EpisodeListResult:
        """Newest-first page from the corpus scan, optionally scoped by feed/video/status, and
        for an admin by audience (RFC-138 §6.1).

        Common path (no status filter) maps only the page slice — bounded metadata reads.
        A status filter maps the full filtered set first (O(episodes) reads, acceptable at
        corpus scale; status filtering is an uncommon query in the local-content MVP).
        """
        off = max(0, offset)
        lim = max(1, min(200, limit))
        rows = filter_rows(
            narrowed(cached_catalog(self._root, viewer=viewer), audience, viewer),
            feed_id=feed_id,
            has_video=has_video,
        )

        if status in ("ready", "pending"):
            mapped = [row_to_summary(self._root, r, viewer=viewer) for r in rows]
            mapped = [m for m in mapped if m.status == status]
            return EpisodeListResult(items=mapped[off : off + lim], total=len(mapped))

        page_rows = rows[off : off + lim]
        return EpisodeListResult(
            items=[row_to_summary(self._root, r, viewer=viewer) for r in page_rows],
            total=len(rows),
        )


def get_content_source(app_state: Any, corpus_root: Path) -> ContentSource:
    """Return the configured content source, defaulting to :class:`LocalCorpusSource`.

    A future ``DiscoverySource`` (#1069) can be set on ``app.state.content_source`` to
    override the default without touching the routes.
    """
    configured = getattr(app_state, "content_source", None)
    if configured is not None:
        return cast(ContentSource, configured)
    return LocalCorpusSource(corpus_root)
