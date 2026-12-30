"""Consumer artwork serving + URL helpers (#1078 follow-up).

The consumer app serves the podcast art **we already downloaded at ingest** (into the
corpus-art store) — it never re-fetches graphics from the origin host at request time. This
is the deliberate counterpart to *bridge-never-rehost* for audio: audio is the large,
licensed product we stream from origin every play; cover art is a small promotional asset
that every player caches, so we store it once and serve our copy, cached hard.

Four sizes, all from the local original (we downscale, never upscale):

- ``small`` — a ≤168px downscale for queue rows (56 CSS px at 3x, infra#184 item 2).
- ``thumb`` — a ≤320px downscale for every list, card and tile.
- ``medium`` — a ≤1024px downscale for the Player's hero, the lock screen and offline copies.
- ``large`` — the original bytes. No consumer screen asks for it: originals run to 3000², which a
  phone decodes to ~36 MB, and Android's WebView stopped drawing under that load (2026-10-08).

Downscales live under ``corpus-art/derived/<kind>/`` (content-addressed → immutable). The writer
makes them; the API mounts the corpus read-only, so a missing one falls back to the original
(a missing ``small``, to the thumb).

URLs are content-addressed (sha256 store), so responses carry ``immutable`` cache headers
and the browser + PWA service worker keep them on-device after the first fetch.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from urllib.parse import quote

from podcast_scraper.utils.corpus_artwork import (
    art_file,
    derived_art_path,
    medium_path,
    thumbnail_path,
    write_medium,
    write_small,
    write_thumbnail,
)

logger = logging.getLogger(__name__)


def artwork_url(relpath: str | None, size: str = "thumb") -> str | None:
    """Build the consumer artwork URL for a corpus-relative art path, or ``None``.

    ``size`` is ``small`` (queue rows), ``thumb`` (lists/cards) or ``medium`` (player). Returns
    ``None`` when there is no local art, so callers fall back to the remote feed image URL.
    """
    if not relpath or not str(relpath).strip():
        return None
    return f"/api/app/artwork?ref={quote(str(relpath), safe='')}&size={size}"


def safe_artwork_target(corpus_root: Path, relpath: str) -> str | None:
    """Resolve ``relpath`` to an absolute path inside the art store (``art_store_dir``: the
    corpus's, or the assets root's), or ``None``.

    ``None`` means the path is not under the allowlisted artwork subtree (caller → 400). A symlink
    inside the store that resolves out of it is ``None`` too (``art_file``, 2026-07-17's guard).
    """
    return art_file(corpus_root, relpath)


def _thumb_target(corpus_root: Path, original_abs: str) -> str:
    """Derived-cache path for the thumbnail of ``original_abs`` (always under derived/thumb)."""
    return os.path.normpath(str(thumbnail_path(corpus_root, original_abs)))


def ensure_thumbnail(corpus_root: Path, original_abs: str) -> tuple[str, str]:
    """Return ``(path, media_type)`` for the thumbnail; generate+cache it on first request.

    Falls back to ``(original_abs, guessed_type)`` when Pillow is missing, the image can't be
    decoded, or the derived cache can't be written (e.g. a read-only corpus).
    """
    dst = _thumb_target(corpus_root, original_abs)
    if os.path.isfile(dst) or write_thumbnail(corpus_root, original_abs):
        return dst, "image/jpeg"
    return _original(original_abs)


def ensure_small(corpus_root: Path, original_abs: str) -> tuple[str, str]:
    """Return ``(path, media_type)`` for the queue-row copy (≤168px). Without one (a read-only
    corpus before its backfill) it is the thumbnail, the next size up, not the original."""
    dst = os.path.normpath(str(derived_art_path(corpus_root, original_abs, "small")))
    if os.path.isfile(dst) or write_small(corpus_root, original_abs):
        return dst, "image/jpeg"
    return ensure_thumbnail(corpus_root, original_abs)


def ensure_medium(corpus_root: Path, original_abs: str) -> tuple[str, str]:
    """Return ``(path, media_type)`` for the player-sized copy, with the same fallback."""
    dst = os.path.normpath(str(medium_path(corpus_root, original_abs)))
    if os.path.isfile(dst) or write_medium(corpus_root, original_abs):
        return dst, "image/jpeg"
    return _original(original_abs)


def _original(original_abs: str) -> tuple[str, str]:
    import mimetypes

    media_type, _ = mimetypes.guess_type(os.path.basename(original_abs))
    return original_abs, media_type or "application/octet-stream"
