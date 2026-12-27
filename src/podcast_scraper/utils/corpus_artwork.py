"""Download podcast feed/episode artwork into the corpus tree.

Files live under ``<corpus>/.podcast_scraper/corpus-art/sha256/…`` and are served by
``GET /api/corpus/binary`` (allowlisted subtree only). A reference to one is that corpus-relative
path (the ``ref`` of an artwork URL), whichever store holds the file: once the binaries leave the
corpus dir (plan row 14, ``PODCAST_ASSETS_ROOT``) the readers find it in
:func:`art_store_dir`, the one place the setting is read for art.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from podcast_scraper.db.settings import assets_root
from podcast_scraper.rss.downloader import http_get
from podcast_scraper.utils.corpus_walk import corpus_rglob
from podcast_scraper.utils.path_validation import (
    resolves_under_root,
    safe_relpath_under_corpus_root,
)

logger = logging.getLogger(__name__)

# Relative to corpus / output root (POSIX).
CORPUS_ART_REL_PREFIX = ".podcast_scraper/corpus-art"
#: The art store's directory under the assets root (``db import-assets`` copies it there).
ASSETS_ART_DIR = "corpus-art"


def art_store_dir(corpus_root: Path) -> Path:
    """The art store the readers serve: ``<PODCAST_ASSETS_ROOT>/corpus-art`` when the setting is
    set, else the corpus's own ``.podcast_scraper/corpus-art``."""
    placed = assets_root()
    if placed is not None:
        return placed / ASSETS_ART_DIR
    return Path(corpus_root) / CORPUS_ART_REL_PREFIX


def art_ref(asset_path: Optional[str]) -> Optional[str]:
    """The art ref (the corpus-relative path an artwork URL carries) of an ``assets.path`` in
    the art store (``corpus-art/<rest>``); ``None`` for anything else."""
    prefix = f"{ASSETS_ART_DIR}/"
    if not asset_path or not asset_path.startswith(prefix):
        return None
    return f"{CORPUS_ART_REL_PREFIX}/{asset_path[len(prefix):]}"


def art_file(corpus_root: Path, ref: str) -> Optional[str]:
    """The file an art ref (``.podcast_scraper/corpus-art/<rest>``) names in :func:`art_store_dir`,
    or ``None`` for a ref outside the store: no ``..``, nothing absolute, and no symlink inside the
    store that resolves out of it. Whether the file exists is the caller's question."""
    norm = (ref or "").strip().replace("\\", "/").lstrip("/")
    prefix = f"{CORPUS_ART_REL_PREFIX}/"
    if not norm.startswith(prefix):
        return None
    store = art_store_dir(corpus_root)
    target = safe_relpath_under_corpus_root(store, norm[len(prefix) :])
    if not target or not resolves_under_root(target, store):
        return None
    return target


# Podcast cover images; reject HTML error pages and runaway responses. 32 MB, not 8 (2026-10-08):
# originals are stored in full by design, and one show's 3000x3000 PNG cover is 11.9 MB — at 8 MB it
# was never stored, so the app fell back to the feed host's URL and every phone downloaded the
# 11.9 MB file to show it in a 116 px tile (no thumbnail can exist for art we do not store).
_MAX_ARTWORK_BYTES = 32 * 1024 * 1024


def _guess_extension(content_type: str, url: str) -> str:
    ct = (content_type or "").lower().split(";")[0].strip()
    if "jpeg" in ct or ct == "image/jpg":
        return ".jpg"
    if "png" in ct:
        return ".png"
    if "webp" in ct:
        return ".webp"
    if "gif" in ct:
        return ".gif"
    path = urlparse(url).path.lower()
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        if path.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    return ".bin"


def _is_probably_image(body_head: bytes, content_type: str) -> bool:
    if len(body_head) < 3:
        return False
    if body_head.startswith(b"\xff\xd8\xff"):
        return True
    if body_head.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if len(body_head) >= 12 and body_head.startswith(b"RIFF") and body_head[8:12] == b"WEBP":
        return True
    if body_head.startswith(b"GIF87a") or body_head.startswith(b"GIF89a"):
        return True
    ct = (content_type or "").lower()
    return ct.startswith("image/")


def download_podcast_artwork(
    url: str,
    corpus_root: Path,
    *,
    user_agent: str,
    timeout: int,
    max_bytes: int = _MAX_ARTWORK_BYTES,
) -> Optional[str]:
    """Download image bytes into the corpus art store; return POSIX relpath or None."""

    normalized = (url or "").strip()
    if not normalized.startswith(("http://", "https://")):
        return None

    body, ctype = http_get(normalized, user_agent, timeout)
    if not body or len(body) > max_bytes:
        if body and len(body) > max_bytes:
            logger.debug("Artwork too large (%d bytes), skipping", len(body))
        return None

    if not _is_probably_image(body[: min(len(body), 32)], ctype or ""):
        logger.debug("Response does not look like an image, skipping artwork")
        return None

    digest = hashlib.sha256(body).hexdigest()
    ext = _guess_extension(ctype or "", normalized)
    rel_dir = f"{CORPUS_ART_REL_PREFIX}/sha256/{digest[:2]}/{digest[2:4]}"
    fname = f"{digest}{ext}"
    rel_posix = f"{rel_dir}/{fname}".replace("\\", "/")
    # Into the art store the readers serve: the corpus's, or the assets root's once the binaries
    # live outside the corpus dir (plan row 14); the ref is the same either way.
    dest_str = art_file(corpus_root, rel_posix)
    if not dest_str:
        return None
    dest_parent = os.path.dirname(dest_str)
    try:
        os.makedirs(dest_parent, exist_ok=True)
    except OSError as exc:
        logger.warning("Could not create artwork dir %s: %s", dest_parent, exc)
        return None

    if not (os.path.isfile(dest_str) and os.path.getsize(dest_str) > 0):
        try:
            with open(dest_str, "wb") as fh:
                fh.write(body)
        except OSError as exc:
            logger.warning("Could not write artwork %s: %s", dest_str, exc)
            return None
    # The serving API mounts the corpus READ-ONLY, so a downscale it cannot find is never made
    # there: it serves the full image instead (measured on prod, 200 KB for a 320px slot). The
    # writer has write access — make both now. Best effort: a missing one only costs bytes.
    write_small(Path(corpus_root), dest_str)
    write_thumbnail(Path(corpus_root), dest_str)
    write_medium(Path(corpus_root), dest_str)
    return rel_posix


#: Longest edge of a queue-row cover (``size=small``): a 56 CSS px row at 3x (infra#184 item 2),
#: where a 320px thumbnail was drawn at about 52 px.
SMALL_MAX_PX = 168

#: Longest edge of a list/card thumbnail (served by ``GET /api/app/artwork?size=thumb``).
THUMB_MAX_PX = 320

#: Longest edge of the player-sized image (``size=medium``): the hero is ~400 CSS px wide, so
#: 1024 covers a 2.5x screen. Originals run to 3000², ~36 MB once a phone decodes them, and
#: Android's WebView went blank under that load (2026-10-08, Pixel 8, build 1.0.2).
MEDIUM_MAX_PX = 1024

#: Every downscale of an original, each at ``corpus-art/derived/<kind>/<stem>.jpg``. A reader that
#: screens art (the binary route's review screen, Player's guard) reads this list, so a new kind
#: is screened once it is added here (database, 2026-12-13).
DERIVED_ART_KINDS: Tuple[str, ...] = ("thumb", "medium", "small")

#: Each kind's longest edge.
DERIVED_ART_MAX_PX: Dict[str, int] = {
    "small": SMALL_MAX_PX,
    "thumb": THUMB_MAX_PX,
    "medium": MEDIUM_MAX_PX,
}


def _derived_path(corpus_root: Path, original_abs: str, kind: str) -> Path:
    # Beside the original, in whichever store holds it: the pipeline writes into the corpus's
    # store (and its downscales with it) until the writer registers assets (row 17), the readers
    # serve the assets root's.
    if kind not in DERIVED_ART_KINDS:
        raise ValueError(f"downscale kind {kind!r} is not in DERIVED_ART_KINDS")
    store = art_store_dir(corpus_root)
    if not resolves_under_root(original_abs, store):
        store = Path(corpus_root) / CORPUS_ART_REL_PREFIX
    stem = os.path.splitext(os.path.basename(original_abs))[0]
    return store / "derived" / kind / f"{stem}.jpg"


def _write_derived(corpus_root: Path, original_abs: str, kind: str, max_px: int) -> bool:
    dst = _derived_path(corpus_root, original_abs, kind)
    if dst.is_file():
        return True
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        from PIL import Image

        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(original_abs) as im:
            img = im.convert("RGB") if im.mode not in ("RGB", "L") else im
            img.thumbnail((max_px, max_px))
            img.save(tmp, format="JPEG", quality=85, optimize=True)
        os.replace(tmp, dst)
        return True
    except Exception as exc:  # noqa: BLE001 - undecodable / unwritable -> the original is served
        logger.debug("%s not written for %s: %s", kind, original_abs, exc)
        # A half-written downscale is never left where a later run or a reader could find it.
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def derived_art_path(corpus_root: Path, original_abs: str, kind: str) -> Path:
    """Where the *kind* downscale of *original_abs* lives, for a kind in
    :data:`DERIVED_ART_KINDS` (any other raises ``ValueError``)."""
    return _derived_path(corpus_root, original_abs, kind)


def thumbnail_path(corpus_root: Path, original_abs: str) -> Path:
    """Where the thumbnail of *original_abs* lives: ``corpus-art/derived/thumb/<stem>.jpg``."""
    return _derived_path(corpus_root, original_abs, "thumb")


def write_thumbnail(corpus_root: Path, original_abs: str) -> bool:
    """Make the thumbnail for *original_abs* if it is missing. ``True`` when it exists after."""
    return _write_derived(corpus_root, original_abs, "thumb", THUMB_MAX_PX)


def write_small(corpus_root: Path, original_abs: str) -> bool:
    """Make the queue-row copy if it is missing (never upscaled). ``True`` when it exists."""
    return _write_derived(corpus_root, original_abs, "small", SMALL_MAX_PX)


def medium_path(corpus_root: Path, original_abs: str) -> Path:
    """Where the player-sized copy lives: ``corpus-art/derived/medium/<stem>.jpg``."""
    return _derived_path(corpus_root, original_abs, "medium")


def write_medium(corpus_root: Path, original_abs: str) -> bool:
    """Make the player-sized copy if it is missing (never upscaled). ``True`` when it exists."""
    return _write_derived(corpus_root, original_abs, "medium", MEDIUM_MAX_PX)


@dataclass
class DownscaleCounts:
    """What a backfill of one downscale kind saw and did over the art store."""

    originals: int = 0
    present: int = 0
    to_write: int = 0
    written: int = 0
    unreadable: List[str] = field(default_factory=list)


def stored_originals(store: Path) -> List[Path]:
    """Every original in the art store's content-addressed tree (``<store>/sha256/``), by path."""
    tree = Path(store) / "sha256"
    if not tree.is_dir():
        return []
    return sorted(p for p in corpus_rglob(tree, "*") if p.is_file() and not p.name.endswith(".tmp"))


def backfill_downscales(corpus_root: Path, kind: str, *, dry_run: bool) -> DownscaleCounts:
    """Write the missing *kind* downscale of every original in the art store the readers serve
    (:func:`art_store_dir`), each atomically; a dry run writes nothing and opens each missing
    one's original to count what could not be written. Idempotent: a downscale present is never
    rewritten, so a second run writes nothing."""
    if kind not in DERIVED_ART_KINDS:
        raise ValueError(f"downscale kind {kind!r} is not in DERIVED_ART_KINDS")
    counts = DownscaleCounts()
    for original in stored_originals(art_store_dir(corpus_root)):
        counts.originals += 1
        if _derived_path(corpus_root, str(original), kind).is_file():
            counts.present += 1
            continue
        if dry_run:
            if _decodes(original):
                counts.to_write += 1
            else:
                counts.unreadable.append(str(original))
        elif _write_derived(corpus_root, str(original), kind, DERIVED_ART_MAX_PX[kind]):
            counts.written += 1
        else:
            counts.unreadable.append(str(original))
    return counts


def _decodes(original: Path) -> bool:
    try:
        from PIL import Image

        with Image.open(original) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001 - any decode failure: the original is served, as today
        return False
