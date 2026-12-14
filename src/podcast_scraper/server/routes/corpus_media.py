"""GET and HEAD /api/corpus/media — serve persisted episode audio from a ``media/`` directory.

Anyone but the admin gets media only under a feed directory a public show's items live in
(RFC-138 §3): any other path, a show in review's or a show no served item names yet, is the
unknown ref's 404, so the route says nothing of what review holds (the fable advisor's router
sweep, 2026-12-14). A show's audience is its items', so its feed directory is one audience.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.public_scope import public_scope
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.corpus_media import CORPUS_MEDIA_DIR
from podcast_scraper.utils.path_validation import (
    normpath_if_under_root,
    safe_relpath_under_corpus_root,
    safe_resolve_directory,
)

router = APIRouter(tags=["corpus"])

_ALLOWED_SUFFIXES = (".mp3", ".m4a", ".wav", ".ogg", ".opus", ".aac", ".flac", ".webm")


def _suffix_allowed(name: str) -> bool:
    lower = name.lower()
    return any(lower.endswith(s) for s in _ALLOWED_SUFFIXES)


def _within_root_realpath(path: str, root_s: str) -> bool:
    """True if ``path`` resolves (following symlinks) to inside ``root_s``.

    Closes the in-corpus symlink-follow gap: the string normpath guards above
    don't catch a symlink *inside* ``media/`` that points outside the corpus.
    """
    real = os.path.realpath(path)
    root_real = os.path.realpath(root_s)
    return real == root_real or real.startswith(root_real + os.sep)


def _resolve_existing_media(verified: str, root_s: str) -> str | None:
    """Return an existing media file for ``verified``, trying sibling extensions.

    The viewer derives ``media/<stem>.mp3`` as a hint but the persisted file keeps
    its source extension (often ``.m4a``). Try the same confined stem with every
    allowed extension; each candidate is re-verified under the corpus root (string
    *and* realpath) so the fallback cannot escape the ``media/`` subtree.
    """
    stem, _ext = os.path.splitext(verified)
    candidates = [verified, *[stem + ext for ext in _ALLOWED_SUFFIXES]]
    for candidate in candidates:
        confined = normpath_if_under_root(candidate, root_s)
        if confined and os.path.isfile(confined) and _within_root_realpath(confined, root_s):
            return confined
    return None


def _safe_media_target_str(base: Path, relpath: str) -> str:
    norm = relpath.strip().replace("\\", "/").lstrip("/")
    # A media/ directory anywhere above the file: the corpus root's, or a run's on a multi-feed
    # corpus (feeds/<feed>/run_<id>/media/). ``..`` is refused by safe_relpath_under_corpus_root.
    if CORPUS_MEDIA_DIR not in norm.split("/")[:-1]:
        raise HTTPException(status_code=400, detail="Path is not under corpus media store.")
    safe = safe_relpath_under_corpus_root(base, norm)
    if not safe:
        raise HTTPException(status_code=400, detail="Invalid path.")
    basename = os.path.basename(safe)
    if not _suffix_allowed(basename):
        raise HTTPException(status_code=400, detail="Unsupported media file type.")
    return safe


# HEAD too: Studio's transcript dialog probes before it shows the player.
@router.api_route("/corpus/media", methods=["GET", "HEAD"])
def corpus_media(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus root (run directory containing ``media/``).",
    ),
    relpath: str = Query(
        ...,
        description="POSIX path relative to corpus root, inside a ``media/`` directory.",
    ),
) -> FileResponse:
    """Return episode audio from the allowlisted ``media/`` subtree."""
    anchor = getattr(request.app.state, "output_dir", None)
    if path is not None and str(path).strip():
        root = resolve_corpus_path_param(path, anchor)
    elif anchor is not None:
        root = Path(anchor).expanduser().resolve()
    else:
        raise HTTPException(
            status_code=400,
            detail="path query parameter is required when the server has no default output_dir.",
        )

    target = _safe_media_target_str(root, relpath)
    if not operator_viewer(request).sees_review and not public_scope(root).holds_path(relpath):
        raise HTTPException(status_code=404, detail="File not found.")

    root_sd = safe_resolve_directory(root)
    if root_sd is None:
        raise HTTPException(status_code=400, detail="Invalid corpus path.")
    root_s = os.path.normpath(str(root_sd))
    verified = normpath_if_under_root(target, root_s)
    if not verified:
        raise HTTPException(status_code=400, detail="Invalid path.")

    # codeql[py/path-injection] -- resolved from normpath_if_under_root(... , root_s).
    resolved = _resolve_existing_media(verified, root_s)
    if not resolved:
        raise HTTPException(status_code=404, detail="File not found.")

    media_type, _ = mimetypes.guess_type(os.path.basename(resolved))
    # codeql[py/path-injection] -- resolved from normpath_if_under_root(... , root_s).
    # Starlette's FileResponse sets Accept-Ranges: bytes and serves 206 ranges itself.
    return FileResponse(
        path=resolved,
        media_type=media_type or "application/octet-stream",
    )
