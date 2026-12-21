"""GET /api/corpus/binary — serve downloaded podcast artwork.

Anyone but the admin gets only the art the public catalog names, with its downscales (RFC-138 §3):
any other file is the unknown ref's 404, so the route says nothing of what review holds, a show
in review's art and art no served item names yet (a show just added) alike. The admin gets any
file in the store, ``private`` unless it is public art. The rule matches Player's
``/api/app/artwork``.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.catalog_cache import cached_catalog, catalog_token
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.corpus_artwork import (
    art_file,
    art_store_dir,
    CORPUS_ART_REL_PREFIX,
    DERIVED_ART_KINDS,
    derived_art_path,
)

router = APIRouter(tags=["corpus"])

# The admin's copy of art only a show in review uses: kept by that browser alone, never by a shared
# cache that would hand it to someone else.
_PRIVATE = "private, max-age=3600"
_PUBLIC_ART_NS = "corpus_binary_public_art"


def _art_targets(root: Path, viewer: Viewer) -> set[str]:
    """Each art file the viewer's catalog names, with each of its downscales
    (``DERIVED_ART_KINDS``): a downscale is the same picture, and its stem is the original's
    sha256, which anyone holding the show's cover can compute (Player's ninth review,
    2026-12-13)."""
    store = art_store_dir(root)
    found: set[str] = set()
    for row in cached_catalog(root, viewer=viewer):
        for ref in (row.feed_image_local_relpath, row.episode_image_local_relpath):
            if not ref or not (target := art_file(root, ref)):
                continue
            found.add(target)
            for derived in (derived_art_path(root, target, k) for k in DERIVED_ART_KINDS):
                if not derived.is_relative_to(store):
                    continue
                as_ref = f"{CORPUS_ART_REL_PREFIX}/{derived.relative_to(store).as_posix()}"
                if served := art_file(root, as_ref):
                    found.add(served)
    return found


def _public_targets(root: Path) -> frozenset[str]:
    """The art files the public catalog names, built once per catalog token. An allow-list: the
    admin's art less the public's let through art no served item names yet (the fable advisor's
    review, 2026-12-14)."""
    targets: frozenset[str] = perf_cache.get_or_compute(
        _PUBLIC_ART_NS,
        str(root),
        catalog_token(),
        lambda: frozenset(_art_targets(root, Viewer.PUBLIC)),
    )
    return targets


def _safe_artwork_target_str(base: Path, relpath: str) -> str:
    norm = relpath.strip().replace("\\", "/").lstrip("/")
    if not norm.startswith(f"{CORPUS_ART_REL_PREFIX}/"):
        raise HTTPException(status_code=400, detail="Path is not under corpus artwork store.")
    # In the art store (the corpus's, or the assets root's), and no symlink inside it resolving
    # out of it, which FileResponse would follow (review 2026-07-17).
    safe = art_file(base, norm)
    if not safe:
        raise HTTPException(status_code=400, detail="Invalid path.")
    return safe


@router.get("/corpus/binary")
def corpus_binary(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus root (contains .podcast_scraper/corpus-art/).",
    ),
    relpath: str = Query(
        ...,
        description=(
            "POSIX path relative to corpus root; must start with "
            "``.podcast_scraper/corpus-art/``."
        ),
    ),
) -> FileResponse:
    """Return a binary image file from the allowlisted corpus-art subtree."""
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

    target = _safe_artwork_target_str(root, relpath)

    # codeql[py/path-injection] -- target from normpath+startswith in safe_relpath (art_file).
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found.")
    public = target in _public_targets(root)
    if not public and not operator_viewer(request).sees_review:
        raise HTTPException(status_code=404, detail="File not found.")

    media_type, _ = mimetypes.guess_type(os.path.basename(target))
    # codeql[py/path-injection] -- target sanitized above.
    return FileResponse(
        path=target,
        media_type=media_type or "application/octet-stream",
        headers=None if public else {"Cache-Control": _PRIVATE},
    )
