"""GET /api/corpus/text-file — inline transcript-oriented files under corpus root.

Includes plain text (``.txt``, ``.md``, captions) and ``.json`` transcript artifacts —
the raw transcript, the ad-free processing base (``*.adfree.txt`` /
``*.adfree.segments.json`` / ``*.adfree.admap.json``, #974), and the summarization-cleaned
``*.cleaned.txt``. Missing-file fallbacks: a requested ``*.adfree.txt`` degrades to the raw
``*.txt``, and a raw ``*.txt`` degrades to ``*.cleaned.txt`` (and vice-versa).
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.news_items import is_news_item_file
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.rows_transcript_files import rows_text_file
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.path_validation import (
    normpath_if_under_root,
    resolves_under_root,
    safe_relpath_under_corpus_root,
    safe_resolve_directory,
)

router = APIRouter(tags=["corpus"])

_ALLOWED_SUFFIXES = (".txt", ".md", ".vtt", ".srt", ".json")


#: Never served: the speakers diagnostics sidecar holds per-voice embeddings (voiceprints,
#: biometric data kept for cross-episode voice identity,
#: docs/wip/VOICE-IDENTITY-DESIGN-2026-10-12.md) and the roster's raw candidate lists. Nothing in
#: the viewer or the player reads it from here.
_NEVER_SERVED_SUFFIXES = (".speakers.diagnostics.json",)


def _suffix_allowed(name: str) -> bool:
    lower = name.lower()
    if any(lower.endswith(s) for s in _NEVER_SERVED_SUFFIXES):
        return False
    return any(lower.endswith(s) for s in _ALLOWED_SUFFIXES)


def _inline_media_type(basename: str) -> str:
    lower = basename.lower()
    if lower.endswith(".json"):
        return "application/json; charset=utf-8"
    return "text/plain; charset=utf-8"


def _cleaned_txt_fallback_relpath(norm: str) -> str | None:
    """Map ``.../foo.txt`` to ``.../foo.cleaned.txt`` (skip if already ``*.cleaned.txt``)."""
    p = Path(norm)
    if p.suffix.lower() != ".txt":
        return None
    if p.name.lower().endswith(".cleaned.txt"):
        return None
    cleaned = p.with_name(f"{p.stem}.cleaned.txt")
    return str(cleaned).replace("\\", "/")


def _raw_txt_from_cleaned_relpath(norm: str) -> str | None:
    """Map ``.../foo.cleaned.txt`` to ``.../foo.txt`` when only the raw transcript exists."""
    p = Path(norm)
    name = p.name
    if not name.lower().endswith(".cleaned.txt"):
        return None
    raw_name = f"{name[: -len('.cleaned.txt')]}.txt"
    return str(p.with_name(raw_name)).replace("\\", "/")


def _raw_txt_from_adfree_relpath(norm: str) -> str | None:
    """Map ``.../foo.adfree.txt`` to ``.../foo.txt`` (#974).

    GI ``transcript_ref`` points at the ad-free base when it was produced; on a
    pre-#974 corpus (or one with ``save_adfree_transcript`` disabled) only the raw
    ``.txt`` exists, so degrade gracefully to it instead of 404ing.
    """
    p = Path(norm)
    name = p.name
    if not name.lower().endswith(".adfree.txt"):
        return None
    raw_name = f"{name[: -len('.adfree.txt')]}.txt"
    return str(p.with_name(raw_name)).replace("\\", "/")


def _resolve_readable_file_under_corpus(root: Path, norm: str) -> tuple[str, str] | None:
    """Return ``(absolute_path, basename)`` for an allowed file under *root*, or ``None``.

    If the requested path is missing but looks like a raw Whisper ``.txt``, tries the
    sibling ``.cleaned.txt`` produced when ``save_cleaned_transcript`` is enabled (metadata
    and GI ``transcript_ref`` often still point at the raw path).

    *root* must already be ``safe_resolve_directory`` output (caller responsibility).
    """
    root_s = os.path.normpath(str(root))

    safe = safe_relpath_under_corpus_root(root, norm)
    verified = normpath_if_under_root(safe, root_s) if safe else None
    if not verified:
        return None
    basename = os.path.basename(verified)
    if not _suffix_allowed(basename):
        return None
    # codeql[py/path-injection] -- verified from normpath_if_under_root(safe, root_s).
    if os.path.isfile(verified):
        return verified, basename

    # #974: a `.adfree.txt` reference with no ad-free base on disk degrades to the raw
    # `.txt`. Resolve the raw path through this same function (it re-validates the path and
    # also picks up the raw's own `.cleaned.txt` fallback) rather than re-deriving a path
    # expression here. The mapped path never ends in `.adfree.txt`, so the recursion is
    # bounded to one level.
    adfree_raw_norm = _raw_txt_from_adfree_relpath(norm)
    if adfree_raw_norm is not None:
        resolved = _resolve_readable_file_under_corpus(root, adfree_raw_norm)
        if resolved is not None:
            return resolved

    alt_norm = _cleaned_txt_fallback_relpath(norm)
    if alt_norm is not None:
        safe_alt = safe_relpath_under_corpus_root(root, alt_norm)
        verified_alt = normpath_if_under_root(safe_alt, root_s) if safe_alt else None
        if verified_alt:
            alt_base = os.path.basename(verified_alt)
            # codeql[py/path-injection] -- verified_alt from normpath_if_under_root
            # (safe_alt, root_s).
            if _suffix_allowed(alt_base) and os.path.isfile(verified_alt):
                return verified_alt, alt_base

    raw_norm = _raw_txt_from_cleaned_relpath(norm)
    if raw_norm is None:
        return None
    safe_raw = safe_relpath_under_corpus_root(root, raw_norm)
    verified_raw = normpath_if_under_root(safe_raw, root_s) if safe_raw else None
    if not verified_raw:
        return None
    raw_base = os.path.basename(verified_raw)
    if not _suffix_allowed(raw_base):
        return None
    # codeql[py/path-injection] -- verified_raw from normpath_if_under_root(safe_raw, root_s).
    if os.path.isfile(verified_raw):
        return verified_raw, raw_base
    return None


@router.get("/corpus/text-file")
def corpus_text_file(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus root directory (contains transcript paths relative to this root).",
    ),
    relpath: str = Query(
        ...,
        description="File path relative to corpus root (POSIX). Must end with a text suffix.",
    ),
    shown: bool = Query(
        default=False,
        description=(
            "A transcript body with each turn label written as its speaker is shown (the plain "
            "tab). Default: the stored body, whose offsets quote highlights are measured on."
        ),
    ),
    viewer: Viewer = Depends(operator_viewer),
) -> Response:
    """Return a small text-oriented file for browser viewing (transcript, captions, notes)."""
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

    norm = relpath.strip().replace("\\", "/").lstrip("/")
    if not norm:
        raise HTTPException(status_code=400, detail="relpath is required.")
    if corpus_served_from_rows():
        served = rows_text_file(root, norm, viewer=viewer, shown=shown)
        if served is None:
            raise HTTPException(status_code=404, detail="File not found.")
        content, media_type = served
        return Response(content=content, media_type=media_type)

    root_sd = safe_resolve_directory(root)
    if root_sd is None:
        raise HTTPException(status_code=400, detail="Invalid corpus path.")
    root = root_sd

    safe = safe_relpath_under_corpus_root(root, norm)
    if not safe:
        raise HTTPException(status_code=400, detail="Invalid path.")

    req_basename = os.path.basename(safe)
    if not _suffix_allowed(req_basename):
        raise HTTPException(
            status_code=400,
            detail="Only .txt, .md, .vtt, .srt, and .json files are allowed.",
        )

    resolved = _resolve_readable_file_under_corpus(root, norm)
    if resolved is None:
        raise HTTPException(status_code=404, detail="File not found.")

    safe_file, basename = resolved

    root_s = os.path.normpath(str(root))
    verified_path = normpath_if_under_root(safe_file, root_s)
    if not verified_path:
        raise HTTPException(status_code=400, detail="Invalid path.")

    # Symlink-escape guard (review 2026-07-17): normpath_if_under_root is
    # string-level; a symlink inside the corpus (e.g. a .json pointing at host
    # secrets) would pass it but FileResponse would follow it. Reject if it
    # resolves outside the corpus root.
    if not resolves_under_root(verified_path, root_s):
        raise HTTPException(status_code=400, detail="Invalid path.")
    if is_news_item_file(verified_path, root_s):
        raise HTTPException(status_code=404, detail="File not found.")

    # codeql[py/path-injection] -- verified_path from normpath_if_under_root(safe_file, root_s).
    return FileResponse(
        path=verified_path,
        media_type=_inline_media_type(basename),
        filename=basename,
        content_disposition_type="inline",
    )
