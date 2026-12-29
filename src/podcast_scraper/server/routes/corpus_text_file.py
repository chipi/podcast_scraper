"""GET /api/corpus/text-file — inline transcript-oriented files, read from the corpus rows.

Includes plain text (``.txt``, ``.md``, captions) and ``.json`` transcript artifacts —
the raw transcript, the ad-free processing base (``*.adfree.txt`` /
``*.adfree.segments.json`` / ``*.adfree.admap.json``, #974), and the summarization-cleaned
``*.cleaned.txt`` (``rows_transcript_files``).
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.rows_transcript_files import rows_text_file
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["corpus"])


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
    served = rows_text_file(root, norm, viewer=viewer, shown=shown)
    if served is None:
        raise HTTPException(status_code=404, detail="File not found.")
    content, media_type = served
    return Response(content=content, media_type=media_type)
