"""GET /api/artifacts — list and load GI/KG JSON artifacts."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import ArtifactListResponse
from podcast_scraper.server.single_flight import single_flight
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["artifacts"])


def _is_under(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _safe_artifact_target(base: Path, artifact_relpath: str) -> Path:
    """Join ``artifact_relpath`` under ``base`` with ``..`` / absolute segments rejected."""
    rel = artifact_relpath.strip().replace("\\", "/")
    if not rel or rel.startswith("/"):
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    segments = [p for p in rel.split("/") if p and p != "."]
    if any(p == ".." for p in segments):
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    # lgtm[py/path-injection] -- basename-only segments; ``base`` is anchor-sanitized.
    target = base.joinpath(*segments).resolve()
    if not _is_under(base, target):
        raise HTTPException(status_code=400, detail="Path escapes corpus root.")
    return target


@router.get("/artifacts", response_model=ArtifactListResponse)
def list_artifacts(
    request: Request,
    path: str = Query(..., description="Corpus output directory to scan."),
    viewer: Viewer = Depends(operator_viewer),
) -> ArtifactListResponse:
    """List the per-episode artifacts under the directory (recursive): ``*.kg.json``, and each
    installed stage's kinds (``*.gi.json`` and ``*.bridge.json`` from the insight stage)."""
    anchor = getattr(request.app.state, "output_dir", None)
    base = resolve_corpus_path_param(path, anchor)
    # Concurrent callers for one corpus share ONE listing (single_flight.py: retries piled up), and
    # the listing is cached until the corpus changes: it now holds every member episode (3,130 on
    # snapshot-prod-20261103, against 289 under the old one-run-per-feed rule), which is the 8.5 s
    # listing of 2026-10-15 again on a cold call.
    return single_flight(  # type: ignore[no-any-return]
        ("artifacts", str(base), viewer.value),
        lambda: perf_cache.get_or_compute(
            "artifact_listing",
            f"{base}|{viewer.value}",
            perf_cache.corpus_mtime(base),
            lambda: _list_artifacts(base, viewer=viewer),
        ),
    )


def _list_artifacts(base: Path, *, viewer: Viewer) -> ArtifactListResponse:
    from podcast_scraper.server.rows_artifacts import listing

    items_listed, hints = listing(base, viewer=viewer)
    listed = sorted(items_listed, key=lambda x: (x.relative_path, x.kind))
    return ArtifactListResponse(path=str(base), artifacts=listed, hints=hints)


@router.get("/artifacts/{artifact_path:path}")
def get_artifact(
    request: Request,
    artifact_path: str,
    path: str = Query(..., description="Corpus output directory (root for relative path)."),
    viewer: Viewer = Depends(operator_viewer),
) -> JSONResponse:
    """Load and return a parsed artifact JSON by path relative to the corpus root."""
    anchor = getattr(request.app.state, "output_dir", None)
    base = resolve_corpus_path_param(path, anchor)
    target = _safe_artifact_target(base, artifact_path)
    from podcast_scraper.server.rows_artifacts import artifact

    data = artifact(base, target.relative_to(base.resolve()).as_posix(), viewer=viewer)
    if data is None:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return JSONResponse(content=data)
