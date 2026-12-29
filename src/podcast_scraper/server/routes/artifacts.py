"""GET /api/artifacts — list and load GI/KG JSON artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import cast, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from podcast_scraper import perf_cache
from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.news_items import is_news_item_file, news_kg_item_id
from podcast_scraper.search.corpus_scope import episode_artifact_kinds, member_episode_artifacts
from podcast_scraper.server.corpus_catalog import publish_calendar_date_for_artifact_listing
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import ArtifactItem, ArtifactListResponse
from podcast_scraper.server.single_flight import single_flight
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.corpus_episode_paths import corpus_search_parent_hint
from podcast_scraper.utils.corpus_walk import corpus_files_with_suffixes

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


def _mtime_utc_iso(st_mtime: float) -> str:
    dt = datetime.fromtimestamp(st_mtime, tz=timezone.utc).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


def _kind_for_suffix(name: str) -> Literal["gi", "kg", "bridge"] | None:
    """The artifact kind of *name*, among the kinds public and the installed stages write."""
    for kind, suffix in episode_artifact_kinds():
        if name.endswith(suffix):
            return cast(Literal["gi", "kg", "bridge"], kind)
    return None


def _suffixes() -> tuple[str, ...]:
    return tuple(suffix for _kind, suffix in episode_artifact_kinds())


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
    if corpus_served_from_rows():
        from podcast_scraper.server.rows_artifacts import listing

        items_listed, hints = listing(base, viewer=viewer)
        listed = sorted(items_listed, key=lambda x: (x.relative_path, x.kind))
        return ArtifactListResponse(path=str(base), artifacts=listed, hints=hints)
    # One walk for every kind, then the membership filter BEFORE any per-file work, so a
    # superseded copy never costs a publish date (2026-10-15: a date for each of 9,531 files).
    found: dict[str, Path] = {}
    for p in corpus_files_with_suffixes(base, _suffixes()):
        try:
            found.setdefault(p.relative_to(base).as_posix(), p)
        except ValueError:
            continue
    members = set(member_episode_artifacts(base, list(found.values())))
    items: list[ArtifactItem] = []
    for rel, p in found.items():
        kind = _kind_for_suffix(p.name)
        if p not in members or kind is None or not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        items.append(
            ArtifactItem(
                name=p.name,
                relative_path=rel,
                kind=kind,
                size_bytes=int(st.st_size),
                mtime_utc=_mtime_utc_iso(st.st_mtime),
                publish_date=publish_calendar_date_for_artifact_listing(
                    base, rel, float(st.st_mtime)
                ),
            )
        )
    items.sort(key=lambda x: (x.relative_path, x.kind))
    hints = corpus_search_parent_hint(base)
    return ArtifactListResponse(path=str(base), artifacts=items, hints=hints)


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
    if corpus_served_from_rows():
        from podcast_scraper.server.rows_artifacts import artifact

        data = artifact(base, target.relative_to(base.resolve()).as_posix(), viewer=viewer)
        if data is None:
            raise HTTPException(status_code=404, detail="Artifact not found.")
        return JSONResponse(content=data)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    # A news item's files are never served here (RFC-134 §10), except the KG of an item served now
    # (its current copy, not this file's run): the graph's expand draws article nodes from it.
    if is_news_item_file(target, base):
        from podcast_scraper.server.news_access import cached_served_items

        item_id = news_kg_item_id(target)
        served = {i["item_id"] for i in cached_served_items(base, viewer=viewer)}
        if not item_id or item_id not in served:
            raise HTTPException(status_code=404, detail="Artifact not found.")
    if _kind_for_suffix(target.name) is None:
        raise HTTPException(
            status_code=400,
            detail="Not an artifact file (" + ", ".join(_suffixes()) + ").",
        )
    try:
        # lgtm[py/path-injection] -- ``target`` built only under anchor-sanitized ``base``.
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
    return JSONResponse(content=data)
