"""Served from rows, the viewer graph's per-episode artifacts (``GET /api/artifacts``).

The rows keep no file. A catalog episode's ``kg_relative_path``, ``gi_relative_path`` and
``bridge_relative_path`` name its artifacts, each of a kind the item has and that is installed
(``corpus_scope.episode_artifact_kinds``: the KG always, GI and bridge with the insight stage, as
the files' listing finds them). A read rebuilds the KG (``db.artifacts_from_rows.kg_from_rows``)
or the GI (``gi_from_rows``, the shown insights, as every serving read) from rows, and gives the
bridge as its ``item_sidecars`` row holds the file. A served news item's KG is read the same way
at its ``news_items.rows_metadata_relative_path`` with ``.kg.json``, where the graph's expand asks
for it; a withheld item's is not. The listing is the catalog's, nothing built:
``size_bytes`` is 0 (no file has a size), ``mtime_utc`` the item row's last write.
"""

from __future__ import annotations

from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from podcast_scraper.content_types import PODCAST_EPISODE, type_label
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.schemas import ArtifactItem

Kind = Literal["kg", "gi", "bridge"]

#: The most items of one catalogued type other than podcasts the listing names, newest first: the
#: one response that carries every item to the browser. Counted per type, so a large type takes
#: nothing from another; an item past it is still read by its path.
LISTED_PER_TYPE = 2000


def _artifacts(root: Path, *, viewer: Viewer) -> Dict[str, Tuple[Kind, int, Any]]:
    """Each served artifact's relpath: its kind, item id and catalog row."""
    from podcast_scraper.search.corpus_scope import episode_artifact_kinds
    from podcast_scraper.server.catalog_cache import studio_catalog

    installed = {kind for kind, _suffix in episode_artifact_kinds()}
    out: Dict[str, Tuple[Kind, int, Any]] = {}
    for r in studio_catalog(root, viewer=viewer):
        if r.item_id is None:
            continue
        kinds: Tuple[Tuple[Kind, bool, Optional[str]], ...] = (
            ("kg", r.has_kg, r.kg_relative_path),
            ("gi", r.has_gi, r.gi_relative_path),
            ("bridge", r.has_bridge, r.bridge_relative_path),
        )
        for kind, has, rel in kinds:
            if has and rel and kind in installed:
                out[rel] = (kind, r.item_id, r)
    return out


def artifact(root: Path, relpath: str, *, viewer: Viewer) -> Optional[Dict[str, Any]]:
    """The artifact ``relpath`` names, from rows; None when no served episode has one there."""
    from sqlalchemy import select

    from podcast_scraper.db import artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import item_sidecars

    found = _artifacts(root, viewer=viewer).get(relpath)
    if found is None:
        from podcast_scraper.server.news_access import served_kg_row_id

        news_id = served_kg_row_id(root, relpath, viewer=viewer)
        if news_id is None:
            return None
        with read_connection(corpus_ro_engine()) as conn:
            return artifacts_from_rows.kg_from_rows(conn, news_id)
    kind, item_id, _row = found
    with read_connection(corpus_ro_engine()) as conn:
        if kind == "kg":
            return artifacts_from_rows.kg_from_rows(conn, item_id)
        if kind == "gi":
            return artifacts_from_rows.gi_from_rows(conn, item_id, viewer=viewer)
        body = conn.execute(
            select(item_sidecars.c.body).where(
                item_sidecars.c.item_id == item_id, item_sidecars.c.kind == "bridge"
            )
        ).scalar_one_or_none()
    return body if isinstance(body, dict) else None


def _capped(
    found: Dict[str, Tuple[Kind, int, Any]],
) -> Tuple[Dict[str, Tuple[Kind, int, Any]], List[str]]:
    """``found`` with at most :data:`LISTED_PER_TYPE` items of each type but podcasts (the
    catalog gives each type newest first), and a hint for each type cut."""
    taken: Dict[str, set[int]] = {}
    held: Dict[str, set[int]] = {}
    out: Dict[str, Tuple[Kind, int, Any]] = {}
    for rel, (kind, item_id, r) in found.items():
        if r.content_type != PODCAST_EPISODE:
            held.setdefault(r.content_type, set()).add(item_id)
            mine = taken.setdefault(r.content_type, set())
            if item_id not in mine and len(mine) >= LISTED_PER_TYPE:
                continue
            mine.add(item_id)
        out[rel] = (kind, item_id, r)
    hints = [
        f"{type_label(name)}: the newest {len(taken[name])} of {len(ids)} items are listed."
        for name, ids in sorted(held.items())
        if len(ids) > len(taken[name])
    ]
    return out, hints


def listing(root: Path, *, viewer: Viewer) -> Tuple[List[ArtifactItem], List[str]]:
    """Each served item's artifacts, as the listing gives a file, from Studio's catalog, and the
    hints of what was left out. One statement, for the items' last writes."""
    from sqlalchemy import select

    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items

    found, hints = _capped(_artifacts(root, viewer=viewer))
    ids = sorted({item_id for _kind, item_id, _r in found.values()})
    if not ids:
        return [], hints
    with read_connection(corpus_ro_engine()) as conn:
        written = dict(
            conn.execute(
                select(content_items.c.item_id, content_items.c.updated_at).where(
                    content_items.c.item_id.in_(ids)
                )
            ).all()
        )
    items = []
    for rel, (kind, item_id, r) in found.items():
        at = written[item_id].astimezone(timezone.utc).replace(microsecond=0)
        items.append(
            ArtifactItem(
                name=rel.rsplit("/", 1)[-1],
                relative_path=rel,
                kind=kind,
                size_bytes=0,
                mtime_utc=at.isoformat().replace("+00:00", "Z"),
                publish_date=r.publish_date or at.date().isoformat(),
                content_type=None if r.content_type == PODCAST_EPISODE else r.content_type,
            )
        )
    return items, hints
