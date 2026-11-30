"""Served from rows, the viewer graph's KG artifacts (``GET /api/artifacts``).

The rows keep no file. A catalog episode's ``kg_relative_path`` names its KG, rebuilt from rows
(``db.artifacts_from_rows``); the listing gives each such episode's KG. ``size_bytes`` is the
rebuilt JSON's, ``mtime_utc`` its item row's last write. The GI and bridge kinds belong to the
installed insight stage, which has no rows build here: served from rows they are not listed and
not found.
"""

from __future__ import annotations

import json
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from podcast_scraper.server.schemas import ArtifactItem


def _kg_rows(root: Path) -> Dict[str, int]:
    from podcast_scraper.server.catalog_cache import cached_catalog

    return {
        r.kg_relative_path: r.item_id
        for r in cached_catalog(root)
        if r.has_kg and r.kg_relative_path and r.item_id is not None
    }


def kg_artifact(root: Path, relpath: str) -> Optional[Dict[str, Any]]:
    """The KG artifact ``relpath`` names, rebuilt from rows; None when no served episode's KG is
    at that path."""
    from podcast_scraper.db.artifacts_from_rows import kg_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    item_id = _kg_rows(root).get(relpath)
    if item_id is None:
        return None
    with read_connection(corpus_ro_engine()) as conn:
        return kg_from_rows(conn, item_id)


def kg_listing(root: Path) -> List[ArtifactItem]:
    """Each served episode's KG, as the listing gives a file."""
    from sqlalchemy import select

    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items
    from podcast_scraper.server.catalog_cache import cached_catalog

    rows = [
        (r, r.item_id)
        for r in cached_catalog(root)
        if r.has_kg and r.kg_relative_path and r.item_id is not None
    ]
    ids = [item_id for _r, item_id in rows]
    with read_connection(corpus_ro_engine()) as conn:
        built = kg_artifacts_from_rows(conn, ids)
        written = dict(
            conn.execute(
                select(content_items.c.item_id, content_items.c.updated_at).where(
                    content_items.c.item_id.in_(sorted(set(ids)))
                )
            ).all()
        )
    items = []
    for r, item_id in rows:
        artifact = built.get(item_id)
        if artifact is None:
            continue
        at = written[item_id].astimezone(timezone.utc).replace(microsecond=0)
        items.append(
            ArtifactItem(
                name=r.kg_relative_path.rsplit("/", 1)[-1],
                relative_path=r.kg_relative_path,
                kind="kg",
                size_bytes=len(json.dumps(artifact, ensure_ascii=False).encode("utf-8")),
                mtime_utc=at.isoformat().replace("+00:00", "Z"),
                publish_date=r.publish_date or at.date().isoformat(),
            )
        )
    return items
