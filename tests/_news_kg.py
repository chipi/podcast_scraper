"""The news items' KG files of a corpus and their Source and ContentItem nodes rebuilt from rows
(plan row 24, item 11), shared by the import-path and nightly-path parity tests."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from sqlalchemy import select
from sqlalchemy.engine import Connection

#: The app-validation corpus (``tests/integration/conftest.APP_VALIDATION_CORPUS``).
APP_VALIDATION_CORPUS = (
    Path(__file__).resolve().parent / "fixtures" / "app-validation-corpus" / "v3"
)


def news_kg_files(corpus_root: Path) -> Dict[str, Dict[str, Any]]:
    """Each news item's KG file under ``corpus_root``, by the item's natural id."""
    files: Dict[str, Dict[str, Any]] = {}
    for path in sorted((corpus_root / "sources" / "news_article").glob("*/*/*/*.kg.json")):
        kg = json.loads(path.read_text("utf-8"))
        files[kg["item_id"]] = kg
    return files


def _instant(node: Dict[str, Any]) -> Dict[str, Any]:
    # The file's "Z" is served as "+00:00": the same instant, as in the podcast case.
    out: Dict[str, Any] = json.loads(json.dumps(node))
    props = out["properties"]
    if "published_at" in props:
        props["published_at"] = datetime.fromisoformat(props["published_at"])
    return out


def news_nodes_differ(conn: Connection, files: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """``{"<item> <node type>": (rows, file)}`` for each Source or ContentItem node the rows
    rebuild otherwise than the file holds it, every property compared; empty when they agree."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.schema import content_items

    ids = dict(
        conn.execute(
            select(content_items.c.natural_id, content_items.c.item_id).where(
                content_items.c.natural_id.in_(sorted(files))
            )
        ).all()
    )
    assert set(ids) == set(files), sorted(set(files) - set(ids))
    built = kg_artifacts_from_rows(conn, list(ids.values()))
    differ: Dict[str, Any] = {}
    for natural_id, file_kg in files.items():
        if ids[natural_id] not in built:
            differ[natural_id] = "no KG rebuilt: the item has no entity rows"
            continue
        for kind in ("Source", "ContentItem"):
            want = _instant(next(n for n in file_kg["nodes"] if n["type"] == kind))
            got = _instant(next(n for n in built[ids[natural_id]]["nodes"] if n["type"] == kind))
            if got != want:
                differ[f"{natural_id} {kind}"] = (got, want)
    return differ
