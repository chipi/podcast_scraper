"""The clustering history read from ``cluster_events`` (plan row 24, item 10b): the rows Common's
``clustering_history.read(corpus_root, kind)`` gives from the two files, oldest first, a backfill
row at or after the first recorded run dropped."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_groupings import import_groupings
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

_RUN_1 = {
    "ts": 1791979200.0,
    "kind": "storyline",
    "source": "registry",
    "ok": True,
    "storylines": 3,
    "changes": {
        "created": [{"id": "thc:a", "name": "a"}],
        "renamed": [{"id": "thc:b", "from": "b", "to": "bee"}],
        "quiet": [],
        "woke": [],
        "absorbed": [{"id": "thc:c", "name": "c", "into": "thc:a", "into_name": "a"}],
        "gone": [],
    },
}
_RUN_2 = {**_RUN_1, "ts": 1791979300.5, "storylines": 4, "changes": {"gone": [{"id": "thc:x"}]}}
_THEME = {"ts": 1791979250.0, "kind": "theme", "themes": 9, "changes": {"created": []}}
_MONTH_1 = {"ts": 1780000000.0, "kind": "storyline", "storylines": 1, "changes": {}}
_MONTH_2 = {"ts": 1791979200.0, "kind": "storyline", "storylines": 2, "changes": {}}


def _lines(root: Path, name: str, rows: list[dict[str, Any]]) -> None:
    path = root / "enrichments" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_history_reads_from_rows_as_the_files_give_it(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _lines(tmp_path, "clustering_history.jsonl", [_RUN_2, _THEME, _RUN_1])
    _lines(tmp_path, "clustering_history.backfill.jsonl", [_MONTH_2, _MONTH_1])
    assert import_groupings(conn, tmp_path).events == 5
    assert intents.cluster_history(conn, "storyline", viewer=Viewer.ADMIN) == [
        _MONTH_1,
        _RUN_1,
        _RUN_2,
    ]
    assert intents.cluster_history(conn, "theme", viewer=Viewer.ADMIN) == [_THEME]
    assert intents.cluster_history(conn, "insight", viewer=Viewer.ADMIN) == []
