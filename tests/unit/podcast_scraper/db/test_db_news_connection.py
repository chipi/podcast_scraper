"""``enrichments/news_connection.json`` is a corpus envelope; its history stays a file (plan row
24, item 10c). Common's news_connection enricher is corpus scope and writes
``news_connection.json``; each run also appends ``news_connection_history.jsonl``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from podcast_scraper.db import enrichment_rows
from podcast_scraper.db.importers.corpus_enrichments import import_enrichments
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_enrich import _envelope

_DATA = {"themes_met": 2, "storylines_met": 1, "by_theme": {"tc:ai": 3}}
_HISTORY = "enrichments/news_connection_history.jsonl"


def _published(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return [
        tuple(r)
        for r in conn.execute(
            text(
                "SELECT o.scope, o.item_id, o.output FROM corpus.enrichment_outputs o"
                " JOIN corpus.enrichment_builds b USING (build_id)"
                " WHERE b.enricher_id = 'news_connection' AND b.state = 'published'"
            )
        ).all()
    ]


def _files(root: Path, data: Any) -> None:
    (root / "enrichments").mkdir(parents=True, exist_ok=True)
    (root / "enrichments/news_connection.json").write_text(
        json.dumps(_envelope("news_connection", data)), encoding="utf-8"
    )
    (root / _HISTORY).write_text(json.dumps({"ts": 1.0, "themes_met": 2}) + "\n")


def test_import_corpus_takes_news_connection_as_a_corpus_envelope_and_leaves_its_history(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _files(tmp_path, _DATA)
    written = import_enrichments(conn, tmp_path, [])
    assert (written.builds, written.refused) == (1, [])
    assert _published(conn) == [("corpus", None, _DATA)]
    assert (tmp_path / _HISTORY).read_text() == json.dumps({"ts": 1.0, "themes_met": 2}) + "\n"


def test_over_rows_a_news_connection_run_publishes_its_corpus_envelope(
    over_rows: None,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
) -> None:
    _files(tmp_path, {"themes_met": 0})
    run = enrichment_rows.RunOutputs(
        writes="news_connection.json",
        envelopes={"enrichments/news_connection.json": _envelope("news_connection", _DATA)},
    )
    assert enrichment_rows.publish_after_run(tmp_path, "news_connection", run=run) == "published"
    assert _published(conn) == [("corpus", None, _DATA)]
    assert (tmp_path / _HISTORY).is_file()
