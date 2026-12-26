"""Batch 4 item A7 (0089): ``insight_support.nli_score``, each quote's support score as GI wrote it
on the ``SUPPORTED_BY`` edge, a nullable REAL added by corpus_0042 (expand-only)."""

from __future__ import annotations

from sqlalchemy import REAL, text
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import insight_support
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401


def test_the_corpus_schema_has_a_nullable_support_score(conn: Connection) -> None:  # noqa: F811
    column = insight_support.c.nli_score
    assert column.nullable and isinstance(column.type, REAL)
    migrated = conn.execute(
        text(
            "SELECT data_type, is_nullable FROM information_schema.columns "
            "WHERE table_name = 'insight_support' AND column_name = 'nli_score' "
            "AND table_schema = 'corpus'"
        )
    ).all()
    assert [tuple(r) for r in migrated] == [("real", "YES")]
    assert [c.name for c in insight_support.columns] == [
        "insight_id",
        "evidence_id",
        "ord",
        "nli_score",
    ]
