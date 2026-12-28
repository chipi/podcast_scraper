"""corpus_0044: ``skipped`` and ``end_reason`` on ``ingestion_runs``, up and down on the test
database. The downgrade refuses while a row is ``skipped``, since the old status check cannot hold
it, and otherwise puts back corpus_0022's check."""

from __future__ import annotations

import pytest
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import migrate
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

_BEFORE = "corpus_0043_evidence_where"
_JOB = "job:daily-fetch:2026-12-25T04:00:00Z:1"


def _checks(c: Connection) -> dict[str, str]:
    return dict(
        c.execute(
            text(
                "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                "WHERE conrelid = 'corpus.ingestion_runs'::regclass AND contype = 'c'"
            )
        ).all()
    )


def _has_reason_column(c: Connection) -> bool:
    return bool(
        c.execute(
            text(
                "SELECT 1 FROM information_schema.columns WHERE table_schema = 'corpus' "
                "AND table_name = 'ingestion_runs' AND column_name = 'end_reason'"
            )
        ).first()
    )


def _skipped_row(c: Connection) -> None:
    c.execute(
        text(
            "INSERT INTO corpus.ingestion_runs (natural_id, status, job_kind, end_reason) "
            "VALUES (:nid, 'skipped', 'fetch', 'nothing new')"
        ),
        {"nid": _JOB},
    )


def test_the_downgrade_refuses_a_skipped_row_then_round_trips(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                at_head = _checks(c)
                assert "ingestion_runs_skipped_is_a_job" in at_head
                assert "'skipped'" in at_head["ingestion_runs_status_check"]
                _skipped_row(c)
                c.commit()
                with pytest.raises(RuntimeError, match="1 ingestion_runs row"):
                    command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.rollback()
                assert _checks(c) == at_head

                c.execute(
                    text("DELETE FROM corpus.ingestion_runs WHERE natural_id = :n"), {"n": _JOB}
                )
                c.commit()
                command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.commit()
                down = _checks(c)
                assert not {
                    "ingestion_runs_skipped_is_a_job",
                    "ingestion_runs_end_reason_check",
                } & set(down)
                assert "skipped" not in down["ingestion_runs_status_check"]
                assert not _has_reason_column(c)

                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                assert _checks(c) == at_head
                assert _has_reason_column(c)
            finally:
                c.rollback()
                c.execute(
                    text("DELETE FROM corpus.ingestion_runs WHERE natural_id = :n"), {"n": _JOB}
                )
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()


def test_a_reason_over_500_characters_is_refused(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            with pytest.raises(Exception, match="ingestion_runs_end_reason_check"):
                c.execute(
                    text(
                        "INSERT INTO corpus.ingestion_runs (natural_id, status, job_kind, "
                        "end_reason) VALUES (:nid, 'skipped', 'fetch', :r)"
                    ),
                    {"nid": _JOB, "r": "x" * 501},
                )
            c.rollback()
    finally:
        engine.dispose()
