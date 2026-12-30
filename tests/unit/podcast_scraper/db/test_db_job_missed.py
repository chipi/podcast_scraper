"""corpus_0049: the status ``missed`` on ``ingestion_runs``, a slot the schedule should have run
and no worker did, up and down on the test database. A missed row is a job's and says why. The
downgrade refuses while a row is ``missed``, and otherwise puts back corpus_0044's check."""

from __future__ import annotations

import pytest
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import migrate
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_job_skipped import _checks

pytestmark = pytest.mark.unit

_BEFORE = "corpus_0047_identity_decisions"
_JOB = "job:daily-fetch:2026-12-25T04:00:00Z:1"


def _insert(c: Connection, *, kind: str | None = "fetch", reason: str | None = "down") -> None:
    c.execute(
        text(
            "INSERT INTO corpus.ingestion_runs (natural_id, status, job_kind, end_reason) "
            "VALUES (:nid, 'missed', :kind, :reason)"
        ),
        {"nid": _JOB, "kind": kind, "reason": reason},
    )


def _delete(c: Connection) -> None:
    c.execute(text("DELETE FROM corpus.ingestion_runs WHERE natural_id = :n"), {"n": _JOB})


def test_the_downgrade_refuses_a_missed_row_then_round_trips(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                at_head = _checks(c)
                assert "ingestion_runs_missed_is_a_job" in at_head
                assert "'missed'" in at_head["ingestion_runs_status_check"]
                _insert(c)
                c.commit()
                with pytest.raises(RuntimeError, match="1 ingestion_runs row"):
                    command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.rollback()
                assert _checks(c) == at_head

                _delete(c)
                c.commit()
                command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.commit()
                down = _checks(c)
                assert "ingestion_runs_missed_is_a_job" not in down
                assert "missed" not in down["ingestion_runs_status_check"]
                assert "'skipped'" in down["ingestion_runs_status_check"]

                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                assert _checks(c) == at_head
            finally:
                c.rollback()
                _delete(c)
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("kind", "reason"), [(None, "down"), ("fetch", None)], ids=["not-a-job", "no-reason"]
)
def test_a_missed_row_is_a_job_s_and_says_why(
    url: str, kind: str | None, reason: str | None  # noqa: F811
) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            with pytest.raises(Exception, match="ingestion_runs_missed_is_a_job"):
                _insert(c, kind=kind, reason=reason)
            c.rollback()
    finally:
        engine.dispose()
