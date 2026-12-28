"""The jobs worker's own role (RFC-141 §7, phase 1a+): given ``PODCAST_DATABASE_JOBS_RW_URL`` the
worker writes its run records as ``jobs_rw``, over one connection, and opens ``pipeline_rw`` only
for a data job that declares ``writes_corpus=True``."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, exc as sa_exc, text
from sqlalchemy.engine import Engine, make_url

from podcast_scraper import jobs_worker
from podcast_scraper.db import engines, settings
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, normalize_url
from podcast_scraper.extensions import DataJob, Extension, JobRun, use_extensions
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _schedule,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

STACK_ROLES = Path(__file__).resolve().parents[3] / "compose" / "postgres" / "stack-roles.sql"

#: What infra's roles.sql grants jobs_rw, as the stack copy carries it.
GRANTS = (
    "GRANT USAGE ON SCHEMA corpus TO {role}",
    "GRANT SELECT, INSERT, UPDATE ON corpus.ingestion_runs TO {role}",
    "GRANT SELECT, INSERT ON corpus.run_item_outcomes TO {role}",
    "GRANT SELECT ON corpus.alembic_version TO {role}",
    "GRANT SELECT ON corpus.schema_history TO {role}",
)

CHAIN = """
data_jobs:
  - name: days
    cron: "0 4 * * *"
    kind: days
    catch_up: 2
  - name: series
    after: days
    kind: series
"""


@pytest.fixture
def jobs_rw_url(url: str, db: Engine) -> Iterator[str]:  # noqa: F811
    name = f"jobs_rw_probe_{uuid.uuid4().hex[:10]}"
    with db.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        try:
            conn.execute(text(f"CREATE ROLE {name} LOGIN PASSWORD 'probe'"))
        except sa_exc.ProgrammingError:
            pytest.skip("the test database user cannot create roles")
        conn.execute(text(f"ALTER ROLE {name} SET statement_timeout = '15s'"))
        for grant in GRANTS:
            conn.execute(text(grant.format(role=name)))
    try:
        yield make_url(normalize_url(url)).set(username=name, password="probe").render_as_string(
            hide_password=False
        )
    finally:
        with db.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text(f"DROP OWNED BY {name}"))
            conn.execute(text(f"DROP ROLE IF EXISTS {name}"))


@pytest.fixture
def on_jobs_rw(jobs_rw_url: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv(settings.ENV_JOBS_RW_URL, jobs_rw_url)
    # The worker refuses pipeline_rw to a process with no corpus writer; that is process-wide.
    monkeypatch.setattr(engines, "_pipeline_refused", None)
    return jobs_rw_url


def test_the_stack_copy_grants_jobs_rw_what_this_test_grants() -> None:
    sql = " ".join(STACK_ROLES.read_text(encoding="utf-8").split())
    for grant in GRANTS:
        assert grant.format(role="jobs_rw") in sql
    assert re.search(r"ALTER ROLE jobs_rw\s+CONNECTION LIMIT 1;", sql)


def test_without_the_url_the_worker_keeps_pipeline_rw(db: Engine) -> None:  # noqa: F811
    assert settings.jobs_rw_settings({}) is None
    engine = jobs_worker._pipeline_engine()
    assert engine is engines.pipeline_rw_engine()


def test_the_jobs_rw_engine_holds_one_connection(on_jobs_rw: str) -> None:
    engine = jobs_worker._pipeline_engine()
    try:
        assert make_url(str(engine.url)).username == make_url(on_jobs_rw).username
        pool: Any = engine.pool
        assert (pool.size(), pool._max_overflow) == (1, 0)
        with engine.connect() as conn:
            assert conn.execute(text("SHOW statement_timeout")).scalar() == "15s"
    finally:
        engine.dispose()


def test_the_worker_runs_a_chain_on_one_connection(
    tmp_path: Path, db: Engine, on_jobs_rw: str  # noqa: F811
) -> None:
    # A pool of one with a 1 s timeout: code that holds a connection while asking for another
    # raises instead of passing.
    jobs_settings = settings.jobs_rw_settings()
    assert jobs_settings is not None
    engine = engines.open_jobs_rw_engine(settings.replace_pool_timeout(jobs_settings, 1.0))
    seen: list[str] = []

    def run(job: JobRun) -> None:
        seen.append(job.name)
        job.record({"n": 1})
        job.outcome(job.name, "loaded")

    kinds = {k: DataJob(run=run) for k in ("days", "series")}
    worker = jobs_worker.JobsWorker(
        _schedule(tmp_path, CHAIN), tmp_path, engine=lambda: engine, jobs=kinds, clock=lambda: SLOT
    )
    try:
        assert worker.run_once("days") == "succeeded"
        worker.start()
        assert worker.wait_catch_up(10.0)
        worker.stop()
        log = logging.getLogger("t")
        for argv in (["list", "--json"], ["outcomes", "--run-id", _rows(db)[0].natural_id]):
            code = jobs_worker.run_jobs_cli(
                jobs_worker.parse_jobs_argv(argv), log, engine=lambda: engine
            )
            assert code == 0
    finally:
        engine.dispose()
    assert seen == ["days", "series"]


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO corpus.sources DEFAULT VALUES",
        "DELETE FROM corpus.ingestion_runs",
        "DELETE FROM corpus.run_item_outcomes",
        "UPDATE corpus.run_item_outcomes SET outcome = 'x'",
        "SELECT 1 FROM corpus.content_items LIMIT 1",
    ],
)
def test_jobs_rw_can_write_nothing_else(on_jobs_rw: str, statement: str) -> None:
    engine = create_engine(on_jobs_rw)
    try:
        with pytest.raises(sa_exc.ProgrammingError, match="permission denied"):
            with engine.begin() as conn:
                conn.execute(text(statement))
    finally:
        engine.dispose()


def _cli(tmp_path: Path, jobs: dict[str, DataJob]) -> int:
    args = jobs_worker.parse_jobs_argv(
        [
            "once",
            "--entry",
            "days",
            "--schedule",
            str(_schedule(tmp_path, CHAIN)),
            "--corpus-root",
            str(tmp_path),
        ]
    )
    with use_extensions([Extension(name="x", data_jobs=jobs)]):
        return jobs_worker.run_jobs_cli(args, logging.getLogger("t"), install_signals=False)


def test_on_jobs_rw_a_job_that_does_not_declare_it_cannot_open_pipeline_rw(
    tmp_path: Path, on_jobs_rw: str  # noqa: F811
) -> None:
    raised: list[str] = []

    def sneaky(_job: JobRun) -> None:
        try:
            engines.pipeline_rw_engine()
        except settings.DatabaseNotConfigured as exc:
            raised.append(str(exc))
            raise

    jobs = {"days": DataJob(run=sneaky), "series": DataJob(run=lambda r: None)}
    assert _cli(tmp_path, jobs) == jobs_worker.EXIT_FAILED
    assert raised and "writes_corpus" in raised[0]


def test_on_jobs_rw_a_corpus_writer_gets_pipeline_rw(
    tmp_path: Path, on_jobs_rw: str  # noqa: F811
) -> None:
    opened: list[Any] = []

    def writer(_job: JobRun) -> None:
        opened.append(engines.pipeline_rw_engine())

    jobs = {"days": DataJob(run=writer, writes_corpus=True), "series": DataJob(run=lambda r: None)}
    assert _cli(tmp_path, jobs) == 0
    assert make_url(str(opened[0].url)).username != make_url(on_jobs_rw).username


def test_on_jobs_rw_a_corpus_writer_without_a_pipeline_url_is_refused(
    tmp_path: Path, on_jobs_rw: str, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL)
    engines.reset_engines()
    jobs = {
        "days": DataJob(run=lambda r: None, writes_corpus=True),
        "series": DataJob(run=lambda r: None),
    }
    assert _cli(tmp_path, jobs) == jobs_worker.EXIT_REFUSED
