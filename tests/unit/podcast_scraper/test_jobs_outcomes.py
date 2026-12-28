"""A data job records what happened to each unit it handled (RFC-141 §7, phase 1a+): which days
loaded, which were empty, which were refused. ``JobRun.outcome`` writes ``run_item_outcomes``
rows on the attempt's run; ``jobs outcomes`` and ``jobs list --json`` read them."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker
from podcast_scraper.db import job_runs
from podcast_scraper.db.schema import ingestion_runs, run_item_outcomes
from podcast_scraper.extensions import DataJob, JobRun
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _worker,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

RUN_ID = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)


def _days(run: JobRun) -> None:
    run.outcome("2026-12-23", "loaded", {"rows": 3})
    run.outcome("2026-12-24", "loaded")
    run.outcome("2026-12-25", "empty")


def _run(tmp_path: Path, db: Engine, job: Any = _days) -> str:  # noqa: F811
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=job)}, clock=lambda: SLOT)
    return str(worker.run_once("daily-fetch"))


def _outcomes(db: Engine) -> list[Any]:  # noqa: F811
    with db.connect() as conn:
        return list(
            conn.execute(
                select(
                    ingestion_runs.c.natural_id,
                    run_item_outcomes.c.item_id,
                    run_item_outcomes.c.outcome,
                    run_item_outcomes.c.detail,
                )
                .join(ingestion_runs, ingestion_runs.c.run_id == run_item_outcomes.c.run_id)
                .order_by(run_item_outcomes.c.outcome_id)
            ).all()
        )


def test_each_outcome_is_a_row_on_the_attempts_run(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    assert _run(tmp_path, db) == "succeeded"
    got = [(r.natural_id, r.item_id, r.outcome, r.detail) for r in _outcomes(db)]
    assert got == [
        (RUN_ID, None, "loaded", {"key": "2026-12-23", "rows": 3}),
        (RUN_ID, None, "loaded", {"key": "2026-12-24"}),
        (RUN_ID, None, "empty", {"key": "2026-12-25"}),
    ]


def test_outcomes_before_a_failure_are_kept(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    def _half(run: JobRun) -> None:
        run.outcome("2026-12-23", "loaded")
        raise RuntimeError("upstream 503")

    assert _run(tmp_path, db, _half) == "failed"
    assert [r.outcome for r in _outcomes(db)] == ["loaded"]


@pytest.mark.parametrize("bad", ["", "x" * 65])
def test_an_outcome_word_is_1_to_64_characters(
    tmp_path: Path, db: Engine, bad: str  # noqa: F811
) -> None:
    def _bad(run: JobRun) -> None:
        run.outcome("2026-12-23", bad)

    assert _run(tmp_path, db, _bad) == "failed"
    assert _outcomes(db) == []


def test_an_outcome_needs_a_key(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    def _bad(run: JobRun) -> None:
        run.outcome("  ", "loaded")

    assert _run(tmp_path, db, _bad) == "failed"


def test_a_jobrun_built_without_outcome_still_constructs() -> None:
    run = JobRun(
        name="e",
        kind="k",
        corpus_root=Path("."),
        slot=SLOT,
        attempt=1,
        run_id="r",
        first_run_id="r",
        record=lambda _c: None,
    )
    run.outcome("2026-12-23", "loaded")


def _cli(
    db: Engine, capsys: pytest.CaptureFixture[str], *argv: str  # noqa: F811
) -> tuple[int, str]:
    args = jobs_worker.parse_jobs_argv(list(argv))
    code = jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=lambda: db)
    return code, capsys.readouterr().out


def test_jobs_outcomes_lists_one_attempts_rows(
    tmp_path: Path, db: Engine, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    _run(tmp_path, db)
    capsys.readouterr()
    code, out = _cli(db, capsys, "outcomes", "--run-id", RUN_ID)
    lines = out.splitlines()
    assert code == 0
    assert lines[0].split() == ["KEY", "OUTCOME", "ITEM"]
    assert [line.split()[:2] for line in lines[1:]] == [
        ["2026-12-23", "loaded"],
        ["2026-12-24", "loaded"],
        ["2026-12-25", "empty"],
    ]


def test_jobs_outcomes_json(
    tmp_path: Path, db: Engine, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    _run(tmp_path, db)
    capsys.readouterr()
    code, out = _cli(db, capsys, "outcomes", "--run-id", RUN_ID, "--json")
    rows = [json.loads(line) for line in out.splitlines()]
    assert code == 0
    assert rows[0] == {
        "key": "2026-12-23",
        "outcome": "loaded",
        "item_id": None,
        "detail": {"rows": 3},
    }


def test_jobs_outcomes_of_an_unknown_attempt_is_refused(
    db: Engine, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    code, _out = _cli(db, capsys, "outcomes", "--run-id", "job:none:2026-12-25T04:00:00Z:1")
    assert code == 2


def test_jobs_list_json_counts_the_outcomes(
    tmp_path: Path, db: Engine, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    _run(tmp_path, db)
    capsys.readouterr()
    code, out = _cli(db, capsys, "list", "--json")
    [row] = [json.loads(line) for line in out.splitlines()]
    assert code == 0
    assert row["outcomes"] == {"empty": 1, "loaded": 2}
