"""The worker opens and checks the plane engines at start (RFC-141 §7, "Engines the worker opens";
#2845): an extension's own tables are plane tables, so a plane that is not configured, not reachable
or not at head is a refusal at start, not a failed attempt later."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker
from podcast_scraper.db import engines
from podcast_scraper.extensions import DataJob
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _worker,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit


def _unreachable(**_kw: Any) -> None:
    raise engines.DatabaseNotReady("rw: connection refused")


@pytest.fixture
def no_plane(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engines, "init_engines", _unreachable)


def test_an_unreachable_plane_refuses_the_start(
    tmp_path: Path, db: Engine, no_plane: None  # noqa: F811
) -> None:
    ran: list[Any] = []
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=ran.append)}, clock=lambda: SLOT)
    with pytest.raises(jobs_worker.WorkerRefused, match="no plane engines: DatabaseNotReady"):
        worker.start()
    assert ran == [] and _rows(db) == []


def test_an_unreachable_plane_refuses_a_hand_run(
    tmp_path: Path, db: Engine, no_plane: None  # noqa: F811
) -> None:
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    with pytest.raises(jobs_worker.WorkerRefused, match="no plane engines"):
        worker.run_once("daily-fetch")
    assert _rows(db) == []


def test_the_command_exits_2_when_the_plane_is_unreachable(
    tmp_path: Path, db: Engine, no_plane: None, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    import logging

    from podcast_scraper.extensions import Extension, use_extensions

    schedule = tmp_path / "jobs.yaml"
    schedule.write_text(
        'data_jobs:\n  - name: daily-fetch\n    cron: "0 4 * * *"\n    kind: fetch\n',
        encoding="utf-8",
    )
    args = jobs_worker.parse_jobs_argv(
        ["run", "--schedule", str(schedule), "--corpus-root", str(tmp_path)]
    )
    import threading

    ext = Extension(name="t", data_jobs={"fetch": DataJob(run=lambda _r: None)})
    codes: list[int] = []
    with use_extensions([ext]):
        # A worker that starts runs until a signal: in a thread, so a start the plane did not
        # refuse fails this test instead of hanging it.
        thread = threading.Thread(
            target=lambda: codes.append(
                jobs_worker.run_jobs_cli(
                    args, logging.getLogger("t"), engine=lambda: db, install_signals=False
                )
            ),
            daemon=True,
        )
        thread.start()
        thread.join(10.0)
    assert codes == [jobs_worker.EXIT_REFUSED]


def test_a_reachable_plane_starts(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    opened: list[bool] = []
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    worker._planes = lambda: opened.append(True)
    worker.start()
    worker.stop()
    assert opened == [True]
