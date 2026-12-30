"""``jobs`` honours the CLI's logging options (#2846): ``--log-level``, ``--log-file`` and
``--json-logs`` are applied before the worker starts, as the pipeline's commands apply them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import cli, config, jobs_worker

pytestmark = pytest.mark.unit


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> tuple[int, list[Any]]:
    applied: list[Any] = []
    ran: list[str] = []

    def run_jobs_cli(args: Any, _log: Any, **_kw: Any) -> int:
        ran.append(args.jobs_command)
        return 0

    monkeypatch.setattr(jobs_worker, "run_jobs_cli", run_jobs_cli)
    schedule = tmp_path / "jobs.yaml"
    schedule.write_text("data_jobs: []\n", encoding="utf-8")
    argv = ["jobs", "run", "--schedule", str(schedule), "--corpus-root", str(tmp_path), *extra]
    code = cli.main(argv, apply_log_level_fn=lambda *a: applied.append(a))
    assert ran == ["run"]
    return code, applied


def test_jobs_run_applies_the_log_level_and_json_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_file = tmp_path / "jobs.log"
    code, applied = _main(
        tmp_path, monkeypatch, "--log-level", "debug", "--json-logs", "--log-file", str(log_file)
    )
    assert code == 0
    assert applied == [("DEBUG", str(log_file), True)]


def test_jobs_run_applies_the_default_level_without_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _code, applied = _main(tmp_path, monkeypatch)
    assert applied == [(config.DEFAULT_LOG_LEVEL, None, False)]


@pytest.mark.parametrize("command", ["once", "list", "outcomes"])
def test_every_jobs_command_takes_the_logging_options(command: str, tmp_path: Path) -> None:
    rest = {
        "once": ["--schedule", "s.yaml", "--corpus-root", str(tmp_path), "--entry", "e"],
        "list": [],
        "outcomes": ["--run-id", "job:e:2026-12-25T04:00:00Z:1"],
    }[command]
    args = jobs_worker.parse_jobs_argv([command, *rest, "--log-level", "warning", "--json-logs"])
    assert (args.log_level, args.json_logs, args.log_file) == ("WARNING", True, None)
