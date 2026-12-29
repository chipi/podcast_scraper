"""Batch 5 row 48 P3: the api starts a pipeline job as its own child only when told to.

Without a job factory (the docker mode installs one), ``spawn_pipeline_subprocess`` started the
pipeline as a child of the api, inside the api's 4g: a whole run beside the requests it serves.
Prod sets ``PODCAST_PIPELINE_EXEC_MODE=docker``, so this only happened when that was missing. Now
the child is started only with ``PODCAST_PIPELINE_EXEC_MODE=subprocess`` (local development);
otherwise the spawn is refused, and the job fails with the reason named.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from podcast_scraper.server import jobs

pytestmark = [pytest.mark.unit]


def _spawn(tmp_path: Path) -> Any:
    app = SimpleNamespace(state=SimpleNamespace())
    argv = [sys.executable, "-c", "pass"]
    return asyncio.run(
        _spawn_and_wait(app, tmp_path, argv, tmp_path / ".viewer" / "jobs" / "j1.log")
    )


async def _spawn_and_wait(app: Any, root: Path, argv: list, log: Path) -> int:
    proc = await jobs.spawn_pipeline_subprocess(app, root, "j1", argv, log)
    code = await proc.wait()
    await getattr(proc, "_ps_log_pump")
    return code


@pytest.mark.parametrize("mode", [None, "", "docker", "Subprocesses"])
def test_without_the_subprocess_mode_no_child_is_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Any
) -> None:
    if mode is None:
        monkeypatch.delenv("PODCAST_PIPELINE_EXEC_MODE", raising=False)
    else:
        monkeypatch.setenv("PODCAST_PIPELINE_EXEC_MODE", mode)
    with pytest.raises(jobs.PipelineExecModeUnset, match="PODCAST_PIPELINE_EXEC_MODE"):
        _spawn(tmp_path)
    assert not (tmp_path / ".viewer").exists()


@pytest.mark.parametrize("mode", ["subprocess", " Subprocess "])
def test_with_the_subprocess_mode_the_child_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("PODCAST_PIPELINE_EXEC_MODE", mode)
    assert _spawn(tmp_path) == 0


def test_a_factory_is_used_whatever_the_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PODCAST_PIPELINE_EXEC_MODE", raising=False)
    calls: list = []

    async def factory(argv: list, root: Path, log: Path) -> Any:
        calls.append(argv)
        return SimpleNamespace(pid=None)

    app = SimpleNamespace(state=SimpleNamespace(jobs_subprocess_factory=factory))
    asyncio.run(jobs.spawn_pipeline_subprocess(app, tmp_path, "j1", ["x"], tmp_path / "l.log"))
    assert calls == [["x"]]
