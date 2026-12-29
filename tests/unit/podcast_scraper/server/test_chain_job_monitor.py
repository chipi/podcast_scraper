"""RFC-145 §5, Decision 4: after a chained job's non-zero exit, the API names the link that died.

A link the kernel kills leaves its step ``running`` in the handoff and logs nothing. The API's job
monitor reads the newest chain directory the job started and logs the failed link and the exit
code; for a killed index link, with the "Corpus index subprocess exited" text the production
alert matches (the operator approved matching this line, Decision 4).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper.server import jobs
from podcast_scraper.workflow import chain

pytestmark = [pytest.mark.unit]


def _chain(corpus: Path, steps: List[Dict[str, Any]], *, chain_id: str) -> Path:
    handoff = chain.new_chain(corpus, config_dump={}, delta=None, origin=chain.ORIGIN_PIPELINE)
    renamed = handoff.parent.with_name(chain_id)
    handoff.parent.rename(renamed)
    handoff = renamed / "handoff.json"
    data = chain.read_handoff(handoff)
    data.update(chain_id=chain_id, steps=steps)
    chain._write_json(handoff, data)
    return handoff


def _step(link: str, status: str, rc: Any) -> Dict[str, Any]:
    return {"link": link, "status": status, "rc": rc, "started_at": "x", "ended_at": None}


def test_the_newest_chain_since_the_job_started_names_its_last_step(tmp_path: Path) -> None:
    _chain(tmp_path, [_step("pipeline", "succeeded", 0)], chain_id="20261228T000000Z-aaaaaa")
    _chain(
        tmp_path,
        [_step("pipeline", "succeeded", 0), _step("index", "running", None)],
        chain_id="20261229T001000Z-bbbbbb",
    )
    found = chain.chain_after_exit(tmp_path, since="2026-12-29T00:00:00Z")
    assert found is not None
    assert (found["chain_id"], found["link"], found["status"]) == (
        "20261229T001000Z-bbbbbb",
        "index",
        "running",
    )
    assert chain.chain_after_exit(tmp_path, since="2026-12-29T00:20:00Z") is None


def test_no_chain_directory_is_no_chain(tmp_path: Path) -> None:
    assert chain.chain_after_exit(tmp_path, since="2026-12-29T00:00:00Z") is None
    assert chain.chain_after_exit(tmp_path, since=None) is None


def _monitor_line(tmp_path: Path, code: int, caplog: pytest.LogCaptureFixture) -> List[str]:
    with caplog.at_level(logging.ERROR, logger=jobs.logger.name):
        asyncio.run(
            jobs._log_chain_after_exit(tmp_path, {"started_at": "2026-12-29T00:00:00Z"}, code)
        )
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_killed_index_link_gets_the_alerted_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _chain(
        tmp_path,
        [_step("pipeline", "succeeded", 0), _step("index", "running", None)],
        chain_id="20261229T001000Z-bbbbbb",
    )
    lines = _monitor_line(tmp_path, 137, caplog)
    assert len(lines) == 1
    assert lines[0].startswith("Corpus index subprocess exited 137 (nightly chain")
    assert "20261229T001000Z-bbbbbb" in lines[0] and "the index link was killed" in lines[0]
    assert "rebuildable via `python -m podcast_scraper.search.reindex" in lines[0]


def test_a_killed_derive_link_is_named_without_the_index_alert(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _chain(
        tmp_path,
        [
            _step("pipeline", "succeeded", 0),
            _step("index", "succeeded", 0),
            _step("derive", "running", None),
        ],
        chain_id="20261229T001000Z-cccccc",
    )
    lines = _monitor_line(tmp_path, 137, caplog)
    assert lines == [
        "nightly chain 20261229T001000Z-cccccc: the derive link ended running; "
        "container exit 137"
    ]


def test_an_index_link_that_failed_in_python_logged_its_own_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _chain(
        tmp_path,
        [_step("pipeline", "succeeded", 0), _step("index", "failed", 1)],
        chain_id="20261229T001000Z-dddddd",
    )
    lines = _monitor_line(tmp_path, 1, caplog)
    assert len(lines) == 1 and "Corpus index subprocess exited" not in lines[0]
    assert "the index link ended failed" in lines[0]


def test_a_job_with_no_chain_logs_nothing_more(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert _monitor_line(tmp_path, 1, caplog) == []


def test_the_monitor_reads_the_handoff_after_a_failed_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: List[Any] = []

    async def fake_log(corpus_root: Path, rec: Any, code: int) -> None:
        seen.append((corpus_root, code))

    async def fake_finalize(*a: Any, **k: Any) -> None:
        return None

    async def fake_drain(*a: Any, **k: Any) -> None:
        return None

    class _Proc:
        async def wait(self) -> int:
            return 137

    monkeypatch.setattr(jobs, "_log_chain_after_exit", fake_log)
    monkeypatch.setattr(jobs, "_finalize_job", fake_finalize)
    monkeypatch.setattr(jobs, "drain_queue_async", fake_drain)
    monkeypatch.setattr(
        jobs, "get_job", lambda root, job_id: {"started_at": "2026-12-29T00:00:00Z"}
    )
    proc: Any = _Proc()
    asyncio.run(jobs.monitor_subprocess(object(), tmp_path, "j1", proc))
    assert seen == [(tmp_path, 137)]
