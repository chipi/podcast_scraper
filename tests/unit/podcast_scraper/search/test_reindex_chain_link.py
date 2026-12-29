"""RFC-145 §3: the chain's index link takes the index write lock and hands it to the derive link.

The link takes ``search/.index-write.lock`` with ``flock`` on a descriptor of its own (not a
``FileLock``: filelock releases its locks in an ``atexit`` handler, and ``exec_next`` runs those),
builds the index under it, makes the descriptor inheritable, records it in the handoff and execs
the derive link, so no other writer can take the lock between the two links.
"""

from __future__ import annotations

import fcntl
import logging
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from filelock import FileLock, Timeout

from podcast_scraper import config
from podcast_scraper.search import indexer, reindex
from podcast_scraper.workflow import chain

pytestmark = [pytest.mark.unit]


class _Delta:
    is_empty = False
    fingerprints = {"e1": "f1"}

    def summary(self) -> Dict[str, Any]:
        return {"changed": 1, "removed": 0, "total": 1, "forced": False}

    def changed_metadata_relpaths(self, root: Path) -> List[str]:
        return ["feeds/a/metadata/e1.metadata.json"]


class _Exec(Exception):
    pass


def _lock_path(corpus: Path) -> Path:
    return corpus / "search" / ".index-write.lock"


def _locked_by_someone(corpus: Path) -> bool:
    fd = os.open(_lock_path(corpus), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def _new(corpus: Path, *, origin: str = chain.ORIGIN_PIPELINE, rebuild: bool = False) -> Path:
    cfg = config.Config(rss="https://example.com/feed.xml", output_dir=str(corpus))
    return chain.new_chain(
        corpus,
        config_dump=cfg.model_dump(mode="json"),
        delta=_Delta(),
        origin=origin,
        rebuild=rebuild,
    )


@pytest.fixture
def execs(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    seen: List[Any] = []

    def fake_exec(handoff: Path, link: str) -> None:
        seen.append((Path(handoff), link))
        raise _Exec()

    monkeypatch.setattr(chain, "exec_next", fake_exec)
    return seen


def _fake_index(monkeypatch: pytest.MonkeyPatch, corpus: Path, errors: List[str]) -> List[Any]:
    calls: List[Any] = []

    def fake(output_dir: str, cfg: Any, **kw: Any) -> Any:
        calls.append((output_dir, cfg, kw, _locked_by_someone(corpus)))
        return SimpleNamespace(errors=list(errors), lock_gave_up=False)

    monkeypatch.setattr(indexer, "index_corpus", fake)
    return calls


def _index_step(handoff: Path) -> Dict[str, Any]:
    steps: List[Dict[str, Any]] = chain.read_handoff(handoff)["steps"]
    return [s for s in steps if s["link"] == "index"][-1]


def test_a_built_index_hands_the_held_lock_to_the_derive_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execs: List[Any]
) -> None:
    handoff = _new(tmp_path, rebuild=True)
    calls = _fake_index(monkeypatch, tmp_path, errors=[])
    with pytest.raises(_Exec):
        reindex.run_chain_link(handoff)
    output_dir, cfg, kw, locked_during_build = calls[0]
    assert output_dir == str(tmp_path) and locked_during_build
    assert kw["lock_held"] is True and kw["rebuild"] is True
    assert kw["backbone_changed_relpaths"] == {"feeds/a/metadata/e1.metadata.json"}
    assert cfg.skip_auto_vector_index is False
    assert execs == [(handoff, chain.LINK_DERIVE)]
    fd = chain.read_handoff(handoff)["index_lock_fd"]
    try:
        assert isinstance(fd, int) and os.get_inheritable(fd)
        assert _locked_by_someone(tmp_path)
    finally:
        os.close(fd)
    assert not _locked_by_someone(tmp_path)
    step = _index_step(handoff)
    assert (step["status"], step["rc"]) == ("succeeded", 0)


def test_a_failed_build_from_a_pipeline_logs_the_alert_line_and_ends_the_chain_with_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execs: List[Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    handoff = _new(tmp_path)
    _fake_index(monkeypatch, tmp_path, errors=["boom"])
    with caplog.at_level(logging.ERROR):
        rc = reindex.run_chain_link(handoff)
    assert rc == 1 and execs == []
    assert (
        f"Corpus index subprocess exited 1; corpus is rebuildable via "
        f"`python -m podcast_scraper.search.reindex {tmp_path}`" in caplog.text
    )
    step = _index_step(handoff)
    assert (step["status"], step["rc"]) == ("failed", 1)
    assert not _locked_by_someone(tmp_path)
    assert handoff.parent.is_dir()


def test_a_build_that_raises_is_a_failed_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execs: List[Any]
) -> None:
    handoff = _new(tmp_path)

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("lance")

    monkeypatch.setattr(indexer, "index_corpus", boom)
    assert reindex.run_chain_link(handoff) == 1
    assert _index_step(handoff)["status"] == "failed" and execs == []
    assert not _locked_by_someone(tmp_path)


def test_from_cli_index_a_failed_build_exits_6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execs: List[Any]
) -> None:
    handoff = _new(tmp_path, origin=chain.ORIGIN_INDEX_CLI)
    _fake_index(monkeypatch, tmp_path, errors=["boom"])
    assert reindex.run_chain_link(handoff) == 6
    assert _index_step(handoff)["rc"] == 6


def test_from_cli_index_a_lock_give_up_exits_5_without_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execs: List[Any]
) -> None:
    handoff = _new(tmp_path, origin=chain.ORIGIN_INDEX_CLI)
    calls = _fake_index(monkeypatch, tmp_path, errors=[])
    monkeypatch.setenv("PODCAST_INDEX_LOCK_WAIT_SECONDS", "0.2")
    (tmp_path / "search").mkdir(exist_ok=True)
    with FileLock(str(_lock_path(tmp_path))):
        rc = reindex.run_chain_link(handoff)
    assert rc == 5 and calls == [] and execs == []
    assert _index_step(handoff)["rc"] == 5


def test_a_lease_kept_alive_at_the_exec_fails_the_derive_link_not_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handoff = _new(tmp_path)
    _fake_index(monkeypatch, tmp_path, errors=[])

    def refuse(handoff: Path, link: str) -> None:
        raise chain.LeaseHeldAtExec("held")

    monkeypatch.setattr(chain, "exec_next", refuse)
    assert reindex.run_chain_link(handoff) == 0
    steps = {s["link"]: s for s in chain.read_handoff(handoff)["steps"]}
    assert steps["index"]["status"] == "succeeded" and steps["derive"]["status"] == "failed"
    assert not _locked_by_someone(tmp_path)


def test_index_corpus_with_the_lock_held_takes_no_filelock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_filelock(out: Path) -> Any:
        raise AssertionError("a second FileLock on the held lock would wait for itself")

    monkeypatch.setattr(indexer, "_index_write_lock", no_filelock)
    monkeypatch.setattr(
        indexer, "_index_corpus_locked", lambda out, cfg, stats, rebuild, backbone: stats
    )
    stats = indexer.index_corpus(str(tmp_path), cfg=None, lock_held=True)  # type: ignore[arg-type]
    assert stats.errors == []


def test_the_held_lock_excludes_filelock_writers_and_waits_for_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fd = indexer.hold_index_write_lock(str(tmp_path), wait=0)
    assert fd is not None and not os.get_inheritable(fd)
    try:
        with pytest.raises(Timeout):
            FileLock(str(_lock_path(tmp_path))).acquire(timeout=0)
        assert indexer.hold_index_write_lock(str(tmp_path), wait=0.2) is None
    finally:
        os.close(fd)
    with FileLock(str(_lock_path(tmp_path))):
        assert indexer.hold_index_write_lock(str(tmp_path), wait=0.2) is None
    fd = indexer.hold_index_write_lock(str(tmp_path), wait=0)
    assert fd is not None
    os.close(fd)


def test_the_watchdog_logs_the_timed_out_line_closes_the_step_and_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    handoff = _new(tmp_path)
    chain.begin_step(handoff, chain.LINK_INDEX)
    exited = threading.Event()
    codes: List[int] = []

    def fake_exit(code: int) -> None:
        codes.append(code)
        exited.set()

    monkeypatch.setattr(reindex, "_hard_exit", fake_exit)
    with caplog.at_level(logging.ERROR):
        timer = reindex._start_watchdog(handoff, str(tmp_path), rc=1, limit=0.1)
        try:
            assert exited.wait(5)
        finally:
            # faulthandler's backstop would end the whole test run a minute later.
            reindex._stop_watchdog(timer)
    assert codes == [1]
    assert (
        "Corpus index subprocess timed out after 0s; corpus is rebuildable via "
        f"`python -m podcast_scraper.search.reindex {tmp_path}`" in caplog.text
    )
    step = _index_step(handoff)
    assert (step["status"], step["rc"]) == ("failed", 1)


def test_main_with_chain_runs_the_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[Path] = []

    def fake_link(handoff: Path) -> int:
        seen.append(Path(handoff))
        return 0

    monkeypatch.setattr(reindex, "run_chain_link", fake_link)
    assert reindex.main(["--chain", str(tmp_path / "handoff.json")]) == 0
    assert seen == [tmp_path / "handoff.json"]
