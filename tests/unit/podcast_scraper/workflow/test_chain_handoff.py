"""RFC-145 §1, §4, §5: the nightly chain's handoff file, its steps, its exit code, and the exec.

The chain is three processes in one container: pipeline, then index, then derive, each replacing
itself with the next (``os.execv``). The handoff directory carries what the next link needs, and
every link records its own step in it, so the API can tell which link died.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper.workflow import chain

pytestmark = [pytest.mark.unit]


class _Delta:
    is_empty = False
    fingerprints = {"e1": "f1", "e2": "f2"}

    def summary(self) -> Dict[str, Any]:
        return {"changed": 1, "removed": 0, "total": 2, "forced": False}

    def changed_metadata_relpaths(self, root: Path) -> List[str]:
        return ["feeds/a/metadata/e1.metadata.json"]


def _new(tmp_path: Path, **kw: Any) -> Path:
    return chain.new_chain(
        tmp_path,
        config_dump={"output_dir": str(tmp_path), "topic_cluster_threshold": 0.7},
        delta=kw.pop("delta", _Delta()),
        origin=kw.pop("origin", chain.ORIGIN_PIPELINE),
        **kw,
    )


def test_the_handoff_round_trips(tmp_path: Path) -> None:
    path = _new(tmp_path, rebuild=True)
    h = chain.read_handoff(path)
    assert h["schema"] == chain.SCHEMA and h["origin"] == "pipeline" and h["rebuild"] is True
    assert path.parent.parent == tmp_path / ".podcast_scraper" / "chain"
    assert chain.handoff_config(path)["topic_cluster_threshold"] == 0.7
    delta = h["corpus_delta"]
    assert (delta["computed"], delta["is_empty"], delta["summary"]["changed"]) == (True, False, 1)
    assert chain.handoff_changed_paths(path) == ["feeds/a/metadata/e1.metadata.json"]
    assert chain.handoff_fingerprints(path) == {"e1": "f1", "e2": "f2"}
    assert not list(path.parent.glob("*.tmp"))


def test_no_delta_is_recorded_as_not_computed(tmp_path: Path) -> None:
    h = chain.read_handoff(_new(tmp_path, delta=None))
    assert h["corpus_delta"] == {"computed": False, "is_empty": False, "summary": None}
    assert chain.handoff_changed_paths(_new(tmp_path, delta=None)) is None


@pytest.mark.parametrize("content", [None, "{not json", '{"schema": 99}'])
def test_a_missing_or_unreadable_handoff_is_refused(tmp_path: Path, content: Any) -> None:
    path = tmp_path / "handoff.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(chain.HandoffError):
        chain.read_handoff(path)


def test_each_link_opens_and_closes_its_own_step(tmp_path: Path) -> None:
    path = _new(tmp_path)
    chain.begin_step(path, chain.LINK_PIPELINE)
    chain.end_step(path, chain.LINK_PIPELINE, status="succeeded", rc=0)
    chain.begin_step(path, chain.LINK_INDEX)
    steps = chain.read_handoff(path)["steps"]
    assert [(s["link"], s["status"], s["rc"]) for s in steps] == [
        ("pipeline", "succeeded", 0),
        ("index", "running", None),
    ]
    assert steps[0]["ended_at"] and steps[1]["ended_at"] is None
    assert chain.read_handoff(path)["next"] == "index"


@pytest.mark.parametrize(
    "origin, steps, want",
    [
        ("pipeline", [("pipeline", 0), ("index", 0), ("derive", 0)], 0),
        ("pipeline", [("pipeline", 1), ("index", 0), ("derive", 0)], 1),
        ("pipeline", [("pipeline", 0), ("index", 1)], 1),
        ("pipeline", [("pipeline", 0), ("index", 0), ("derive", 3)], 0),
        ("index_cli", [("index", 6)], 6),
        ("index_cli", [("index", 5)], 5),
        ("index_cli", [("index", 0), ("derive", 3)], 0),
    ],
)
def test_the_exit_code(tmp_path: Path, origin: str, steps: List[Any], want: int) -> None:
    path = _new(tmp_path, origin=origin)
    for link, rc in steps:
        chain.begin_step(path, link)
        chain.end_step(path, link, status="succeeded" if rc == 0 else "failed", rc=rc)
    assert chain.chain_exit_code(chain.read_handoff(path)) == want


def test_a_succeeded_chain_removes_its_directory_and_a_failed_one_stays(tmp_path: Path) -> None:
    ok = _new(tmp_path)
    for link in ("pipeline", "index", "derive"):
        chain.begin_step(ok, link)
        chain.end_step(ok, link, status="succeeded", rc=0)
    chain.finish(ok)
    assert not ok.parent.exists()
    bad = _new(tmp_path)
    chain.begin_step(bad, "index")
    chain.end_step(bad, "index", status="failed", rc=1)
    chain.finish(bad)
    assert bad.exists()


def test_chain_directories_older_than_seven_days_are_pruned(tmp_path: Path) -> None:
    old, new = _new(tmp_path).parent, _new(tmp_path).parent
    week = time.time() - 8 * 86400
    os.utime(old, (week, week))
    assert chain.prune_old_chains(tmp_path) == 1
    assert (old.exists(), new.exists()) == (False, True)


def test_exec_next_runs_the_exit_handlers_then_execs_the_next_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _new(tmp_path)
    order: List[Any] = []
    monkeypatch.setattr(chain.atexit, "_run_exitfuncs", lambda: order.append("atexit"))

    def execv(prog: str, argv: List[str]) -> None:
        order.append(argv)
        raise SystemExit(0)

    monkeypatch.setattr(chain.os, "execv", execv)
    with pytest.raises(SystemExit):
        chain.exec_next(path, chain.LINK_DERIVE)
    assert order[0] == "atexit"
    assert order[1][1:] == ["-m", "podcast_scraper.workflow.derive", "--chain", str(path)]
    assert chain.read_handoff(path)["next"] == "derive"


def test_exec_next_refuses_while_a_lease_is_kept_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _new(tmp_path)
    monkeypatch.setattr(chain.os, "execv", lambda *a: pytest.fail("must not exec"))
    stop = threading.Event()
    beat = threading.Thread(target=stop.wait, name="lease-heartbeat-build:groupings", daemon=True)
    beat.start()
    try:
        with pytest.raises(chain.LeaseHeldAtExec, match="build:groupings"):
            chain.exec_next(path, chain.LINK_INDEX)
    finally:
        stop.set()
        beat.join()


def test_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(chain.CHAIN_ENV, raising=False)
    assert chain.chain_enabled() is False
    for on in ("1", "true", " ON "):
        monkeypatch.setenv(chain.CHAIN_ENV, on)
        assert chain.chain_enabled() is True
    monkeypatch.setenv(chain.CHAIN_ENV, "0")
    assert chain.chain_enabled() is False


def test_a_written_handoff_is_json(tmp_path: Path) -> None:
    assert json.loads(_new(tmp_path).read_text(encoding="utf-8"))["next"] == "index"
