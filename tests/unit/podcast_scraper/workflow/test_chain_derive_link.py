"""RFC-145 §1, §5, §6: the nightly chain's derive link, and the events every link emits.

The derive link runs the themes, then ``stage_hooks.corpus_indexed``, then advances the
fingerprint manifest only when both succeeded. It holds the index write lock it inherited from the
index link, and never takes a second one. A failed derivation never changes the chain's exit
code; it is reported as a ``corpus_derive.completed`` event whose status is exactly ``failed``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from filelock import FileLock

from podcast_scraper import stage_hooks
from podcast_scraper.workflow import chain, derive

pytestmark = [pytest.mark.unit]


class _Delta:
    def __init__(self, is_empty: bool = False) -> None:
        self.is_empty = is_empty
        self.fingerprints = {"e1": "f1"}

    def summary(self) -> Dict[str, Any]:
        return {"changed": 0 if self.is_empty else 1, "removed": 0, "total": 1, "forced": False}

    def changed_metadata_relpaths(self, root: Path) -> List[str]:
        return [] if self.is_empty else ["feeds/a/metadata/e1.metadata.json"]


def _new(
    corpus: Path,
    *,
    delta: Any = None,
    origin: str = chain.ORIGIN_PIPELINE,
    index_rc: int = 0,
) -> Path:
    handoff = chain.new_chain(
        corpus,
        config_dump={"output_dir": str(corpus), "topic_cluster_threshold": 0.61},
        delta=_Delta() if delta is None else delta,
        origin=origin,
    )
    chain.begin_step(handoff, chain.LINK_INDEX)
    chain.end_step(
        handoff, chain.LINK_INDEX, status="succeeded" if index_rc == 0 else "failed", rc=index_rc
    )
    return handoff


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, Any]]:
    seen: List[Dict[str, Any]] = []

    def fake_emit(event_type: str, **fields: Any) -> Optional[str]:
        seen.append({"event_type": event_type, **fields})
        return None

    monkeypatch.setattr(chain, "emit_event", fake_emit)
    return seen


@pytest.fixture
def work(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    state: Dict[str, Any] = {"order": [], "themes": "ok", "hooks": True, "manifest": None}

    def themes(corpus: Path, *, threshold: Optional[float]) -> None:
        state["order"].append(("themes", threshold))
        if state["themes"] == "raise":
            raise RuntimeError("themes broke")

    def hooks(corpus: Path) -> bool:
        state["order"].append(("corpus_indexed", None))
        return bool(state["hooks"])

    def manifest(corpus: Path, fingerprints: Dict[str, str]) -> None:
        state["manifest"] = dict(fingerprints)

    monkeypatch.setattr(derive, "_build_themes", themes)
    monkeypatch.setattr(stage_hooks, "corpus_indexed", hooks)
    monkeypatch.setattr(derive, "write_fingerprint_manifest", manifest)
    monkeypatch.setattr(derive, "_themes_current", lambda corpus: False)
    return state


def _derive_step(handoff: Path) -> Dict[str, Any]:
    steps: List[Dict[str, Any]] = chain.read_handoff(handoff)["steps"]
    return [s for s in steps if s["link"] == chain.LINK_DERIVE][-1]


def _one(events: List[Dict[str, Any]], event_type: str) -> Dict[str, Any]:
    found = [e for e in events if e["event_type"] == event_type]
    assert len(found) == 1, (event_type, events)
    return found[0]


def test_themes_then_hooks_then_the_manifest_and_the_chain_ends_clean(
    tmp_path: Path, work: Dict[str, Any], events: List[Dict[str, Any]]
) -> None:
    handoff = _new(tmp_path)
    assert derive.run_chain_link(handoff) == 0
    assert work["order"] == [("themes", 0.61), ("corpus_indexed", None)]
    assert work["manifest"] == {"e1": "f1"}
    assert not handoff.parent.exists()
    done = _one(events, "corpus_derive.completed")
    assert done["status"] == "succeeded" and done["chain_id"]
    assert done["error_class"] is None and done["duration_s"] >= 0
    chain_done = _one(events, "nightly_chain.completed")
    assert chain_done["exit_code"] == 0
    assert [(s["link"], s["status"]) for s in chain_done["steps"]] == [
        ("index", "succeeded"),
        ("derive", "succeeded"),
    ]


def test_failed_themes_still_run_the_hooks_and_leave_the_manifest_and_the_exit_code(
    tmp_path: Path, work: Dict[str, Any], events: List[Dict[str, Any]]
) -> None:
    work["themes"] = "raise"
    handoff = _new(tmp_path)
    assert derive.run_chain_link(handoff) == 0
    assert [o[0] for o in work["order"]] == ["themes", "corpus_indexed"]
    assert work["manifest"] is None
    assert _derive_step(handoff)["status"] == "failed"
    done = _one(events, "corpus_derive.completed")
    assert done["status"] == "failed" and done["error_class"] == "ThemesFailed"
    assert handoff.parent.is_dir()


def test_a_failed_hook_leaves_the_manifest(
    tmp_path: Path, work: Dict[str, Any], events: List[Dict[str, Any]]
) -> None:
    work["hooks"] = False
    handoff = _new(tmp_path)
    assert derive.run_chain_link(handoff) == 0
    assert work["manifest"] is None
    done = _one(events, "corpus_derive.completed")
    assert done["status"] == "failed" and done["error_class"] == "HooksFailed"


def test_an_empty_delta_with_current_themes_skips_both_and_writes_no_manifest(
    tmp_path: Path,
    work: Dict[str, Any],
    events: List[Dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(derive, "_themes_current", lambda corpus: True)
    handoff = _new(tmp_path, delta=_Delta(is_empty=True))
    assert derive.run_chain_link(handoff) == 0
    assert work["order"] == [] and work["manifest"] is None
    assert _one(events, "corpus_derive.completed")["status"] == "succeeded"


def test_an_empty_delta_with_stale_themes_rebuilds_them_and_skips_the_hooks_and_the_manifest(
    tmp_path: Path, work: Dict[str, Any], events: List[Dict[str, Any]]
) -> None:
    handoff = _new(tmp_path, delta=_Delta(is_empty=True))
    assert derive.run_chain_link(handoff) == 0
    assert work["order"] == [("themes", 0.61)]
    assert work["manifest"] is None


def test_no_delta_runs_everything_and_writes_no_manifest(
    tmp_path: Path, work: Dict[str, Any], events: List[Dict[str, Any]]
) -> None:
    handoff = chain.new_chain(tmp_path, config_dump={}, delta=None, origin=chain.ORIGIN_INDEX_CLI)
    chain.begin_step(handoff, chain.LINK_INDEX)
    chain.end_step(handoff, chain.LINK_INDEX, status="succeeded", rc=0)
    assert derive.run_chain_link(handoff) == 0
    assert work["order"] == [("themes", None), ("corpus_indexed", None)]
    assert work["manifest"] is None


def test_a_raising_hook_is_a_failed_derivation_not_a_crash(
    tmp_path: Path,
    work: Dict[str, Any],
    events: List[Dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(corpus: Path) -> bool:
        raise RuntimeError("projections")

    monkeypatch.setattr(stage_hooks, "corpus_indexed", boom)
    handoff = _new(tmp_path)
    assert derive.run_chain_link(handoff) == 0
    assert work["manifest"] is None
    done = _one(events, "corpus_derive.completed")
    assert done["status"] == "failed" and done["error_class"] == "RuntimeError"


def test_the_exit_code_comes_from_the_steps_before_it(
    tmp_path: Path, work: Dict[str, Any], events: List[Dict[str, Any]]
) -> None:
    handoff = chain.new_chain(tmp_path, config_dump={}, delta=_Delta(), origin="pipeline")
    for link, rc in ((chain.LINK_PIPELINE, 1), (chain.LINK_INDEX, 0)):
        chain.begin_step(handoff, link)
        chain.end_step(handoff, link, status="failed" if rc else "succeeded", rc=rc)
    assert derive.run_chain_link(handoff) == 1
    assert _one(events, "nightly_chain.completed")["exit_code"] == 1


def test_the_inherited_lock_descriptor_is_closed_when_the_link_ends(
    tmp_path: Path, work: Dict[str, Any], events: List[Dict[str, Any]]
) -> None:
    from podcast_scraper.search import indexer

    handoff = _new(tmp_path)
    fd = indexer.hold_index_write_lock(str(tmp_path), wait=0)
    assert fd is not None
    chain.record_index_lock_fd(handoff, fd)
    assert derive.run_chain_link(handoff) == 0
    with pytest.raises(OSError):
        os.fstat(fd)
    with FileLock(str(tmp_path / "search" / ".index-write.lock")).acquire(timeout=0):
        pass


def test_the_link_takes_no_second_lock_on_the_index_lock_file(
    tmp_path: Path, events: List[Dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real themes gate and builder, and the real corpus_indexed with public's built-in hooks
    # and the projections build (an extension's hooks are its own suite's, RFC-145 Testing): a
    # FileLock on the inherited lock's file would wait up to two hours for this process itself.
    # Recorded, not only raised: the link turns a raise into a failed derivation.
    from podcast_scraper.builtin_stage_hooks import BUILTIN

    lock_file = os.path.abspath(str(tmp_path / "search" / ".index-write.lock"))
    real_init = FileLock.__init__
    constructed: List[str] = []

    def guarded(self: Any, path: Any, *a: Any, **k: Any) -> None:
        if os.path.abspath(str(path)) == lock_file:
            constructed.append(str(path))
            raise AssertionError("the derive link constructed a FileLock on the index lock")
        real_init(self, path, *a, **k)

    monkeypatch.setattr(FileLock, "__init__", guarded)
    monkeypatch.setattr(stage_hooks, "_all", lambda: iter([BUILTIN]))
    monkeypatch.setattr(derive, "write_fingerprint_manifest", lambda corpus, fp: None)
    derive.run_chain_link(_new(tmp_path))
    assert constructed == []
    _one(events, "corpus_derive.completed")


def test_a_missing_handoff_fails_the_link_with_1(tmp_path: Path) -> None:
    assert derive.main(["--chain", str(tmp_path / "nope" / "handoff.json")]) == 1


def test_the_index_link_emits_its_completed_event(
    tmp_path: Path, events: List[Dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from podcast_scraper import config
    from podcast_scraper.search import indexer, reindex

    cfg = config.Config(rss="https://example.com/feed.xml", output_dir=str(tmp_path))
    handoff = chain.new_chain(
        tmp_path, config_dump=cfg.model_dump(mode="json"), delta=_Delta(), origin="pipeline"
    )
    monkeypatch.setattr(
        indexer, "index_corpus", lambda *a, **k: SimpleNamespace(errors=["x"], lock_gave_up=False)
    )
    assert reindex.run_chain_link(handoff) == 1
    done = _one(events, "corpus_index.completed")
    assert done["status"] == "failed" and done["error_class"] == "IndexFailed"
    assert _one(events, "nightly_chain.completed")["exit_code"] == 1


def test_a_handoff_line_names_the_chain(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    handoff = _new(tmp_path)
    data = json.loads(handoff.read_text(encoding="utf-8"))
    with caplog.at_level(logging.INFO):
        chain.link_completed(handoff, chain.LINK_DERIVE, status="succeeded", duration_s=0.0)
    assert data["chain_id"] in caplog.text
