"""RFC-145 §1, §2, Decision 3: where a chain starts, behind ``PODCAST_NIGHTLY_CHAIN``.

The multi-feed batch finalize, the one-feed finalize and ``cli index --with-clusters`` write the
handoff where they index today, and ``cli.main`` execs the index link after the run's own
``pipeline_run.completed``. A process ``cli.main`` did not arm, or one without the flag, keeps
today's shape: nothing writes a handoff that nothing would exec.
"""

from __future__ import annotations

import logging
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock, patch

import pytest

from podcast_scraper import cli, config, stage_hooks
from podcast_scraper.workflow import chain, corpus_operations, orchestration
from podcast_scraper.workflow.corpus_operations import MultiFeedFeedResult
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("over_rows")]


@pytest.fixture(autouse=True)
def _no_batch_finalized_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extensions' ``batch_finalized`` hooks measure the served rows (Common's naming coverage
    raises when it finds none); this test's batch has none."""
    from podcast_scraper import stage_hooks

    monkeypatch.setattr(stage_hooks, "batch_finalized", lambda _parent: None)


_LOG = logging.getLogger(__name__)


class _Exec(Exception):
    pass


@pytest.fixture(autouse=True)
def _fresh_chain_state() -> Iterator[None]:
    chain._reset_for_tests()
    yield
    chain._reset_for_tests()


@pytest.fixture
def armed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(chain.CHAIN_ENV, "1")
    chain.arm()


@pytest.fixture
def execs(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    seen: List[Any] = []

    def fake_exec(handoff: Path, link: str) -> None:
        seen.append((Path(handoff), link))
        raise _Exec()

    monkeypatch.setattr(chain, "exec_next", fake_exec)
    return seen


def test_the_chain_is_armed_only_by_main_and_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(chain.CHAIN_ENV, "1")
    assert chain.armed() is False
    chain.arm()
    assert chain.armed() is True
    monkeypatch.delenv(chain.CHAIN_ENV)
    assert chain.armed() is False


class _Cfg(SimpleNamespace):
    def model_copy(self, update: Any) -> "_Cfg":
        return _Cfg(**{**vars(self), **update})

    def model_dump(self, mode: Any = None) -> Dict[str, Any]:
        return {k: v for k, v in vars(self).items()}


class _Delta:
    is_empty = False
    fingerprints = {"e1": "f1"}

    def summary(self) -> Dict[str, Any]:
        return {"changed": 1, "removed": 0, "total": 1, "forced": False}

    def changed_metadata_relpaths(self, root: Path) -> List[str]:
        return ["feeds/a/metadata/e1.metadata.json"]


def _finalize_batch(corpus: Path) -> Dict[str, Any]:
    cfg: Any = _Cfg(vector_search=True, rss_url="https://feeds.example/a.xml", rss_urls=None)
    result = MultiFeedFeedResult(
        feed_url="https://feeds.example/a.xml",
        ok=True,
        error=None,
        episodes_processed=1,
        finished_at="2026-12-29T12:00:00Z",
    )
    calls: Dict[str, Any] = {}
    with (
        patch("podcast_scraper.workflow.orchestration._maybe_spawn_enrichment_after_pipeline"),
        patch("podcast_scraper.corpus_delta.compute_corpus_delta", return_value=_Delta()),
        patch("podcast_scraper.search.reindex.run_index_in_subprocess") as index,
        patch("podcast_scraper.search.groupings.build_topic_clusters_for_corpus") as themes,
        patch.object(stage_hooks, "corpus_indexed") as hooks,
        patch.object(stage_hooks, "corpus_derived") as derived,
        patch("podcast_scraper.corpus_delta.write_fingerprint_manifest") as manifest,
    ):
        calls["summary"] = corpus_operations.finalize_multi_feed_batch(str(corpus), cfg, [result])
        calls.update(
            index=index.call_count,
            themes=themes.call_count,
            hooks=hooks.call_count,
            derived=derived.call_count,
            manifest=manifest.call_count,
        )
    return calls


def test_an_armed_batch_finalize_writes_the_handoff_instead_of_indexing(
    tmp_path: Path, armed: None
) -> None:
    calls = _finalize_batch(tmp_path)
    assert (calls["index"], calls["themes"], calls["hooks"], calls["manifest"]) == (0, 0, 0, 0)
    assert calls["derived"] == 1
    assert "corpus_index" not in calls["summary"]
    handoff = chain.take_pending()
    assert handoff is not None
    data = chain.read_handoff(handoff)
    assert data["origin"] == chain.ORIGIN_PIPELINE and data["next"] == chain.LINK_INDEX
    assert [(s["link"], s["status"]) for s in data["steps"]] == [("pipeline", "running")]
    assert chain.handoff_config(handoff)["output_dir"] == str(tmp_path)
    assert chain.handoff_changed_paths(handoff) == ["feeds/a/metadata/e1.metadata.json"]
    assert chain.handoff_fingerprints(handoff) == {"e1": "f1"}


def test_an_unarmed_batch_finalize_indexes_as_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(chain.CHAIN_ENV, "1")
    calls = _finalize_batch(tmp_path)
    assert calls["index"] == 1 and chain.take_pending() is None
    assert not (tmp_path / ".podcast_scraper" / "chain").exists()


def test_the_handoff_write_prunes_week_old_chains(tmp_path: Path, armed: None) -> None:
    old = chain.chain_root(tmp_path) / "20261201T000000Z-aaaaaa"
    old.mkdir(parents=True)
    import os

    os.utime(old, (0, 0))
    _finalize_batch(tmp_path)
    assert not old.exists()


def test_main_closes_the_pipeline_step_and_execs_after_the_run_event(
    tmp_path: Path, armed: None, execs: List[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    order: List[str] = []
    handoff_box: List[Path] = []

    def fake_main(argv: Any, **kw: Any) -> int:
        handoff_box.append(chain.start_pipeline_chain(tmp_path, config_dump={}, delta=_Delta()))
        return 1

    real_finish = cli._PipelineRunEvents.finish

    def finish(self: Any, *a: Any, **k: Any) -> None:
        order.append("pipeline_run.completed")
        real_finish(self, *a, **k)

    def fake_exec(handoff: Path, link: str) -> None:
        order.append(f"exec {link}")
        raise _Exec()

    monkeypatch.setattr(cli, "_main", fake_main)
    monkeypatch.setattr(cli._PipelineRunEvents, "finish", finish)
    monkeypatch.setattr(chain, "exec_next", fake_exec)
    with pytest.raises(_Exec):
        cli.main(["x"])
    assert order == ["pipeline_run.completed", "exec index"]
    step = chain.read_handoff(handoff_box[0])["steps"][0]
    assert (step["link"], step["status"], step["rc"]) == ("pipeline", "failed", 1)


def test_main_without_a_handoff_returns_the_runs_code(
    armed: None, execs: List[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_main", lambda argv, **kw: 3)
    assert cli.main(["x"]) == 3 and execs == []


def test_a_lease_kept_alive_at_the_first_exec_fails_the_index_step(
    tmp_path: Path, armed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(handoff: Path, link: str) -> None:
        raise chain.LeaseHeldAtExec("held")

    monkeypatch.setattr(chain, "exec_next", refuse)
    handoff = chain.start_pipeline_chain(tmp_path, config_dump={}, delta=_Delta())
    assert chain.run_pending(0) == 1
    steps = {s["link"]: s for s in chain.read_handoff(handoff)["steps"]}
    assert steps["pipeline"]["status"] == "succeeded"
    assert (steps["index"]["status"], steps["index"]["rc"]) == ("failed", 1)


def test_the_interim_checkpoints_are_off_in_an_armed_run(armed: None) -> None:
    cfg = config.Config(rss="https://example.com/feed.xml", vector_search=True)
    manager = orchestration._InterimCheckpointManager(cfg, "/corpus", MagicMock())
    assert manager.is_enabled() is False


def test_the_interim_checkpoints_stay_on_unarmed() -> None:
    cfg = config.Config(rss="https://example.com/feed.xml", vector_search=True)
    manager = orchestration._InterimCheckpointManager(cfg, "/corpus", MagicMock())
    assert manager.is_enabled() is True


def _finalize_one_feed(output_dir: Path, **fields: Any) -> Dict[str, Any]:
    cfg = config.Config(
        rss="https://example.com/feed.xml",
        dry_run=False,
        run_id="test-run",
        vector_search=True,
        output_dir=str(output_dir),
        **fields,
    )
    calls: Dict[str, Any] = {}
    with (
        patch("podcast_scraper.search.indexer.maybe_index_corpus") as index,
        patch.object(orchestration, "_maybe_build_topic_clusters_after_index") as themes,
        patch.object(stage_hooks, "corpus_indexed") as hooks,
        patch.object(stage_hooks, "corpus_derived") as derived,
        patch("podcast_scraper.corpus_delta.write_fingerprint_manifest") as manifest,
        patch.object(orchestration, "_compute_corpus_delta_safe", return_value=_Delta()),
        patch.object(orchestration, "_finalize_enrich_edges"),
        patch.object(orchestration.wf_helpers, "generate_pipeline_summary", return_value=(1, "")),
        patch.object(orchestration.wf_helpers, "cleanup_pipeline"),
        patch.object(orchestration, "_log_episode_results"),
    ):
        orchestration._finalize_pipeline(
            cfg,
            1,
            MagicMock(),
            str(output_dir),
            None,
            MagicMock(),
            [],
            None,
            None,
            None,
            None,
        )
        calls.update(
            index=index.call_count,
            themes=themes.call_count,
            hooks=hooks.call_count,
            derived=derived.call_count,
            manifest=manifest.call_count,
        )
    return calls


def test_an_armed_one_feed_finalize_writes_the_handoff_instead_of_indexing(
    tmp_path: Path, armed: None
) -> None:
    calls = _finalize_one_feed(tmp_path)
    assert (calls["index"], calls["themes"], calls["hooks"], calls["manifest"]) == (0, 0, 0, 0)
    assert calls["derived"] == 1
    handoff = chain.take_pending()
    assert handoff is not None
    assert chain.handoff_config(handoff)["output_dir"] == str(tmp_path)
    assert chain.handoff_fingerprints(handoff) == {"e1": "f1"}


def test_an_armed_one_feed_of_a_batch_writes_no_handoff(tmp_path: Path, armed: None) -> None:
    calls = _finalize_one_feed(tmp_path, skip_auto_vector_index=True)
    assert chain.take_pending() is None and calls["manifest"] == 1


def test_an_unarmed_one_feed_finalize_indexes_as_today(tmp_path: Path) -> None:
    calls = _finalize_one_feed(tmp_path)
    assert calls["index"] == 1 and chain.take_pending() is None


def _index_args(corpus: Path, **kw: Any) -> Namespace:
    base: Dict[str, Any] = dict(
        output_dir=str(corpus),
        with_clusters=True,
        rebuild=False,
        stats=False,
        reindex_items=None,
        vector_index_path=None,
        embedding_model=None,
        vector_index_types=None,
        config=None,
        profile=None,
    )
    base.update(kw)
    return Namespace(**base)


def test_an_armed_cli_index_with_clusters_writes_an_index_cli_handoff(
    tmp_path: Path, armed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.search import cli_handlers

    def never(*a: Any, **k: Any) -> Any:
        raise AssertionError("the chain's index link builds the index")

    monkeypatch.setattr(cli_handlers, "index_corpus", never)
    assert cli_handlers.run_index_cli(_index_args(tmp_path, rebuild=True), _LOG) == 0
    handoff = chain.take_pending()
    assert handoff is not None
    data = chain.read_handoff(handoff)
    assert data["origin"] == chain.ORIGIN_INDEX_CLI and data["rebuild"] is True
    assert data["steps"] == [] and data["corpus_delta"]["computed"] is False
    assert chain.handoff_config(handoff)["output_dir"] == str(tmp_path)


def test_an_armed_cli_index_without_clusters_indexes_as_today(
    tmp_path: Path, armed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.search import cli_handlers

    monkeypatch.setattr(
        cli_handlers,
        "index_corpus",
        lambda *a, **k: SimpleNamespace(
            errors=[],
            episodes_scanned=0,
            episodes_skipped_unchanged=0,
            episodes_reindexed=0,
            vectors_upserted=0,
            lock_gave_up=False,
        ),
    )
    assert cli_handlers.run_index_cli(_index_args(tmp_path, with_clusters=False), _LOG) == 0
    assert chain.take_pending() is None
