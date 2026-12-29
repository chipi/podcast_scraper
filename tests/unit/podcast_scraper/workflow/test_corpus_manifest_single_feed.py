"""Single-feed corpus_manifest stamping (#807)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper import config
from podcast_scraper.workflow.corpus_operations import (
    _manifest_feed_rows_to_results,
    CORPUS_MANIFEST_FILE,
    corpus_parent_for_manifest_stamp_from_cfg,
    CORPUS_RUN_SUMMARY_FILE,
    MultiFeedFeedResult,
    upsert_corpus_manifest_feed,
    utc_iso_now,
    write_corpus_run_summary,
)
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401

pytestmark = pytest.mark.usefixtures("over_rows")


@pytest.fixture(autouse=True)
def _no_batch_finalized_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extensions' ``batch_finalized`` hooks measure the served rows (Common's naming coverage
    raises when it finds none); this test's batch has none."""
    from podcast_scraper import stage_hooks

    monkeypatch.setattr(stage_hooks, "batch_finalized", lambda _parent: None)


def test_single_feed_run_writes_corpus_run_summary(tmp_path: Path) -> None:
    """P1.5: single-feed runs refresh corpus_run_summary.json (was --feeds-spec batches only)."""
    parent = tmp_path / "corpus"
    parent.mkdir()
    doc = write_corpus_run_summary(
        str(parent),
        [
            MultiFeedFeedResult(
                "https://a.example/feed.xml", True, None, 2, finished_at=utc_iso_now()
            )
        ],
        overall_ok=True,
    )
    assert (parent / CORPUS_RUN_SUMMARY_FILE).is_file()
    on_disk = json.loads((parent / CORPUS_RUN_SUMMARY_FILE).read_text(encoding="utf-8"))
    assert on_disk == doc
    assert on_disk["overall_ok"] is True
    assert len(on_disk["feeds"]) == 1
    assert on_disk["feeds"][0]["episodes_processed"] == 2
    assert "cost_rollup" in on_disk  # corpus-wide rollup present


def test_upsert_corpus_manifest_feed_writes_produced_by(tmp_path: Path) -> None:
    parent = tmp_path / "corpus"
    parent.mkdir()
    upsert_corpus_manifest_feed(
        str(parent),
        MultiFeedFeedResult(
            "https://example.com/feed.xml",
            True,
            None,
            3,
            finished_at=utc_iso_now(),
        ),
    )
    doc = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert doc["produced_by"]["code_version"]
    assert doc["produced_by"]["git_sha"]
    assert len(doc["feeds"]) == 1
    assert doc["feeds"][0]["episodes_processed"] == 3


def test_upsert_preserves_other_feed_rows(tmp_path: Path) -> None:
    parent = tmp_path / "corpus"
    parent.mkdir()
    upsert_corpus_manifest_feed(
        str(parent),
        MultiFeedFeedResult("https://a.example/feed.xml", True, None, 1, finished_at=utc_iso_now()),
    )
    upsert_corpus_manifest_feed(
        str(parent),
        MultiFeedFeedResult("https://b.example/feed.xml", True, None, 2, finished_at=utc_iso_now()),
    )
    doc = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    urls = {f["feed_url"] for f in doc["feeds"]}
    assert urls == {"https://a.example/feed.xml", "https://b.example/feed.xml"}


def test_corpus_parent_for_manifest_stamp_single_feed_layout(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "feeds").mkdir(parents=True)
    cfg = config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "output_dir": str(corpus),
            "single_feed_uses_corpus_layout": True,
            "openai_api_key": "sk-test",
        }
    )
    assert corpus_parent_for_manifest_stamp_from_cfg(cfg) == str(corpus.resolve())


def test_corpus_parent_for_manifest_stamp_feeds_dir(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "feeds").mkdir(parents=True)
    cfg = config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "output_dir": str(corpus),
            "openai_api_key": "sk-test",
        }
    )
    assert corpus_parent_for_manifest_stamp_from_cfg(cfg) == str(corpus.resolve())


def test_manifest_feed_rows_to_results_parses_failure_kind() -> None:
    rows = [
        {
            "feed_url": "https://x.example/f.xml",
            "ok": False,
            "failure_kind": "soft",
            "episodes_processed": 1,
        },
        "not-a-dict",
        {"feed_url": "", "ok": True},
    ]
    out = _manifest_feed_rows_to_results(rows)
    assert len(out) == 1
    assert out[0].failure_kind == "soft"


_A, _B, _C = (f"https://{h}.example/feed.xml" for h in ("a", "b", "c"))


def _fr(url: str, n: int = 1) -> MultiFeedFeedResult:  # noqa: F811
    return MultiFeedFeedResult(url, True, None, n, finished_at=utc_iso_now())


def _two_feed_corpus(tmp_path: Path) -> Path:
    """A corpus whose manifest lists feeds A and B, each with its workspace under ``feeds/``."""
    from podcast_scraper.utils import filesystem

    parent = tmp_path / "corpus"
    for feed in (_A, _B):
        (parent / "feeds" / filesystem.feed_workspace_dirname(feed)).mkdir(parents=True)
        upsert_corpus_manifest_feed(str(parent), _fr(feed))
    doc = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert sorted(f["feed_url"] for f in doc["feeds"]) == [_A, _B]
    return parent


def test_a_missing_manifest_beside_other_feeds_only_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Other feeds' workspaces do not prove a manifest was lost: a corpus can have them and never
    have had one (test_mixed_corpus_guards' fixture corpus has 14 and no manifest). With no stored
    row (the test removes the one the stamps wrote) the upsert creates the file, with a warning
    that names them."""
    import logging

    from podcast_scraper.enrichment import rows_inputs

    parent = _two_feed_corpus(tmp_path)
    (parent / CORPUS_MANIFEST_FILE).unlink()
    monkeypatch.setattr(rows_inputs, "meta_value", lambda key: None)
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.workflow.corpus_operations"):
        upsert_corpus_manifest_feed(str(parent), _fr(_C))
    doc = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert [f["feed_url"] for f in doc["feeds"]] == [_C]
    assert "2 other feeds' workspaces" in caplog.text


def test_an_unreadable_manifest_is_refused_and_left_as_it_is(tmp_path: Path) -> None:
    """An unreadable manifest used to be logged and overwritten with this feed's row alone."""

    from podcast_scraper.workflow.corpus_operations import CorpusManifestMissing

    parent = _two_feed_corpus(tmp_path)
    (parent / CORPUS_MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(CorpusManifestMissing, match="unreadable"):
        upsert_corpus_manifest_feed(str(parent), _fr(_C))
    assert (parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8") == "{not json"


def test_a_failed_row_write_leaves_the_file_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fable review P-L2: the file was written before the corpus_meta row, so a row that failed
    left the file ahead of the row the dashboard reads, and the rollback route's re-aggregation
    logged it as a plain failure. The row goes first: a failed row write changes nothing."""
    from podcast_scraper.enrichment import rows_inputs
    from podcast_scraper.workflow.corpus_operations import write_corpus_manifest

    parent = _two_feed_corpus(tmp_path)
    before = (parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8")

    def refused(key: str, doc: object) -> None:
        raise RuntimeError("the corpus_meta write failed")

    monkeypatch.setattr(rows_inputs, "put_meta", refused)
    with pytest.raises(RuntimeError, match="corpus_meta"):
        write_corpus_manifest(str(parent), [_fr(_A, 9)])
    assert (parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8") == before


class _BatchCfg:
    vector_search = False


def _finalize(parent: Path, batch: list) -> None:
    from podcast_scraper.workflow.corpus_operations import finalize_multi_feed_batch

    log = parent / "corpus_incidents.jsonl"
    log.touch()
    finalize_multi_feed_batch(
        str(parent), _BatchCfg(), batch, incident_log_path=str(log)  # type: ignore[arg-type]
    )


def test_a_batch_over_some_feeds_keeps_the_other_feeds_rows(tmp_path: Path) -> None:
    """Fable review P-M1: the batch's finalize wrote the manifest (and, served from rows, the
    corpus_meta row) from the batch's feeds alone, while the single-feed upsert keeps the others:
    a partial batch dropped every other feed from what the dashboard and health read."""
    parent = _two_feed_corpus(tmp_path)
    _finalize(parent, [_fr(_A, 7), _fr(_C, 3)])
    doc = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    by_url = {f["feed_url"]: f for f in doc["feeds"]}
    assert sorted(by_url) == [_A, _B, _C]
    assert by_url[_A]["episodes_processed"] == 7 and by_url[_C]["episodes_processed"] == 3


def test_a_batch_refuses_an_unreadable_manifest_as_the_upsert_does(tmp_path: Path) -> None:
    from podcast_scraper.workflow.corpus_operations import CorpusManifestMissing

    parent = _two_feed_corpus(tmp_path)
    (parent / CORPUS_MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(CorpusManifestMissing, match="unreadable"):
        _finalize(parent, [_fr(_A)])
    assert (parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8") == "{not json"


@pytest.mark.parametrize(
    "body", ["{}", "[]", '{"feeds": {}}', '{"feeds": null}', '"feeds"'], ids=repr
)
def test_a_manifest_that_parses_but_holds_no_feeds_list_is_refused(
    tmp_path: Path, body: str
) -> None:
    """Fable review P-M3: JSON that is not ``{"feeds": [...]}`` read as no feeds and was
    overwritten with this feed's row alone, as an unreadable one was before."""
    from podcast_scraper.workflow.corpus_operations import CorpusManifestMissing

    parent = _two_feed_corpus(tmp_path)
    (parent / CORPUS_MANIFEST_FILE).write_text(body, encoding="utf-8")
    with pytest.raises(CorpusManifestMissing, match="no feeds list"):
        upsert_corpus_manifest_feed(str(parent), _fr(_C))
    assert (parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8") == body


def test_a_stored_manifest_row_means_the_file_was_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The feeds' workspaces need not be on disk (a restore from rows leaves them out); the
    cut-over's ``corpus_manifest`` row says the corpus had a manifest."""

    from podcast_scraper.enrichment import rows_inputs
    from podcast_scraper.workflow.corpus_operations import CorpusManifestMissing

    parent = tmp_path / "corpus"
    parent.mkdir()
    monkeypatch.setattr(
        rows_inputs,
        "meta_value",
        lambda key: (
            {"feeds": [{"feed_url": _A}, {"feed_url": _B}]} if key == "corpus_manifest" else None
        ),
    )
    with pytest.raises(CorpusManifestMissing, match="corpus_manifest"):
        upsert_corpus_manifest_feed(str(parent), _fr(_C))
    assert not (parent / CORPUS_MANIFEST_FILE).exists()


def test_a_new_corpus_or_its_first_feed_still_writes_its_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No manifest, no other feed's workspace and no stored row: a new corpus, written as before.
    The run's own workspace exists by the time it stamps the manifest, and is not another feed."""
    from podcast_scraper.enrichment import rows_inputs
    from podcast_scraper.utils import filesystem

    parent = tmp_path / "corpus"
    (parent / "feeds" / filesystem.feed_workspace_dirname(_A)).mkdir(parents=True)
    upsert_corpus_manifest_feed(str(parent), _fr(_A))
    doc = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert [f["feed_url"] for f in doc["feeds"]] == [_A]

    rows_parent = tmp_path / "rows"
    rows_parent.mkdir()
    monkeypatch.setattr(rows_inputs, "meta_value", lambda key: None)
    upsert_corpus_manifest_feed(str(rows_parent), _fr(_B))
    doc = json.loads((rows_parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert [f["feed_url"] for f in doc["feeds"]] == [_B]
