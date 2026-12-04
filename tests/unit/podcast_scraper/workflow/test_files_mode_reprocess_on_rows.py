"""A reprocess that reads the corpus dir, on rows (database's review R11 (b)).

Every reprocess stage works from the episode's files on disk. Served from rows after the cut-over
the corpus dir can be empty, or hold only some episodes, and the run then either recorded each
episode unresolved (a run taking its episodes from the feed) or skipped the episodes with no record
without a word (``--reprocess-existing-only``, which the jobs API always passes). Now it is refused
before the run takes the corpus lock, writes its run dir or fetches the feed, naming the episodes,
and the refusal is a hard failure: the run exits non-zero.
"""

# mypy: disable-error-code="call-arg"
# Config(rss_url=...): the field declares alias="rss"; populate-by-name accepts either at runtime.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import cli, config, service
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.models import RssFeed
from podcast_scraper.rss.feeds_spec import RssFeedEntry
from podcast_scraper.server import jobs
from podcast_scraper.workflow import run_pipeline
from podcast_scraper.workflow.corpus_operations import classify_multi_feed_feed_exception
from podcast_scraper.workflow.stages import scraping

pytestmark = [pytest.mark.unit]

FEED_URL = "https://example.com/feed.xml"
STAGES = sorted(config.STAGES_REUSING_ON_DISK_ARTIFACTS)


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The feed's served episodes in rows; the intent itself is tested against a database in
    ``test_db_intents``."""
    ids = ["ep-1", "ep-2"]
    asked: list[str] = []

    def feed_served_episode_ids(cfg: config.Config) -> list[str]:
        asked.append(str(cfg.rss_url))
        return list(ids)

    monkeypatch.setattr(scraping, "_feed_served_episode_ids", feed_served_episode_ids)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    return asked


def _cfg(root: Path, stage: str, **kw: Any) -> config.Config:
    kw["pipeline_stage"] = stage
    if stage in config.STAGES_CALLING_ASR_CLIPS_ONLY:
        kw.setdefault("transcription_provider", "tailnet_dgx_whisper")
        kw.setdefault("transcription_fallback_providers", ["whisper"])
        kw.setdefault("dgx_tailnet_host", "dgx.tail-test.ts.net")
    return config.Config(
        rss_url=FEED_URL,
        output_dir=str(root),
        single_feed_uses_corpus_layout=True,
        **kw,
    )


def _record(cfg: config.Config, episode_id: str, n: int) -> None:
    meta = Path(str(cfg.output_dir)) / "run_20260815-120000" / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / f"{n:04d} - {episode_id}.metadata.json").write_text(
        json.dumps(
            {"episode": {"episode_id": episode_id, "guid": episode_id, "title": episode_id}}
        ),
        encoding="utf-8",
    )


def _feed() -> RssFeed:
    return RssFeed(title="F", items=[], base_url=FEED_URL)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No network and no RSS cache: a run that reaches the feed fails on it, not on the check."""

    def no_network(cfg: config.Config) -> Any:
        raise AssertionError("the RSS feed was fetched")

    monkeypatch.setattr(scraping, "fetch_and_parse_feed", no_network)
    monkeypatch.delenv("PODCAST_SCRAPER_RSS_CACHE_DIR", raising=False)


def _listing(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("existing_only", [True, False], ids=["existing-only", "from-the-feed"])
def test_an_empty_corpus_dir_on_rows_is_refused_before_the_run_writes_or_fetches(
    tmp_path: Path, served: list[str], offline: None, stage: str, existing_only: bool
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    cfg = _cfg(corpus, stage, reprocess_existing_only=existing_only)
    before = _listing(corpus)
    with pytest.raises(scraping.FilesModeReprocess) as refused:
        run_pipeline(cfg)
    message = str(refused.value)
    assert stage in message and "files-mode only" in message
    assert "2 of 2" in message and "ep-1" in message and "ep-2" in message
    assert served == [FEED_URL]
    assert classify_multi_feed_feed_exception(refused.value) == "hard"
    assert _listing(corpus) == before == []


@pytest.mark.parametrize("existing_only", [True, False], ids=["jobs-api-argv", "no-flag"])
def test_the_cli_refuses_before_the_corpus_lock_and_exits_non_zero(
    tmp_path: Path,
    served: list[str],
    offline: None,
    existing_only: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The jobs API's own argv (it always adds ``--reprocess-existing-only``), run in-process
    without ``--config``; and the CLI without the flag."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    argv = jobs.build_pipeline_argv(
        corpus,
        corpus / "operator.yaml",
        run_id="r",
        pipeline_stage="relabel_only",
        feed_url=FEED_URL,
    )
    assert "--reprocess-existing-only" in argv
    args = argv[argv.index("--output-dir") :]
    at = args.index("--config")
    del args[at : at + 2]
    if not existing_only:
        args.remove("--reprocess-existing-only")
    assert cli.main(args, apply_log_level_fn=lambda *_: None) == 1
    assert "relabel_only is files-mode only" in caplog.text and "2 of 2" in caplog.text
    assert _listing(corpus) == []


def test_the_jobs_api_runs_every_reprocess_stage_with_existing_only(tmp_path: Path) -> None:
    for stage in STAGES:
        argv = jobs.build_pipeline_argv(
            tmp_path,
            tmp_path / "operator.yaml",
            run_id="r",
            pipeline_stage=stage,
            feed_url=FEED_URL,
        )
        assert "--reprocess-existing-only" in argv
        assert argv[argv.index("--pipeline-stage") + 1] == stage


def test_the_service_refuses_before_the_corpus_lock(
    tmp_path: Path, served: list[str], offline: None
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    result = service.run(_cfg(corpus, "translate_only", reprocess_existing_only=True))
    assert result.success is False
    assert "translate_only is files-mode only" in str(result.error)
    assert _listing(corpus) == []


def test_a_partial_dir_names_only_the_episodes_with_no_record(
    tmp_path: Path, served: list[str]
) -> None:
    cfg = _cfg(tmp_path, "relabel_only", reprocess_existing_only=True)
    _record(cfg, "ep-1", 1)
    with pytest.raises(scraping.FilesModeReprocess) as refused:
        scraping.refuse_files_mode_reprocess_on_rows(cfg)
    assert "1 of 2" in str(refused.value) and "ep-2" in str(refused.value)
    assert "ep-1" not in str(refused.value)


def test_a_work_list_is_checked_only_for_this_feeds_episodes(
    tmp_path: Path, served: list[str]
) -> None:
    """Multi-feed: every feed's config carries the whole work-list, so an id of another feed is
    not this feed's missing episode."""
    cfg = _cfg(tmp_path, "rederive_only", reprocess_episode_ids=["ep-1", "elsewhere"])
    _record(cfg, "ep-1", 1)
    scraping.refuse_files_mode_reprocess_on_rows(cfg)
    episodes = scraping.prepare_episodes_from_feed(_feed(), cfg)
    assert [e.title for e in episodes] == ["ep-1"]


def test_every_record_on_disk_is_not_refused(tmp_path: Path, served: list[str]) -> None:
    cfg = _cfg(tmp_path, "translate_only", reprocess_existing_only=True)
    _record(cfg, "ep-1", 1)
    _record(cfg, "ep-2", 2)
    scraping.refuse_files_mode_reprocess_on_rows(cfg)
    episodes = scraping.prepare_episodes_from_feed(_feed(), cfg)
    assert sorted(e.title for e in episodes) == ["ep-1", "ep-2"]


def test_on_files_and_for_a_full_run_nothing_is_read_from_rows(
    tmp_path: Path, served: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    scraping.refuse_files_mode_reprocess_on_rows(_cfg(tmp_path, "full"))
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS)
    cfg = _cfg(tmp_path, "relabel_only", reprocess_existing_only=True)
    scraping.refuse_files_mode_reprocess_on_rows(cfg)
    with pytest.raises(ValueError, match="no on-disk episode GUIDs") as files:
        scraping.prepare_episodes_from_feed(_feed(), cfg)
    assert not isinstance(files.value, scraping.FilesModeReprocess)
    assert served == []


FEED_2 = "https://example.com/other.xml"


def test_a_cli_batch_is_refused_before_its_lock_naming_every_feed(
    tmp_path: Path, served: list[str], offline: None, caplog: pytest.LogCaptureFixture
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    args = ["--output-dir", str(corpus), FEED_URL, "--rss", FEED_2]
    args += ["--pipeline-stage", "relabel_only", "--reprocess-existing-only", "--no-skip-existing"]
    assert cli.main(args, apply_log_level_fn=lambda *_: None) == 1
    assert served == [FEED_URL, FEED_2]
    refusal = [r.getMessage() for r in caplog.records if "files-mode only" in r.getMessage()]
    assert len(refusal) == 1 and FEED_URL in refusal[0] and FEED_2 in refusal[0]
    assert _listing(corpus) == []


def test_a_service_batch_is_refused_before_its_lock_naming_every_feed(
    tmp_path: Path, served: list[str], offline: None
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    cfg = config.Config(
        rss_urls=[RssFeedEntry(url=FEED_URL), RssFeedEntry(url=FEED_2)],
        output_dir=str(corpus),
        pipeline_stage="translate_only",
        reprocess_existing_only=True,
    )
    result = service.run(cfg)
    assert result.success is False
    assert "translate_only is files-mode only" in str(result.error)
    assert FEED_URL in str(result.error) and FEED_2 in str(result.error)
    assert served == [FEED_URL, FEED_2]
    assert _listing(corpus) == []
