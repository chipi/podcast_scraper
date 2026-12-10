"""``news-recheck``: the sources are built as the batch loop builds them, and a run is refused
without a feeds spec, a corpus or a pipeline database (n-w9)."""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import Any, List

import pytest

from podcast_scraper import cli, content_types as ct
from podcast_scraper.extensions import use_extensions
from podcast_scraper.news import recheck_cli
from podcast_scraper.rss.feeds_spec import RssFeedEntry
from podcast_scraper.utils import filesystem

LOG = logging.getLogger(__name__)
NEWS = RssFeedEntry(url="https://news.example/feed.xml", content_type="news_article")
GUARDIAN = RssFeedEntry(
    url="https://www.theguardian.com/world", content_type="news_article", transport="guardian"
)
PODCAST = RssFeedEntry(url="https://pod.example/feed.xml")


def _built(entry: RssFeedEntry, *, output_dir_override: str) -> Any:
    return ("cfg", entry.url, output_dir_override)


def test_text_sources_get_the_batch_loops_directory_and_podcasts_are_left_out(
    tmp_path: Path,
) -> None:
    with use_extensions([]):
        runs = recheck_cli.source_runs(str(tmp_path), [PODCAST, NEWS, GUARDIAN], _built)
    assert [r.entry for r in runs] == [NEWS, GUARDIAN]
    for run, entry in zip(runs, (NEWS, GUARDIAN)):
        out = filesystem.corpus_source_output_dir(str(tmp_path), entry.url, "news_article")
        assert run.cfg == ("cfg", entry.url, out)
        assert run.ctype.name == "news_article"
    assert runs[0].transport.name == "rss"
    assert runs[1].transport.name == "guardian"
    assert runs[0].natural_id == ct.source_id(runs[0].ctype, NEWS.url)


def test_a_source_naming_an_unregistered_transport_is_refused(tmp_path: Path) -> None:
    entry = RssFeedEntry(url="https://n.example/f.xml", content_type="news_article", transport="x")
    with use_extensions([]), pytest.raises(ct.RegistryError, match="'x'"):
        recheck_cli.source_runs(str(tmp_path), [entry], _built)


def _args(tmp_path: Path, **over: Any) -> argparse.Namespace:
    values = {"feeds_spec": str(tmp_path / "feeds.spec.yaml"), "output_dir": str(tmp_path)}
    values.update(over)
    return argparse.Namespace(**values)


def _cli(args: argparse.Namespace, targets: List[RssFeedEntry], run: Any) -> int:
    return recheck_cli.run_news_recheck_cli(
        args,
        LOG,
        resolve_targets=lambda _a: targets,
        build_config=lambda _a, entry, **kw: _built(entry, **kw),
        run=run,
    )


def _never(*_a: Any, **_k: Any) -> Counter[str]:
    raise AssertionError("the job must not run")


def _pipeline_db(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.db import engines

    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", "postgresql://u:p@127.0.0.1:1/db")
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: "engine")


@pytest.mark.parametrize("missing", ["feeds_spec", "output_dir"])
def test_a_run_without_a_feeds_spec_or_a_corpus_is_refused(tmp_path: Path, missing: str) -> None:
    assert _cli(_args(tmp_path, **{missing: None}), [NEWS], _never) == 2


def test_a_run_without_the_pipeline_database_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PODCAST_DATABASE_PIPELINE_RW_URL", raising=False)
    assert _cli(_args(tmp_path), [NEWS], _never) == 2


def test_the_job_runs_once_over_the_text_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _pipeline_db(monkeypatch)
    calls: List[Any] = []

    def run(engine: Any, sources: Any) -> Counter[str]:
        calls.append([s.entry for s in sources])
        return Counter({"enrolled": 0})

    with use_extensions([]):
        assert _cli(_args(tmp_path), [PODCAST, NEWS], run) == 0
    assert calls == [[NEWS]]
    assert "news-recheck: 1 source(s): {'enrolled': 0}" in capsys.readouterr().out


def test_a_feeds_spec_with_only_podcasts_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pipeline_db(monkeypatch)
    with use_extensions([]):
        assert _cli(_args(tmp_path), [PODCAST], _never) == 0


def test_a_run_that_raises_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _pipeline_db(monkeypatch)

    def run(*_a: Any) -> Counter[str]:
        raise RuntimeError("boom")

    with use_extensions([]):
        assert _cli(_args(tmp_path), [NEWS], run) == 1


def test_the_subcommand_parses_the_pipelines_own_arguments(tmp_path: Path) -> None:
    spec = tmp_path / "feeds.spec.yaml"
    spec.write_text(
        "feeds:\n  - url: https://news.example/feed.xml\n    audience: public\n", encoding="utf-8"
    )
    args = cli.parse_args(
        ["news-recheck", "--feeds-spec", str(spec), "--output-dir", str(tmp_path)]
    )
    assert args.command == "news-recheck"
    assert args.feeds_spec == str(spec)
    assert args.output_dir == str(tmp_path)
