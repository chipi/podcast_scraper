"""The rows index build asks the registry which types it indexes (#2835 WP6a): each type's
``IndexSpec.part`` runs once, in registry order, on one ``IndexRun``; podcast's walk and news's
tables are two users of that seam."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

from podcast_scraper import content_types as ct
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.search import news_index, two_tier_rows, written_index

pytestmark = pytest.mark.unit

FILINGS = "test_filing"
TRANSPORT = ct.Transport(name="test_filings_api", list_items=lambda source, cursor: ([], cursor))


def _filing(spec: Any) -> ct.ContentType:
    return ct.ContentType(
        name=FILINGS,
        id_scheme="item",
        stage_profile=ct.StageProfile(name="text", stages=frozenset({"summary", "kg"})),
        default_transport=TRANSPORT.name,
        source_kind="test",
        text_shape=ct.WRITTEN,
        document_kinds=("primary",),
        keeps_versions=True,
        index_spec=spec,
    )


def _installed(ctype: ct.ContentType) -> Any:
    return use_extensions(
        [Extension(name="filings", content_types=lambda: [ctype], transports=lambda: [TRANSPORT])]
    )


def _run(**over: Any) -> two_tier_rows.IndexRun:
    fields: dict[str, Any] = {
        "corpus_dir": Path("."),
        "lance_path": Path("lance"),
        "engine": object(),
        "model_id": "m",
        "target_tokens": 1,
        "overlap_tokens": 0,
        "embed_dim": None,
        "allow_download": False,
        "drop_existing": False,
        "upsert_batch_size": 1,
        "embed": None,
        "limit_episodes": None,
        "backbone_changed_relpaths": None,
        **over,
    }
    return two_tier_rows.IndexRun(**fields)


BUILT_IN = ["podcast_episode", "news_article"]


def test_podcast_and_news_are_the_indexed_types_of_the_platform_itself() -> None:
    with use_extensions([]):
        assert [t.name for t in ct.indexed_types()] == BUILT_IN


def test_the_security_modules_analyses_are_indexed_after_the_platforms_own() -> None:
    """With the modules this build installs by itself: a written type with a part of its own."""
    assert [t.name for t in ct.indexed_types()] == [*BUILT_IN, "threat_analysis"]


def test_a_type_with_no_part_is_not_indexed_and_one_with_a_part_comes_after_the_builtins() -> None:
    with _installed(_filing(ct.IndexSpec(document_kinds=("primary",), searchable=True))):
        assert [t.name for t in ct.indexed_types()] == BUILT_IN
    with _installed(_filing(None)):
        assert [t.name for t in ct.indexed_types()] == BUILT_IN
    spec = ct.IndexSpec(document_kinds=("primary",), searchable=True, part=lambda run: None)
    with _installed(_filing(spec)):
        assert [t.name for t in ct.indexed_types()] == [*BUILT_IN, FILINGS]


def test_each_part_runs_once_in_order_on_one_run_then_the_live_set_is_swept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: List[tuple[str, str, Any]] = []
    started = object()

    def podcast(run: two_tier_rows.IndexRun) -> None:
        calls.append(("podcast", run.content_type, run.backend))
        run.backend, run.live, run.started = "backend", {("transcript", "a")}, started
        run.stats.episodes = 2

    def news(run: two_tier_rows.IndexRun) -> None:
        calls.append(("news", run.content_type, run.backend))
        assert run.live is not None
        run.live.add(("news", "n"))

    def filing(run: two_tier_rows.IndexRun) -> None:
        calls.append(("filing", run.content_type, run.backend))
        assert run.live is not None
        run.live.add(("filing", "f"))

    def written(run: two_tier_rows.IndexRun) -> None:
        calls.append(("written", run.content_type, run.backend))

    swept: List[Any] = []

    def sweep(engine: Any, model_id: str, live: Any, at: Any) -> int:
        swept.append((model_id, set(live), at))
        return 3

    monkeypatch.setattr(two_tier_rows, "index_podcast_items", podcast)
    monkeypatch.setattr(news_index, "index_news_items", news)
    monkeypatch.setattr(written_index, "index_written_items", written)
    monkeypatch.setattr(two_tier_rows, "_sweep_vectors", sweep)
    spec = ct.IndexSpec(document_kinds=("primary",), searchable=True, part=filing)
    with _installed(_filing(spec)):
        stats = two_tier_rows.build_two_tier_index_from_rows(
            Path("."), Path("lance"), engine=object(), model_id="m"  # type: ignore[arg-type]
        )
    assert calls == [
        ("podcast", "podcast_episode", None),
        ("news", "news_article", "backend"),
        ("filing", FILINGS, "backend"),
    ]
    assert swept == [("m", {("transcript", "a"), ("news", "n"), ("filing", "f")}, started)]
    assert (stats.episodes, stats.stale_vectors_deleted) == (2, 3)


def test_a_limited_walk_leaves_no_live_set_and_nothing_is_swept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: List[Any] = []

    def podcast(run: two_tier_rows.IndexRun) -> None:
        seen.append(run.limit_episodes)
        run.backend, run.live, run.started = "backend", None, object()

    monkeypatch.setattr(two_tier_rows, "index_podcast_items", podcast)
    monkeypatch.setattr(news_index, "index_news_items", lambda run: seen.append(run.live))
    monkeypatch.setattr(written_index, "index_written_items", lambda run: seen.append(run.live))
    monkeypatch.setattr(
        two_tier_rows, "_sweep_vectors", lambda *a: pytest.fail("a limited walk swept")
    )
    with use_extensions([]):
        two_tier_rows.build_two_tier_index_from_rows(
            Path("."), Path("lance"), engine=object(), limit_episodes=1  # type: ignore[arg-type]
        )
    assert seen == [1, None]


def test_the_podcast_walk_runs_once_a_build() -> None:
    run = _run(content_type="another_timed_type", started=object())
    with pytest.raises(RuntimeError, match="the podcast walk already ran"):
        two_tier_rows.index_podcast_items(run)


def test_the_podcast_walk_reads_the_declaring_types_items(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[Any] = []

    def walk(*args: Any, **kw: Any) -> Any:
        seen.append(kw["content_type"])
        return two_tier_rows.TwoTierIndexStats(), "backend", set(), "t0"

    monkeypatch.setattr(two_tier_rows, "_build_podcast_rows", walk)
    run = _run(content_type="podcast_episode")
    two_tier_rows.index_podcast_items(run)
    assert seen == ["podcast_episode"]
    assert (run.backend, run.live, run.started) == ("backend", set(), "t0")
