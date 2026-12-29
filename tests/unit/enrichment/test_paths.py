"""Unit tests for ``enrichment.paths``."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.paths import (
    corpus_enrichment_path,
    discover_episode_bundles,
    enrichment_health_path,
    enrichment_run_summary_path,
    enrichment_status_path,
    ensure_directory,
    episode_enrichment_path,
    viewer_dir,
)
from podcast_scraper.enrichment.protocol import EpisodeArtifactBundle
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY, _write as _write_episode
from tests.unit.podcast_scraper.db.test_db_import_enrich import _RUN


def _bundle_single_feed(tmp_path: Path) -> EpisodeArtifactBundle:
    md = tmp_path / "metadata" / "0001 - ep.metadata.json"
    return EpisodeArtifactBundle(
        metadata_path=md,
        gi_path=md.with_suffix(".gi.json"),
        kg_path=md.with_suffix(".kg.json"),
        bridge_path=md.with_suffix(".bridge.json"),
        episode_id="guid-1",
        stem="0001 - ep",
    )


def _bundle_multi_feed(tmp_path: Path) -> EpisodeArtifactBundle:
    md = tmp_path / "feeds" / "rss_example_com_a1b2" / "metadata" / "0001 - ep.metadata.json"
    return EpisodeArtifactBundle(
        metadata_path=md,
        gi_path=None,
        kg_path=md.with_suffix(".kg.json"),
        bridge_path=None,
        episode_id="guid-1",
        stem="0001 - ep",
    )


# ---------------------------------------------------------------------------
# episode_enrichment_path
# ---------------------------------------------------------------------------


def test_episode_enrichment_path_single_feed(tmp_path: Path) -> None:
    bundle = _bundle_single_feed(tmp_path)
    p = episode_enrichment_path(bundle, "topic_cooccurrence.json")
    assert p.parent.name == "enrichments"
    assert p.parent.parent.name == "metadata"
    assert p.name == "0001 - ep.topic_cooccurrence.json"


def test_episode_enrichment_path_multi_feed_stays_with_feed(tmp_path: Path) -> None:
    bundle = _bundle_multi_feed(tmp_path)
    p = episode_enrichment_path(bundle, "insight_density.json")
    # Episode-scope enrichment co-located with its feed's metadata/.
    parts = p.parts
    assert "rss_example_com_a1b2" in parts
    assert "enrichments" in parts
    assert p.name == "0001 - ep.insight_density.json"


def test_episode_enrichment_path_naming_uses_stem(tmp_path: Path) -> None:
    bundle = _bundle_single_feed(tmp_path)
    p = episode_enrichment_path(bundle, "topic_cooccurrence.json")
    assert p.name.startswith(bundle.stem + ".")


# ---------------------------------------------------------------------------
# corpus_enrichment_path
# ---------------------------------------------------------------------------


def test_corpus_enrichment_path_writes_under_corpus_root(tmp_path: Path) -> None:
    p = corpus_enrichment_path(tmp_path, "temporal_velocity.json")
    assert p.parent == tmp_path / "enrichments"
    assert p.name == "temporal_velocity.json"


def test_corpus_enrichment_path_spans_all_feeds_in_multi_feed_layout(
    tmp_path: Path,
) -> None:
    """Corpus-scope always lands at the top-level corpus root, NOT inside a feed."""
    p = corpus_enrichment_path(tmp_path, "grounding_rate.json")
    assert "feeds" not in p.parts
    assert p == tmp_path / "enrichments" / "grounding_rate.json"


# ---------------------------------------------------------------------------
# ensure_directory
# ---------------------------------------------------------------------------


def test_ensure_directory_creates_missing_parents(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c"
    assert not target.exists()
    ensure_directory(target)
    assert target.is_dir()


def test_ensure_directory_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "existing"
    target.mkdir()
    ensure_directory(target)  # no exception
    assert target.is_dir()


# ---------------------------------------------------------------------------
# .viewer/ helper paths
# ---------------------------------------------------------------------------


def test_viewer_dir_is_under_corpus_root(tmp_path: Path) -> None:
    assert viewer_dir(tmp_path) == tmp_path / ".viewer"


def test_enrichment_health_path_is_in_viewer_dir(tmp_path: Path) -> None:
    p = enrichment_health_path(tmp_path)
    assert p == tmp_path / ".viewer" / "enrichment_health.json"


def test_enrichment_status_path_is_in_viewer_dir(tmp_path: Path) -> None:
    p = enrichment_status_path(tmp_path)
    assert p == tmp_path / ".viewer" / "enrichment_status.json"


def test_enrichment_run_summary_path_is_in_enrichments_dir(tmp_path: Path) -> None:
    p = enrichment_run_summary_path(tmp_path)
    assert p == tmp_path / "enrichments" / "run_summary.json"


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "writes",
    ["topic_cooccurrence.json", "temporal_velocity.json", "topic_consensus.json"],
)
def test_enrichment_paths_always_under_enrichments_dir(tmp_path: Path, writes: str) -> None:
    """No enrichment output ever lands outside an ``enrichments/`` directory."""
    bundle = _bundle_single_feed(tmp_path)
    ep_path = episode_enrichment_path(bundle, writes)
    co_path = corpus_enrichment_path(tmp_path, writes)
    assert "enrichments" in ep_path.parts
    assert "enrichments" in co_path.parts


def test_enrichment_paths_never_overwrite_core_artifacts(tmp_path: Path) -> None:
    """Episode-scope output stays under ``metadata/enrichments/`` always."""
    bundle = _bundle_single_feed(tmp_path)
    p = episode_enrichment_path(bundle, "x.json")
    # First ``metadata`` dir walking up MUST be ``metadata/enrichments``'s parent.
    assert p.parent.name == "enrichments"
    assert p.parent.parent.name == "metadata"


# ---------------------------------------------------------------------------
# discover_episode_bundles
# ---------------------------------------------------------------------------


def _imported(url: str, root: Path) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        import_corpus(db, root, registry=_REGISTRY, unlisted="review")
    engine.dispose()


def test_discover_episode_bundles_empty_corpus_returns_empty(
    over_rows: None, tmp_path: Path  # noqa: F811
) -> None:
    bundles = discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    assert bundles == []


def test_discover_episode_bundles_are_the_served_items_and_leave_out_what_is_not_served(
    over_rows: None, url: str, tmp_path: Path  # noqa: F811
) -> None:
    """Plan row 22 (0061's trace): the enrichers walked every metadata file, a language-refused
    episode and a not-shown news item included, which the catalog, the indexer and the rows all
    leave out. A bundle is one served item, by its rows (``rows_inputs.bundles_from_rows``): it
    carries the item's id and names no file but its metadata path."""
    _write_episode(
        tmp_path, _RUN, "0001 - kept", _episode(episode_id="kept", guid="guid-kept"), "Hi.\n"
    )
    _write_episode(
        tmp_path,
        _RUN,
        "0002 - refused",
        _episode(
            episode_id="refused",
            guid="guid-refused",
            unusable=True,
            unusable_reason="language_refused",
        ),
        "Hi.\n",
    )
    _imported(url, tmp_path)
    (bundle,) = discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    assert (bundle.episode_id, bundle.stem) == ("guid-kept", "0001 - kept")
    assert bundle.item_id is not None
    assert bundle.gi_path is bundle.kg_path is bundle.bridge_path is None
    assert bundle.metadata_path.parent.name == "metadata"
