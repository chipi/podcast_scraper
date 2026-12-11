"""A test that patches the catalog inside ``corpus_rows_settled`` (as the row 22 search tests patch
``catalog_token``) must leave the rows harness's catalog functions in place after it. The block used
to swap the module attributes for the API's own, so a ``monkeypatch.setattr`` made inside it
recorded the API's function as the one to restore: from that test's teardown on, the worker read
the held API token (2 s) and imported nothing on a read. The next test that wrote a corpus and read
it again saw the rows of its first import (test_app_catalog_cache, gates-changed on 85f3b0744 and
the instrumented repro on gw2, 2026-12-02)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import select

from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache, slugs
from tests._corpus_rows import corpus_rows_settled

pytestmark = [pytest.mark.integration]


def _write_episode(root: Path, stem: str, episode_id: str) -> None:
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    doc = {
        "feed": {"feed_id": "f1", "title": "Show"},
        "episode": {
            "episode_id": episode_id,
            "title": episode_id,
            "published_date": "2024-01-01T00:00:00",
        },
        "content": {"transcript_file_path": f"transcripts/{stem}.txt"},
    }
    (root / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")


def test_a_patch_made_inside_a_settled_block_leaves_the_harness_reading_the_new_rows(
    tmp_path: Path,
) -> None:
    _write_episode(tmp_path / "first", "0001", "e0")
    catalog_cache.cached_catalog(tmp_path / "first", viewer=Viewer.ADMIN)
    with pytest.MonkeyPatch.context() as patch:
        with corpus_rows_settled():
            patch.setattr(catalog_cache, "catalog_token", lambda: "token")
            assert catalog_cache.catalog_token() == "token"

    root = tmp_path / "second"
    _write_episode(root, "0001", "e1")
    slug = slugs.slug_for_row(catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)[0])
    before = slugs.resolve_slug(root, slug, viewer=Viewer.ADMIN)
    assert before is not None and before.item_id is not None
    _write_episode(root, "0002", "e2")
    after = slugs.resolve_slug(root, slug, viewer=Viewer.ADMIN)
    with read_connection(corpus_ro_engine()) as conn:
        live = set(conn.execute(select(content_items.c.item_id)).scalars())
    assert after is not None and after.item_id in live
    assert after.item_id != before.item_id, "the harness imported nothing on the read"


def _item_ids() -> set[int]:
    with read_connection(corpus_ro_engine()) as conn:
        return set(conn.execute(select(content_items.c.item_id)).scalars())


def test_a_search_inside_a_settled_block_imports_nothing(tmp_path: Path) -> None:
    """The block promises no import and no change check; a search's hydration made one. A test
    that wrote a row (a show put in review: the revision moves) and then searched was re-imported
    mid-test: new item ids, the review undone (Player's test_player_visibility, after another test
    had built the fixture corpus's index, 2026-12-11)."""
    from sqlalchemy import create_engine, update

    from podcast_scraper.db.schema import corpus_revision
    from podcast_scraper.search import corpus_search
    from tests._database import worker_database_url

    _write_episode(tmp_path, "0001", "e0")
    catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    before = _item_ids()
    with corpus_rows_settled():
        engine = create_engine(str(worker_database_url()))
        try:
            with engine.begin() as conn:
                conn.execute(
                    update(corpus_revision)
                    .where(corpus_revision.c.id == 1)
                    .values(revision=corpus_revision.c.revision + 1)
                )
        finally:
            engine.dispose()
        corpus_search._enrich_lift_and_slice(
            [], tmp_path, {}, {}, top_k=5, dedupe_kg_surfaces=False, viewer=Viewer.PUBLIC
        )
        assert _item_ids() == before


def test_an_index_build_inside_a_settled_block_imports_nothing(tmp_path: Path) -> None:
    """The index build's hook made the same import as the search's (above)."""
    from sqlalchemy import create_engine, update

    from podcast_scraper.db.schema import corpus_revision
    from podcast_scraper.search import two_tier_rows
    from tests._database import worker_database_url

    _write_episode(tmp_path, "0001", "e0")
    catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    before = _item_ids()
    with corpus_rows_settled():
        engine = create_engine(str(worker_database_url()))
        try:
            with engine.begin() as conn:
                conn.execute(
                    update(corpus_revision)
                    .where(corpus_revision.c.id == 1)
                    .values(revision=corpus_revision.c.revision + 1)
                )
        finally:
            engine.dispose()
        try:
            two_tier_rows.build_index_from_corpus_rows(
                tmp_path, tmp_path / "lance", embed=lambda texts: [[0.0] * 8 for _ in texts]
            )
        except Exception:  # noqa: BLE001 — the build itself is not under test; its import is
            pass
        assert _item_ids() == before
