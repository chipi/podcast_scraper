"""Served from rows: the episode cards' flags and the episode detail and similar routes read no file.

The app-validation corpus is imported into the test database (``tests._corpus_rows``); with
``PODCAST_CORPUS_SERVED_FROM_ROWS`` on the same rows are served against a corpus directory that
does not exist, and every answer is compared with the one the files give.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.extensions import use_extensions

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS  # noqa: E402
from podcast_scraper.server import app_moments, catalog_cache, corpus_catalog  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.content_source import row_to_summary, transcript_relpath  # noqa: E402
from podcast_scraper.server.corpus_catalog import (  # noqa: E402
    _load_metadata_doc,
    CatalogEpisodeRow,
)
from tests.integration.conftest import APP_VALIDATION_CORPUS  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]


@pytest.fixture()
def missing(tmp_path: Path) -> Path:
    return tmp_path / "no-corpus-here"


@pytest.fixture()
def no_groupings() -> Iterator[None]:
    """No groupings extension: an installed one clusters the pills (test_served_from_rows_digest_topics)."""
    with use_extensions([]):
        yield


def _transcript_in_file(root: Path, row: CatalogEpisodeRow) -> bool:
    """Whether the episode's metadata file names a transcript: what the card read from the file."""
    doc = _load_metadata_doc(root / row.metadata_relative_path)
    content = doc.get("content") if isinstance(doc, dict) else None
    return isinstance(content, dict) and transcript_relpath(content) is not None


def _has_moments_in_the_file(row: Any) -> bool:
    """What the import computed the flag from: the moments rule over the episode's GI file."""
    import json

    from podcast_scraper.grounded_insights_view import gi_read_view

    if not row.has_gi or not row.gi_relative_path:
        return False
    gi = json.loads((APP_VALIDATION_CORPUS / row.gi_relative_path).read_text(encoding="utf-8"))
    return bool(app_moments.has_moments(gi_read_view(gi)))


def test_every_card_has_the_same_transcript_and_moments_flags_from_rows_as_from_files(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    assert rows
    from_files = [
        (
            _transcript_in_file(APP_VALIDATION_CORPUS, row),
            _has_moments_in_the_file(row),
        )
        for row in rows
    ]
    with corpus_rows_settled():
        from_rows = [row_to_summary(missing, row) for row in rows]
    differ = [
        (r.slug, f, (r.has_transcript, r.has_moments))
        for f, r in zip(from_files, from_rows)
        if f != (r.has_transcript, r.has_moments) or r.status != ("ready" if f[0] else "pending")
    ]
    assert differ == []
    # The fixture's 55 episodes all have a transcript. How many have moments depends on the
    # installed extension (0 with public alone, 55 with Common's moments rule, database
    # 2026-11-30), so only the parity above is pinned; the moments flag is also carried by the
    # next test.
    assert (len(rows), sum(f[0] for f in from_files)) == (55, 55)


def test_served_from_rows_the_cards_flags_are_the_rows_with_no_file_read(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    row = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)[0]

    def _no_file(*_a: object, **_k: object) -> bool:
        raise AssertionError("served from rows, the card read a file")

    monkeypatch.setattr(corpus_catalog, "_load_metadata_doc", _no_file)
    on = row_to_summary(missing, dataclasses.replace(row, has_transcript=True, has_moments=True))
    off = row_to_summary(missing, dataclasses.replace(row, has_transcript=False, has_moments=False))
    assert (on.has_transcript, on.status, on.has_moments) == (True, "ready", True)
    assert (off.has_transcript, off.status, off.has_moments) == (False, "pending", False)


def test_the_episode_detail_is_served_with_the_corpus_dir_absent(
    missing: Path, monkeypatch: pytest.MonkeyPatch, no_groupings: None
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    row = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)[0]
    params = {"metadata_relpath": row.metadata_relative_path}
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    with corpus_rows_settled():
        on_files = TestClient(create_app(APP_VALIDATION_CORPUS, static_dir=False)).get(
            "/api/corpus/episodes/detail", params={**params, "path": str(APP_VALIDATION_CORPUS)}
        )
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        on_rows = TestClient(create_app(missing, static_dir=False)).get(
            "/api/corpus/episodes/detail", params={**params, "path": str(missing)}
        )
    assert on_files.status_code == 200, on_files.text
    assert on_rows.status_code == 200, on_rows.text
    files_body, rows_body = on_files.json(), on_rows.json()
    for body in (files_body, rows_body):
        body.pop("path")
    # Without a metadata file the path is derived from the metadata path (the text-file route reads
    # it back from rows); the fixture's metadata names that same path.
    assert rows_body["transcript_relative_path"] == files_body["transcript_relative_path"]
    # The CIL pills are intents.item_topic_pills' rule (operator, 2026-11-30: one answer for an
    # episode's topics), not the bridge's, unclustered as no groupings extension is installed
    # (ADR-168 decision 1; clustered in test_served_from_rows_digest_topics); the bridge partition is the rows' own rule
    # (intents.item_identity_partition): counts, not equal to the retired bridge.json's. The artwork
    # is the registered asset (plan row 14), the same ref with the corpus dir absent.
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    assert row.item_id is not None
    with read_connection(corpus_ro_engine()) as conn:
        rule = intents.item_topic_pills(conn, [row.item_id], themes=False)
    assert files_body["cil_digest_topics"] and files_body["bridge_partition"]
    assert rows_body.pop("cil_digest_topics") == rule[row.item_id]
    files_body.pop("cil_digest_topics")
    partition = rows_body.pop("bridge_partition")
    assert partition["total"] == partition["gi_only"] + partition["kg_only"] + partition["both"]
    assert partition["total"] > 0
    assert files_body.pop("bridge_partition")
    assert files_body["feed_image_local_relpath"]
    assert rows_body == files_body
    assert not missing.exists()


def test_an_episode_not_in_the_rows_is_still_a_404(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    params = {"path": str(missing), "metadata_relpath": "feeds/x/run_1/metadata/nope.metadata.json"}
    with corpus_rows_settled():
        for route in ("/api/corpus/episodes/detail", "/api/corpus/episodes/similar"):
            r = client.get(route, params=params)
            assert r.status_code == 404, (route, r.text)
            assert r.json()["detail"] == "Metadata not in catalog scan."


def test_similar_finds_its_source_episode_in_the_rows_with_the_corpus_dir_absent(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The peers come from the LanceDB index, which stays on disk; here there is none, so the
    route answers 200 with its error, not the 404 the metadata gate gave."""
    from tests._corpus_rows import corpus_rows_settled

    row = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)[0]
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    with corpus_rows_settled():
        r = client.get(
            "/api/corpus/episodes/similar",
            params={"path": str(missing), "metadata_relpath": row.metadata_relative_path},
        )
    assert r.status_code == 200, r.text
