"""Served from rows: the remaining per-episode readers read no file.

The app-validation corpus is imported into the test database (``tests._corpus_rows``); with
``PODCAST_CORPUS_SERVED_FROM_ROWS`` on, each reader is answered against a corpus directory that does
not exist, with the file readers patched to raise, and compared with the files' answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import app_moments, catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


@pytest.fixture()
def missing(tmp_path: Path) -> Path:
    return tmp_path / "no-corpus-here"


def _no_file(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a file was read with the corpus served from rows")


def _has_moments_in_the_file(row: Any) -> bool:
    """What the import computed the flag from: the moments rule over the episode's GI file."""
    import json

    from podcast_scraper.grounded_insights_view import gi_read_view

    if not row.has_gi or not row.gi_relative_path:
        return False
    gi = json.loads((APP_VALIDATION_CORPUS / row.gi_relative_path).read_text(encoding="utf-8"))
    return bool(app_moments.has_moments(gi_read_view(gi)))


def test_every_episodes_moments_flag_from_rows_is_the_files(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    files = {r.metadata_relative_path: _has_moments_in_the_file(r) for r in rows}
    with corpus_rows_settled():
        from_rows = {
            r.metadata_relative_path: app_moments.episode_has_moments(missing, r)
            for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)
        }
    assert from_rows == files
    assert not missing.exists()


def test_the_moments_flag_is_the_rows_flag_both_ways(missing: Path) -> None:
    """The fixture has no episode with a timed quote (all 55 answer False), so the parity above
    cannot tell a flag read from the row from a constant: the answer follows the row's flag both
    ways."""
    from dataclasses import replace

    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    with corpus_rows_settled():
        row = next(
            r for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN) if r.has_gi
        )
    assert app_moments.episode_has_moments(missing, replace(row, has_moments=True)) is True
    assert app_moments.episode_has_moments(missing, replace(row, has_moments=False)) is False
    assert not missing.exists()


def _detail(client: Any, row: Any, root: Path) -> Any:
    return client.get(
        "/api/corpus/episodes/detail",
        params={"metadata_relpath": row.metadata_relative_path, "path": str(root)},
    )


def test_every_transcript_and_its_segments_are_served_by_path_from_rows(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detail hands out the transcript path derived from the metadata path (2b); the text-file
    route serves that path from rows: the body byte for byte, and the segments with the files'
    times and count. The fixture's metadata names the derived path, so the paths are equal too."""
    import json

    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app
    from tests._corpus_rows import corpus_rows_settled

    rows = [
        r
        for r in catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
        if r.has_transcript
    ]
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files_client = TestClient(create_app(APP_VALIDATION_CORPUS, static_dir=False))
    files: dict[str, Any] = {}
    for r in rows:
        relpath = _detail(files_client, r, APP_VALIDATION_CORPUS).json()["transcript_relative_path"]
        body = files_client.get(
            "/api/corpus/text-file", params={"path": str(APP_VALIDATION_CORPUS), "relpath": relpath}
        )
        segs = files_client.get(
            "/api/corpus/text-file",
            params={
                "path": str(APP_VALIDATION_CORPUS),
                "relpath": relpath[: -len(".txt")] + ".segments.json",
            },
        )
        files[r.metadata_relative_path] = (relpath, body.text, segs)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        client = TestClient(create_app(missing, static_dir=False))
        served = {}
        for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN):
            if r.metadata_relative_path not in files:
                continue
            relpath = _detail(client, r, missing).json()["transcript_relative_path"]
            body = client.get(
                "/api/corpus/text-file", params={"path": str(missing), "relpath": relpath}
            )
            segs = client.get(
                "/api/corpus/text-file",
                params={
                    "path": str(missing),
                    "relpath": relpath[: -len(".txt")] + ".segments.json",
                },
            )
            served[r.metadata_relative_path] = (relpath, body, segs)
    assert set(served) == set(files)
    with_segments = 0
    for key, (relpath, body, segs) in served.items():
        f_relpath, f_body, f_segs = files[key]
        assert relpath == f_relpath, key
        assert body.status_code == 200, (key, body.text[:200])
        assert body.text == f_body, key
        assert segs.status_code == f_segs.status_code, (key, segs.text[:200])
        if f_segs.status_code == 200:
            with_segments += 1
            mine, theirs = json.loads(segs.text), json.loads(f_segs.text)
            theirs = theirs.get("segments", theirs) if isinstance(theirs, dict) else theirs
            assert [(s["start"], s["end"]) for s in mine] == [
                (round(float(s["start"]), 3), round(float(s["end"]), 3))
                for s in theirs
                if isinstance(s, dict)
            ], key
    assert with_segments > 0
    assert not missing.exists()


def test_a_translated_episodes_source_transcript_path_is_served_from_rows_as_from_files(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio walk S2 (2026-12-12): the transcript dialog offers the source transcript of a
    translated episode, so detail hands out its path (``<stem>.<lang>.txt``), and only for an
    episode served in English with a body in its own language too. The fixture's p10-p14 (15
    episodes) are such; the path and the body it serves agree between files and rows."""
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app
    from tests._corpus_rows import corpus_rows_settled

    p10_e01 = "feeds/p10/run_20260101-000000/metadata/p10_e01.metadata.json"
    rows = list(catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN))
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files_client = TestClient(create_app(APP_VALIDATION_CORPUS, static_dir=False))
    files: dict[str, Any] = {}
    for r in rows:
        relpath = _detail(files_client, r, APP_VALIDATION_CORPUS).json()[
            "transcript_original_relative_path"
        ]
        if relpath is None:
            files[r.metadata_relative_path] = None
            continue
        body = files_client.get(
            "/api/corpus/text-file", params={"path": str(APP_VALIDATION_CORPUS), "relpath": relpath}
        )
        assert body.status_code == 200, (relpath, body.text[:200])
        files[r.metadata_relative_path] = (relpath, body.text)
    translated = {k: v for k, v in files.items() if v is not None}
    assert len(translated) == 15
    relpath, body = translated[p10_e01]
    assert relpath == "feeds/p10/run_20260101-000000/transcripts/p10_e01.es.txt"
    assert "Bienvenidos" in body
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        client = TestClient(create_app(missing, static_dir=False))
        served: dict[str, Any] = {}
        for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN):
            if r.metadata_relative_path not in files:
                continue
            relpath = _detail(client, r, missing).json()["transcript_original_relative_path"]
            if relpath is None:
                served[r.metadata_relative_path] = None
                continue
            res = client.get(
                "/api/corpus/text-file", params={"path": str(missing), "relpath": relpath}
            )
            served[r.metadata_relative_path] = (relpath, res.text)
    assert served == files
    assert not missing.exists()


def test_served_from_rows_a_caption_or_note_by_path_is_not_found(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a transcript's text and segments are rows; .md, .vtt and .srt answer 404 (2b)."""
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app
    from tests._corpus_rows import corpus_rows_settled

    row = next(
        r
        for r in catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
        if r.has_transcript
    )
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        client = TestClient(create_app(missing, static_dir=False))
        relpath = _detail(client, row, missing).json()["transcript_relative_path"]
        assert relpath
        for suffix in (".md", ".vtt", ".srt"):
            res = client.get(
                "/api/corpus/text-file",
                params={"path": str(missing), "relpath": relpath[: -len(".txt")] + suffix},
            )
            assert res.status_code == 404, (suffix, res.text[:200])


def test_node_episodes_from_rows_are_the_entitys_shown_items_newest_first(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served from rows the episodes are ``intents.entity_episodes``: newest first, the relpaths
    the catalog row's of each kind the item has (the paths ``GET /api/artifacts/`` serves, which
    the graph's cross-episode expand loads; they were all null), ``total_matched`` the count before
    the cap, and the display fields from the catalog row of the same item."""
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.app import create_app
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        by_item = {r.item_id: r for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)}
        with read_connection(corpus_ro_engine()) as conn:
            topic = conn.execute(
                text(
                    "SELECT e.natural_id FROM corpus.item_entities ie"
                    " JOIN corpus.entities e ON e.entity_id = ie.entity_id"
                    " WHERE e.type = 'topic' GROUP BY e.natural_id"
                    " ORDER BY count(*) DESC, e.natural_id LIMIT 1"
                )
            ).scalar_one()
            want = intents.entity_episodes(conn, topic, viewer=Viewer.ADMIN)
        assert len(want) >= 2
        client = TestClient(create_app(missing, static_dir=False))
        body = client.post(
            "/api/corpus/node-episodes", json={"path": str(missing), "node_id": f"k:{topic}"}
        ).json()
        capped = client.post(
            "/api/corpus/node-episodes",
            json={"path": str(missing), "node_id": topic, "max_episodes": 1},
        ).json()
    assert body["node_id"] == topic
    assert [e["metadata_relative_path"] for e in body["episodes"]] == [
        by_item[r["item_id"]].metadata_relative_path for r in want
    ]
    rows = [by_item[r["item_id"]] for r in want]
    assert [
        (e["gi_relative_path"], e["kg_relative_path"], e["bridge_relative_path"])
        for e in body["episodes"]
    ] == [
        (
            r.gi_relative_path if r.has_gi else None,
            r.kg_relative_path if r.has_kg else None,
            r.bridge_relative_path if r.has_bridge else None,
        )
        for r in rows
    ]
    assert any(r.has_gi for r in rows) and any(r.has_kg for r in rows)
    assert [e["episode_title"] for e in body["episodes"]] == [
        by_item[r["item_id"]].episode_title for r in want
    ]
    assert body["truncated"] is False and body["total_matched"] == len(want)
    assert [e["episode_id"] for e in capped["episodes"]] == [body["episodes"][0]["episode_id"]]
    assert capped["truncated"] is True and capped["total_matched"] == len(want)
    assert not missing.exists()


def test_episode_detail_bridge_partition_from_rows_is_the_identity_partition_summed(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served from rows no bridge.json is read: the summary is ``intents.item_identity_partition``
    summed over the types, ``total`` their sum."""
    from fastapi.testclient import TestClient

    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.app import create_app
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = [
            r for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN) if r.has_bridge
        ][:5]
        assert rows and all(r.item_id is not None for r in rows)
        client = TestClient(create_app(missing, static_dir=False))
        with read_connection(corpus_ro_engine()) as conn:
            parts = intents.item_identity_partition(
                conn, [int(r.item_id or 0) for r in rows], viewer=Viewer.ADMIN
            )
        for r in rows:
            got = _detail(client, r, missing).json()["bridge_partition"]
            want = {
                k: sum(t[k] for t in parts[int(r.item_id or 0)].values())
                for k in ("gi_only", "kg_only", "both")
            }
            assert got == {**want, "total": sum(want.values())}, r.metadata_relative_path
