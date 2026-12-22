"""Audio sync served from rows (docs/wip/AUDIO-SYNC-ON-ROWS.md, Public 1-3): what Common's
``drift-check``, ``build-maps`` and the reference backfill read and write once the corpus dir holds
no episode files.

- Public 1: per item, the stream's URL, the item's ids and the transcribed audio's duration
  (its ``asr`` sidecar's provenance); the timeline is ``intents.item_segments``.
- Public 2: the served podcast items with a stream and no stored reference (the backfill's
  selection), and the reader of one item's reference (``write_audioref``'s counterpart).
Public 3 (time maps written as rows) was dropped with the time-map half (batch 2); batch 3
item 22 removed its writer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import engines, intents, settings
from podcast_scraper.db.importers import corpus_assets
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from tests._corpus_rows import corpus_rows_settled
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import _imported
from tests.unit.podcast_scraper.db.test_db_import_corpus import _kg, _write, _write_kg
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _RUN

_REFERENCE = {"version": 1, "fingerprint": "abc", "duration_s": 61.5}


@pytest.fixture
def served(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[Path]:
    """The unit corpus (one served episode with a stream) imported and served from rows, with an
    assets root."""
    monkeypatch.setenv(settings.ENV_CORPUS_RO_URL, url)
    monkeypatch.setenv(settings.ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    engines.reset_engines()
    root = tmp_path / "corpus"
    _corpus(root)
    _imported(url, root)
    yield root
    engines.reset_engines()


#: ``generate_episode_id``'s fallback for an item with no GUID: ``sha256:`` and 64 hex digits.
_NO_GUID_ID = "sha256:" + "0" * 63 + "7"


@pytest.fixture
def served_as_written(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[Path]:
    """Two served episodes whose ids are what the pipeline writes (``generate_episode_id``): one
    whose episode id IS its feed GUID, one with no GUID and the ``sha256:`` fallback. The unit
    corpus's ``ep-1`` beside ``guid-1`` is a pair the pipeline never writes (prod 2026-12-10: the
    backfill's selection called all 459 items GUID-less on it)."""
    monkeypatch.setenv(settings.ENV_CORPUS_RO_URL, url)
    monkeypatch.setenv(settings.ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    engines.reset_engines()
    root = tmp_path / "corpus"
    _write(root, _RUN, "0001 - GUID", _episode(episode_id="guid-7", guid="guid-7"), "Hello.\n")
    _write_kg(root, _RUN, "0001 - GUID", _kg("examplecast:07"))
    _write(
        root,
        _RUN,
        "0002 - No GUID",
        _episode(episode_id=_NO_GUID_ID, guid=None, title="Two"),
        "Hi.\n",
    )
    _write_kg(root, _RUN, "0002 - No GUID", _kg("examplecast:08"))
    _imported(url, root)
    yield root
    engines.reset_engines()


def test_the_backfill_knows_a_guid_from_the_ids_the_pipeline_writes(
    served_as_written: Path, conn: Connection  # noqa: F811
) -> None:
    rows = {r["natural_id"]: r for r in intents.items_without_audioref(conn, viewer=Viewer.ADMIN)}
    assert rows["guid-7"]["external_item_id"] == "guid-7"
    assert rows["guid-7"]["has_guid"] is True
    assert rows[_NO_GUID_ID]["has_guid"] is False


def _item(conn: Connection) -> int:  # noqa: F811
    item_id: int = conn.execute(
        text("SELECT item_id FROM corpus.content_items WHERE natural_id = 'ep-1'")
    ).scalar_one()
    return item_id


def _writing(url: str) -> Any:  # noqa: F811
    return create_engine(normalize_url(url))


def test_the_backfill_selects_the_served_episodes_with_a_stream_and_no_reference_once(
    served: Path, url: str, conn: Connection  # noqa: F811
) -> None:
    item_id = _item(conn)
    has_segments = bool(
        conn.execute(
            text("SELECT count(*) FROM corpus.segments WHERE item_id = :i"), {"i": item_id}
        ).scalar_one()
    )
    want = {
        "item_id": item_id,
        "natural_id": "ep-1",
        "external_item_id": "guid-1",
        "has_guid": True,
        "media_url": "https://cdn.example/ep1.mp3",
        "has_segments": has_segments,
    }
    assert intents.items_without_audioref(conn, viewer=Viewer.ADMIN) == [want]

    engine = _writing(url)
    with engine.begin() as db:
        corpus_assets.write_audioref(db, item_id, _REFERENCE)
    engine.dispose()
    # The second pass selects nothing the first one built: the same selection, no other check.
    assert intents.items_without_audioref(conn, viewer=Viewer.ADMIN) == []
    assert intents.items_without_audioref(conn, viewer=Viewer.ADMIN) == []


def test_an_items_stored_reference_reads_back_as_written(
    served: Path, url: str, conn: Connection  # noqa: F811
) -> None:
    item_id = _item(conn)
    assert corpus_assets.read_audioref(conn, item_id) is None
    engine = _writing(url)
    with engine.begin() as db:
        corpus_assets.write_audioref(db, item_id, _REFERENCE)
    engine.dispose()
    assert corpus_assets.read_audioref(conn, item_id) == _REFERENCE


def test_a_registered_reference_whose_file_is_gone_reads_as_missing_not_as_none(
    served: Path, url: str, conn: Connection  # noqa: F811
) -> None:
    """``None`` would let the backfill take a lost reference for an item without one; the row is
    still there, so the selection would not pick it up again either."""
    item_id = _item(conn)
    engine = _writing(url)
    with engine.begin() as db:
        path = corpus_assets.write_audioref(db, item_id, _REFERENCE)
    engine.dispose()
    (served.parent / "assets" / path).unlink()
    with pytest.raises(corpus_assets.AudiorefMissing, match=f"item {item_id}'s audio reference"):
        corpus_assets.read_audioref(conn, item_id)


def test_drift_check_reads_an_items_stream_ids_and_transcribed_duration_from_rows(
    served: Path, url: str, conn: Connection  # noqa: F811
) -> None:
    item_id = _item(conn)
    base = {
        "item_id": item_id,
        "natural_id": "ep-1",
        "external_item_id": "guid-1",
        "media_url": "https://cdn.example/ep1.mp3",
    }
    assert intents.audio_sync_inputs(conn, [item_id]) == [{**base, "asr_duration_s": None}]

    engine = _writing(url)
    with engine.begin() as db:
        db.execute(
            text(
                "INSERT INTO corpus.item_sidecars (item_id, kind, body) VALUES "
                "(:i, 'asr', CAST(:b AS jsonb))"
            ),
            {"i": item_id, "b": '{"provenance": {"source_audio_duration_s": 3725.25}}'},
        )
    engine.dispose()
    assert intents.audio_sync_inputs(conn, [item_id]) == [{**base, "asr_duration_s": 3725.25}]
    assert intents.audio_sync_inputs(conn, []) == []


def test_an_items_ad_spans_by_id_are_the_episodes_ad_spans(
    served: Path, url: str, conn: Connection  # noqa: F811
) -> None:
    from podcast_scraper.server import app_episode_search
    from podcast_scraper.server.catalog_cache import cached_catalog

    # The unit corpus's transcript is untimed: its segment is made a timed commercial. The first
    # catalog read imports the corpus again (new item ids), so the write comes after it.
    cached_catalog(served, viewer=Viewer.ADMIN)
    conn.rollback()
    item_id = _item(conn)
    engine = _writing(url)
    with engine.begin() as db:
        db.execute(
            text(
                "UPDATE corpus.segments SET voice_type = 'commercial', start_ms = 1000, "
                "end_ms = 5000, source_segment_id = seq WHERE item_id = :i"
            ),
            {"i": item_id},
        )
    engine.dispose()
    with corpus_rows_settled():
        (row,) = [r for r in cached_catalog(served, viewer=Viewer.ADMIN) if r.item_id == item_id]
        spans = app_episode_search.episode_ad_spans(served, row)
    conn.rollback()
    assert spans == [(1000, 5000)]
    assert app_episode_search.item_ad_spans(conn, item_id) == spans
