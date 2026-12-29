"""A podcast transcript's word timings and an ad-free transcript's ad map as rows beside its
documents (db.importers.podcast_modules, corpus_0023)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.importers.podcast_modules import file_words, read_time_maps
from podcast_scraper.db.schema import (
    content_items,
    documents,
    item_sidecars,
    podcast_ad_maps,
    podcast_word_timings,
)
from podcast_scraper.publishers import Publisher, Registry
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode, _news
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

_REGISTRY = Registry(
    publishers=(Publisher(id="org:example", name="Example", sources=("source:0001",)),)
)
BASE = "0001 - One"
BODY = "Hello there. General Kenobi.\n"
SEGMENTS = [
    {
        "id": 0,
        "start": 0.0,
        "end": 1.2,
        "text": "Hello there.",
        "words": [
            {"start": 0.0, "end": 0.5, "word": " Hello", "probability": 0.9},
            {"start": 0.5, "end": 1.2, "word": " there.", "probability": 0.8},
        ],
    },
    {"id": 1, "start": 1.2, "end": 2.0, "text": "General Kenobi.", "words": []},
]
AD_MAP = {"chars_removed": 0, "excised_ranges": [], "source_length": len(BODY)}


def _write(root: Path, *, adfree: bool = True) -> Path:
    run = root / "feeds" / "rss_example" / "run_20261101-000000"
    (run / "metadata").mkdir(parents=True)
    (run / "transcripts").mkdir()
    (run / "metadata" / f"{BASE}.metadata.json").write_text(json.dumps(_episode()), "utf-8")
    t = run / "transcripts"
    (t / f"{BASE}.txt").write_text(BODY, encoding="utf-8")
    (t / f"{BASE}.segments.json").write_text(json.dumps(SEGMENTS), encoding="utf-8")
    if adfree:
        (t / f"{BASE}.adfree.txt").write_text(BODY, encoding="utf-8")
        (t / f"{BASE}.adfree.admap.json").write_text(json.dumps(AD_MAP), encoding="utf-8")
    return t


def _variant_of(conn: Connection, document_id: int) -> str:  # noqa: F811
    return str(
        conn.execute(
            select(documents.c.variant).where(documents.c.document_id == document_id)
        ).scalar_one()
    )


def test_words_follow_the_files_entries_with_times_in_ms() -> None:
    assert file_words(SEGMENTS) == [
        [[0, 500, " Hello", 0.9], [500, 1200, " there.", 0.8]],
        [],
    ]


def test_a_file_whose_entries_carry_no_words_has_none() -> None:
    assert file_words([{"text": "a", "words": []}, {"text": "b"}]) is None
    assert file_words(None) is None


def test_the_raw_transcript_keeps_its_words_and_the_adfree_one_its_ad_map(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.refused == []
    assert (report.word_timings, report.ad_maps) == (1, 1)
    timing = conn.execute(select(podcast_word_timings)).mappings().one()
    assert _variant_of(conn, timing["document_id"]) == "raw"
    assert timing["words"] == file_words(SEGMENTS)
    ad_map = conn.execute(select(podcast_ad_maps)).mappings().one()
    assert _variant_of(conn, ad_map["document_id"]) == "adfree"
    assert ad_map["body"] == AD_MAP
    conn.rollback()


def test_a_second_import_writes_neither_again(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (again.word_timings, again.ad_maps, again.refused) == (0, 0, [])
    conn.rollback()


def test_a_changed_ad_map_refuses_the_item(conn: Connection, tmp_path: Path) -> None:  # noqa: F811
    t = _write(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    changed: dict[str, Any] = {**AD_MAP, "chars_removed": 5}
    (t / f"{BASE}.adfree.admap.json").write_text(json.dumps(changed), encoding="utf-8")
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert len(again.refused) == 1 and "podcast_ad_maps" in again.refused[0][1]
    conn.rollback()


def test_an_ad_map_that_is_not_json_refuses_the_item(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t / f"{BASE}.adfree.admap.json").write_text("{not json", encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0 and "not JSON" in report.refused[0][1]
    conn.rollback()


def test_an_episode_with_no_adfree_base_has_no_ad_map(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, adfree=False)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.word_timings, report.ad_maps) == (1, 0)
    conn.rollback()


ASR = {"language": "en", "segments": 2}
TURNS = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.2}]
CONTEXT = {"hosts": ["Maya"]}
ANCHORS = {"anchors": [[0.0, 0.0], [600.0, 30.5]]}


def _sidecars(conn: Connection) -> dict[str, Any]:  # noqa: F811
    return {r["kind"]: r["body"] for r in conn.execute(select(item_sidecars)).mappings()}


def test_an_episodes_sidecars_are_one_row_per_kind_each_its_file_whole(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t / f"{BASE}.asr.json").write_text(json.dumps(ASR), encoding="utf-8")
    (t / f"{BASE}.turns.json").write_text(json.dumps(TURNS), encoding="utf-8")
    (t / f"{BASE}.audioref.json").write_text("{}", encoding="utf-8")
    meta = t.parent / "metadata"
    (meta / f"{BASE}.context.json").write_text(json.dumps(CONTEXT), encoding="utf-8")
    relpath = f"feeds/rss_example/run_20261101-000000/metadata/{BASE}.metadata.json"
    (tmp_path / "audio_time_maps.json").write_text(json.dumps({relpath: ANCHORS}), "utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.refused == [] and report.sidecars == 4
    assert _sidecars(conn) == {
        "asr": ASR,
        "turns": TURNS,
        "context": CONTEXT,
        "audio_time_map": ANCHORS,
    }
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (again.sidecars, again.refused) == (0, [])
    conn.rollback()


def test_the_rows_time_maps_are_the_files_once_imported(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """2c: served from rows, an episode's map is its ``audio_time_map`` sidecar, sorted."""
    from podcast_scraper.db.importers.podcast_modules import TIME_MAPS_FILE
    from podcast_scraper.server.app_audio_drift import maps_from_rows

    _write(tmp_path)
    relpath = f"feeds/rss_example/run_20261101-000000/metadata/{BASE}.metadata.json"
    maps = {relpath: {"anchors": [[600.0, 30.5], [0.0, 0.0]]}}
    (tmp_path / TIME_MAPS_FILE).write_text(json.dumps(maps), "utf-8")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    item_id = conn.execute(select(content_items.c.item_id)).scalar_one()
    from_rows = maps_from_rows(conn, [(relpath, item_id), ("not/served.metadata.json", -1)])
    assert from_rows == {relpath: ((0.0, 0.0), (600.0, 30.5))}
    conn.rollback()


def test_the_rows_time_maps_read_a_catalog_larger_than_one_intent_call(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The maps are read for every served episode (3,610 on dry0066), more than one by-key
    call takes, so they are read in calls of at most ``MAX_KEYS`` ids (row 31)."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.importers.podcast_modules import TIME_MAPS_FILE
    from podcast_scraper.server.app_audio_drift import maps_from_rows

    _write(tmp_path)
    relpath = f"feeds/rss_example/run_20261101-000000/metadata/{BASE}.metadata.json"
    maps = {relpath: {"anchors": [[0.0, 1.0]]}}
    (tmp_path / TIME_MAPS_FILE).write_text(json.dumps(maps), "utf-8")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    item_id = conn.execute(select(content_items.c.item_id)).scalar_one()
    monkeypatch.setattr(intents, "MAX_KEYS", 2)
    served = [("a.metadata.json", -3), (relpath, item_id), ("b.metadata.json", -2)]
    assert maps_from_rows(conn, served) == {relpath: ((0.0, 1.0),)}
    conn.rollback()


def test_a_changed_sidecar_refuses_the_item(conn: Connection, tmp_path: Path) -> None:  # noqa: F811
    t = _write(tmp_path)
    (t / f"{BASE}.turns.json").write_text(json.dumps(TURNS), encoding="utf-8")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    (t / f"{BASE}.turns.json").write_text(json.dumps(TURNS + TURNS), encoding="utf-8")
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert len(again.refused) == 1 and "turns sidecar" in again.refused[0][1]
    conn.rollback()


@pytest.mark.parametrize(
    "text",
    [
        "[not json",
        '[{"speaker": NaN}]',
        '[{"speaker": Infinity}]',
        '[{"speaker": "a\\u0000b"}]',
        '["\\ud800"]',
    ],
)
def test_a_sidecar_that_cannot_be_stored_is_skipped_and_the_episode_imported(
    conn: Connection, tmp_path: Path, text: str  # noqa: F811
) -> None:
    """The files serve such an episode with that sidecar's surface empty (player's translation
    status test, 2026-11-30), so the rows keep the episode and list the sidecar as skipped."""
    t = _write(tmp_path)
    (t / f"{BASE}.turns.json").write_text(text, encoding="utf-8")
    (t / f"{BASE}.asr.json").write_text(json.dumps(ASR), encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.refused, report.sidecars) == (1, [], 1)
    assert [reason.split(":")[0] for _, reason in report.skipped] == ["turns sidecar"]
    assert _sidecars(conn) == {"asr": ASR}
    assert (report.word_timings, report.ad_maps) == (1, 1)
    conn.rollback()


BRIDGE = {"identities": [{"id": "person:maya", "sources": {"gi": True, "kg": True}}]}


def test_an_episodes_bridge_is_its_bridge_sidecar_the_files_json_whole(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t.parent / "metadata" / f"{BASE}.bridge.json").write_text(json.dumps(BRIDGE), "utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.refused, report.sidecars) == (1, [], 1)
    assert _sidecars(conn) == {"bridge": BRIDGE}
    conn.rollback()


def test_an_episode_with_no_bridge_has_no_bridge_sidecar(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.refused, report.sidecars) == (1, [], 0)
    assert "bridge" not in _sidecars(conn)
    conn.rollback()


def test_a_bridge_that_is_not_json_is_skipped_and_the_episode_imported(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t.parent / "metadata" / f"{BASE}.bridge.json").write_text("{not json", "utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.refused, report.sidecars) == (1, [], 0)
    assert [reason.split(":")[0] for _, reason in report.skipped] == ["bridge sidecar"]
    conn.rollback()


def test_a_news_items_bridge_under_sources_is_its_bridge_sidecar_and_its_has_bridge(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper.publishers import Publisher

    meta = tmp_path / "sources" / "news_article" / "example" / "run_20261124-060000" / "metadata"
    meta.mkdir(parents=True)
    (meta / "0001 - A headline.metadata.json").write_text(json.dumps(_news()), "utf-8")
    (meta / "0001 - A headline.bridge.json").write_text(json.dumps(BRIDGE), "utf-8")
    registry = Registry(
        publishers=(Publisher(id="org:example", name="Example", domains=("example.com",)),)
    )
    report = import_corpus(conn, tmp_path, registry=registry, unlisted="review")
    assert (report.items, report.refused, report.sidecars) == (1, [], 1)
    assert _sidecars(conn) == {"bridge": BRIDGE}
    attrs = conn.execute(select(content_items.c.type_attrs)).scalar_one()
    assert attrs["has_bridge"] is True
    conn.rollback()


def test_an_ad_map_jsonb_cannot_hold_refuses_the_item_and_leaves_no_rows(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t / f"{BASE}.adfree.admap.json").write_text('{"chars_removed": NaN}', encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0 and len(report.refused) == 1
    for table in (documents, item_sidecars, podcast_word_timings, podcast_ad_maps):
        assert conn.execute(select(table)).first() is None
    conn.rollback()


def test_a_time_maps_file_that_is_not_an_object_refuses_the_import(tmp_path: Path) -> None:
    (tmp_path / "audio_time_maps.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="not an object"):
        read_time_maps(tmp_path)
    assert read_time_maps(tmp_path / "absent") == {}


def test_a_float_postgres_returns_as_an_integer_is_not_a_change(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t / f"{BASE}.adfree.admap.json").write_text(
        json.dumps({**AD_MAP, "big": 1e23}), encoding="utf-8"
    )
    (t / f"{BASE}.turns.json").write_text(json.dumps([{"end": 1e23}]), encoding="utf-8")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert again.refused == []
    conn.rollback()


def test_a_file_of_json_null_is_stored_and_a_second_import_is_no_change(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``col == None`` compiles to ``IS NULL``, which a stored JSON ``null`` is not: the second
    import read its own row as another value and refused the episode (fable review,
    2026-11-30)."""
    t = _write(tmp_path)
    (t / f"{BASE}.turns.json").write_text("null", encoding="utf-8")
    (t / f"{BASE}.adfree.admap.json").write_text("null", encoding="utf-8")
    first = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (first.items, first.refused, first.skipped) == (1, [], [])
    assert _sidecars(conn) == {"turns": None}
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (again.items, again.refused, again.sidecars, again.ad_maps) == (1, [], 0, 0)
    conn.rollback()


def test_deleting_an_item_deletes_its_timings_ad_maps_and_sidecars(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t / f"{BASE}.turns.json").write_text(json.dumps(TURNS), encoding="utf-8")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    conn.execute(content_items.delete())
    for table in (item_sidecars, podcast_word_timings, podcast_ad_maps):
        assert conn.execute(select(table)).first() is None
    conn.rollback()
