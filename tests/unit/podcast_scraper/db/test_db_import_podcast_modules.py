"""A podcast transcript's word timings and an ad-free transcript's ad map as rows beside its
documents (db.importers.podcast_modules, corpus_0023)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.importers.podcast_modules import file_words
from podcast_scraper.db.schema import documents, podcast_ad_maps, podcast_word_timings
from podcast_scraper.publishers import Registry
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

_REGISTRY = Registry(publishers=())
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
    report = import_corpus(conn, tmp_path, registry=_REGISTRY)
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
    import_corpus(conn, tmp_path, registry=_REGISTRY)
    again = import_corpus(conn, tmp_path, registry=_REGISTRY)
    assert (again.word_timings, again.ad_maps, again.refused) == (0, 0, [])
    conn.rollback()


def test_a_changed_ad_map_refuses_the_item(conn: Connection, tmp_path: Path) -> None:  # noqa: F811
    t = _write(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY)
    changed: dict[str, Any] = {**AD_MAP, "chars_removed": 5}
    (t / f"{BASE}.adfree.admap.json").write_text(json.dumps(changed), encoding="utf-8")
    again = import_corpus(conn, tmp_path, registry=_REGISTRY)
    assert len(again.refused) == 1 and "podcast_ad_maps" in again.refused[0][1]
    conn.rollback()


def test_an_ad_map_that_is_not_json_refuses_the_item(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    t = _write(tmp_path)
    (t / f"{BASE}.adfree.admap.json").write_text("{not json", encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY)
    assert report.items == 0 and "not JSON" in report.refused[0][1]
    conn.rollback()


def test_an_episode_with_no_adfree_base_has_no_ad_map(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, adfree=False)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY)
    assert (report.word_timings, report.ad_maps) == (1, 0)
    conn.rollback()
