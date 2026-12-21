"""A podcast item's transcript files as documents and segments (db.importers.corpus_documents)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers import corpus_documents as _documents
from podcast_scraper.db.importers.corpus_documents import (
    ARTICLE,
    DocumentRefused,
    import_documents,
    joined_body,
    transcript_files,
)
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, conn, url  # noqa: F401

BASE = "0001 - An episode_abc"


def _write(directory: Path, name: str, body: str | bytes) -> Path:
    path = directory / name
    path.write_bytes(body.encode("utf-8") if isinstance(body, str) else body)
    return path


def _segments(directory: Path, name: str, entries: list[dict[str, object]]) -> None:
    (directory / name).write_text(json.dumps(entries), encoding="utf-8")


def _variants(directory: Path, language: str | None = None) -> dict[str, str]:
    return {f.variant: f.path.name for f in transcript_files(directory, BASE, language)}


#: A translation ledger as the stage writes it once the swap happened: units, status translated.
SWAPPED_LEDGER = json.dumps(
    {"status": "translated", "units": [{"unit_id": "t0000.u01", "status": "ok"}]}
)
#: The ledger the stage writes when only the title and description were translated (#2776).
METADATA_ONLY_LEDGER = json.dumps(
    {"status": "skipped", "skip_reason": "not_a_diarized_screenplay", "units": [], "title_en": "E"}
)


def test_each_file_gets_its_variant_and_the_anon_copy_is_skipped(tmp_path: Path) -> None:
    for suffix in (".txt", ".cleaned.txt", ".adfree.txt", ".anon.txt"):
        _write(tmp_path, BASE + suffix, "a\n")
    _write(tmp_path, "0001 - Another_abc.txt", "other\n")
    assert _variants(tmp_path, "en") == {
        "raw": BASE + ".txt",
        "cleaned": BASE + ".cleaned.txt",
        "adfree": BASE + ".adfree.txt",
    }


def test_only_the_bodies_with_a_segments_file_carry_it(tmp_path: Path) -> None:
    _write(tmp_path, BASE + ".txt", "a\n")
    _write(tmp_path, BASE + ".cleaned.txt", "a\n")
    _segments(tmp_path, BASE + ".segments.json", [])
    found = {f.variant: f.segments_path for f in transcript_files(tmp_path, BASE, "en")}
    assert found["raw"] == tmp_path / (BASE + ".segments.json")
    assert found["cleaned"] is None


def test_a_translated_item_has_its_source_raw_and_its_english_render_en(tmp_path: Path) -> None:
    _write(tmp_path, BASE + ".txt", "Hello\n")
    _write(tmp_path, BASE + ".es.txt", "Hola\n")
    _write(tmp_path, BASE + ".translation.json", SWAPPED_LEDGER)
    assert _variants(tmp_path, "es") == {"en": BASE + ".txt", "raw": BASE + ".es.txt"}


@pytest.mark.parametrize(
    "ledger",
    [
        METADATA_ONLY_LEDGER,
        # No units: no swap, whatever the status says (a swap needs every unit translated).
        json.dumps({"status": "translated", "units": []}),
        "{}",
        "not json",
    ],
)
def test_a_ledger_that_records_no_swap_leaves_the_body_raw(tmp_path: Path, ledger: str) -> None:
    """#2776 (database's rule, 2026-12-11): the stage writes a ledger for an episode whose
    transcript was not translated, holding only its English title and description. Its
    ``<base>.txt`` is still the source: ``raw``, never the English render of an item with no
    source. It was refused as that until the rule read the ledger rather than its existence."""
    _write(tmp_path, BASE + ".txt", "Hola\n")
    _write(tmp_path, BASE + ".adfree.txt", "Hola\n")
    _write(tmp_path, BASE + ".translation.json", ledger)
    assert _variants(tmp_path, "es") == {"raw": BASE + ".txt", "adfree": BASE + ".adfree.txt"}


def test_an_untranslated_item_in_another_language_has_its_body_raw_and_no_en(
    tmp_path: Path,
) -> None:
    """Database, 2026-11-29: a non-English item that was never translated has one body, its
    source, so it is ``raw`` and no ``en`` document exists; it used to be refused as an English
    render with no source, so it never reached the rows."""
    _write(tmp_path, BASE + ".txt", "Hola\n")
    _write(tmp_path, BASE + ".adfree.txt", "Hola\n")
    assert _variants(tmp_path, "es") == {"raw": BASE + ".txt", "adfree": BASE + ".adfree.txt"}


@pytest.mark.parametrize(
    "names, language, refusal",
    [
        ([".txt", ".cleaned.adfree.txt"], "en", "stacked"),
        ([".txt", ".es.txt"], "es", "with no .*translation.json"),
        ([".txt", ".translation.json"], "es", "English render of a es item"),
        ([".txt", ".es.txt", ".fr.txt", ".translation.json"], "es", "both variant raw"),
    ],
)
def test_what_cannot_be_named_one_way_is_refused(
    tmp_path: Path, names: list[str], language: str, refusal: str
) -> None:
    for suffix in names:
        _write(tmp_path, BASE + suffix, SWAPPED_LEDGER if suffix == ".translation.json" else "x\n")
    with pytest.raises(DocumentRefused, match=refusal):
        transcript_files(tmp_path, BASE, language)


def test_the_importer_skips_a_retired_variant_only_and_logs_it(
    conn: Connection, tmp_path: Path, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "Welcome back.\n")
    _write(tmp_path, BASE + ".cleaned.txt", "Welcome.\n")
    item = _item(conn, _source(conn))
    migration = conn.execute(
        text(
            "INSERT INTO corpus.corpus_migrations (natural_id, status) VALUES "
            "('0084_t', 'applied') RETURNING migration_id"
        )
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.documents_retired (item_id, kind, variant, migration_id) "
            "VALUES (:i, 'transcript', 'cleaned', :m)"
        ),
        {"i": item, "m": migration},
    )
    _documents.IMPORT_OUTCOMES.clear()
    with caplog.at_level("WARNING", logger="podcast_scraper.db.importers.corpus_documents"):
        imported = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    assert [(d.variant, d.inserted) for d in imported] == [("raw", True)]
    assert (
        conn.execute(
            text(
                "SELECT count(*) FROM corpus.documents WHERE item_id = :i AND variant = 'cleaned'"
            ),
            {"i": item},
        ).scalar_one()
        == 0
    )
    assert any(
        f"item {item}" in r.getMessage() and "cleaned" in r.getMessage() for r in caplog.records
    )
    assert _documents.IMPORT_OUTCOMES["retired_document"] == 1
    conn.rollback()


def test_the_importer_with_three_files_skips_the_retired_one_and_writes_the_rest(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """A listed item: raw and adfree written, cleaned skipped (counter 1); an unlisted item with
    the same three files writes all three (counter still 1)."""
    for suffix in (".txt", ".cleaned.txt", ".adfree.txt"):
        _write(tmp_path, BASE + suffix, f"Body {suffix}.\n")
    source = _source(conn)
    listed, free = _item(conn, source, "1"), _item(conn, source, "2")
    migration = conn.execute(
        text(
            "INSERT INTO corpus.corpus_migrations (natural_id, status) VALUES "
            "('0084_t', 'applied') RETURNING migration_id"
        )
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.documents_retired (item_id, kind, variant, migration_id) "
            "VALUES (:i, 'transcript', 'cleaned', :m)"
        ),
        {"i": listed, "m": migration},
    )
    _documents.IMPORT_OUTCOMES.clear()
    files = transcript_files(tmp_path, BASE, "en")
    assert [d.variant for d in import_documents(conn, listed, files)] == ["raw", "adfree"]
    assert _documents.IMPORT_OUTCOMES["retired_document"] == 1
    assert [d.variant for d in import_documents(conn, free, files)] == ["raw", "cleaned", "adfree"]
    assert _documents.IMPORT_OUTCOMES["retired_document"] == 1
    conn.rollback()


def test_the_importer_keeps_the_ad_map_with_the_adfree_document_when_a_variant_is_retired(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``_write_documents`` pairs files and documents by position (``import_podcast_modules``)."""
    from podcast_scraper.db.importers.corpus_items import _Member, _write_documents

    run = tmp_path / "feeds" / "f" / "run_1"
    (run / "metadata").mkdir(parents=True)
    transcripts = run / "transcripts"
    transcripts.mkdir()
    _write(transcripts, BASE + ".txt", "Raw one.\n")
    _write(transcripts, BASE + ".cleaned.txt", "Cleaned one.\n")
    _write(transcripts, BASE + ".adfree.txt", "Free one.\n")
    (transcripts / (BASE + ".adfree.admap.json")).write_text('{"cuts": [[0, 1]]}', encoding="utf-8")
    item = _item(conn, _source(conn))
    migration = conn.execute(
        text(
            "INSERT INTO corpus.corpus_migrations (natural_id, status) VALUES "
            "('0084_t', 'applied') RETURNING migration_id"
        )
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.documents_retired (item_id, kind, variant, migration_id) "
            "VALUES (:i, 'transcript', 'cleaned', :m)"
        ),
        {"i": item, "m": migration},
    )
    doc = {
        "feed": {"feed_id": "sha256:" + "ab" * 32, "title": "A show", "language": "en"},
        "episode": {"episode_id": "item:1", "title": "E", "language": "en"},
    }
    meta = run / "metadata" / (BASE + ".metadata.json")
    written, _kind, modules = _write_documents(conn, item, _Member("r", meta, doc))
    assert [d.variant for d in written] == ["raw", "adfree"]
    assert modules[1] == 1
    assert conn.execute(
        text("SELECT document_id FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": item}
    ).all() == [(written[1].document_id,)]
    conn.rollback()


def test_a_body_becomes_segments_that_join_back_byte_for_byte(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    body = "Welcome back.\r\nToday, trails.\n"
    _write(tmp_path, BASE + ".txt", body)
    _segments(
        tmp_path,
        BASE + ".segments.json",
        [
            {"start": 0.0, "end": 1.9476, "text": "Welcome back.", "char_start": 0, "char_end": 13},
            {
                "start": 1.9476,
                "end": 4.0,
                "text": "Today, trails.",
                "char_start": 15,
                "char_end": 29,
            },
        ],
    )
    _write(tmp_path, BASE + ".cleaned.txt", "Welcome.\nTrails.\n")
    item = _item(conn, _source(conn))
    imported = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    assert [(d.variant, d.segments, d.inserted) for d in imported] == [
        ("raw", 2, True),
        ("cleaned", 2, True),
    ]
    raw = imported[0].document_id
    assert joined_body(conn, item, raw) == body
    rows = conn.execute(
        text(
            "SELECT seq, start_ms, end_ms FROM corpus.segments WHERE document_id = :d ORDER BY seq"
        ),
        {"d": raw},
    ).all()
    assert rows == [(0, 0, 1948), (1, 1948, 4000)]
    cleaned = imported[1].document_id
    assert conn.execute(
        text("SELECT start_ms FROM corpus.segments WHERE document_id = :d"), {"d": cleaned}
    ).scalars().all() == [None, None]
    conn.rollback()


def test_a_segment_row_stores_its_speaker_fields_and_the_import_counts_what_was_absorbed(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    body = "Maya: Hello there.\nLiam: Hi. Bye.\n"
    _write(tmp_path, BASE + ".txt", body)
    _segments(
        tmp_path,
        BASE + ".segments.json",
        [
            {
                "text": "Hello there.",
                "speaker_label": "Maya",
                "speaker_role": "host",
                "speaker": "SPEAKER_00",
            },
            {"text": "not in the body", "speaker_label": "Liam", "speaker": "SPEAKER_01"},
            {"text": "Hi. Bye.", "speaker_label": "Liam", "voice_type": "cameo"},
        ],
    )
    item = _item(conn, _source(conn))
    [raw] = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    assert (raw.segments, raw.absorbed, raw.absorbed_entries) == (2, 1, 1)
    assert joined_body(conn, item, raw.document_id) == body
    rows = conn.execute(
        text(
            "SELECT seq, speaker_label, voice_type, speaker_role, voice_id, source_segment_id"
            " FROM corpus.segments WHERE document_id = :d ORDER BY seq"
        ),
        {"d": raw.document_id},
    ).all()
    # The absorbed entry's voice is not its anchor's: a cut keeps its anchor's fields only.
    assert rows == [
        (0, "Maya", None, "host", "SPEAKER_00", "0"),
        (1, "Liam", "cameo", None, None, "2"),
    ]
    conn.rollback()


def test_a_second_import_writes_nothing_and_another_body_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "one\ntwo\n")
    item = _item(conn, _source(conn))
    first = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    again = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    assert [(d.document_id, d.segments, d.inserted) for d in again] == [
        (first[0].document_id, 2, False)
    ]
    assert conn.execute(text("SELECT count(*) FROM corpus.documents")).scalar_one() == 1
    _write(tmp_path, BASE + ".txt", "one\nchanged\n")
    with pytest.raises(DocumentRefused, match="another body"):
        import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    conn.rollback()


def test_version_one_is_created_and_a_re_import_compares_the_newest_version(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "one\n")
    item = _item(conn, _source(conn))
    first = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))[0]
    assert (
        conn.execute(
            text("SELECT change_kind FROM corpus.documents WHERE document_id = :d"),
            {"d": first.document_id},
        ).scalar_one()
        == "created"
    )
    second_body = "one\ntwo\n"
    second = conn.execute(
        text(
            "INSERT INTO corpus.documents (item_id, kind, variant, version, supersedes_id,"
            " change_kind, body_sha256) VALUES (:i, 'transcript', 'raw', 2, :s,"
            " 'retranscribed', :h) RETURNING document_id"
        ),
        {
            "i": item,
            "s": first.document_id,
            "h": hashlib.sha256(second_body.encode("utf-8")).hexdigest(),
        },
    ).scalar_one()
    _write(tmp_path, BASE + ".txt", second_body)
    again = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    assert [(d.document_id, d.inserted) for d in again] == [(second, False)]
    _write(tmp_path, BASE + ".txt", "one\n")
    with pytest.raises(DocumentRefused, match="another body"):
        import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    conn.rollback()


def test_a_re_import_compares_the_document_nothing_supersedes_not_the_highest_version(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Version 2 supersedes version 3, which supersedes version 1: version 2 is served."""
    _write(tmp_path, BASE + ".txt", "one\n")
    item = _item(conn, _source(conn))
    first = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))[0]

    def _version(version: int, supersedes: int, body: str) -> int:
        return int(
            conn.execute(
                text(
                    "INSERT INTO corpus.documents (item_id, kind, variant, version, supersedes_id,"
                    " change_kind, body_sha256) VALUES (:i, 'transcript', 'raw', :v, :s,"
                    " 'retranscribed', :h) RETURNING document_id"
                ),
                {
                    "i": item,
                    "v": version,
                    "s": supersedes,
                    "h": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                },
            ).scalar_one()
        )

    served = _version(2, _version(3, first.document_id, "other\n"), "served\n")
    _write(tmp_path, BASE + ".txt", "served\n")
    again = import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    assert [(d.document_id, d.inserted) for d in again] == [(served, False)]
    conn.rollback()


def test_an_unfinished_translation_swap_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, BASE + ".txt", "Hello\n")
    _write(tmp_path, BASE + ".es.txt", "Hola\n")
    _write(tmp_path, BASE + ".translation.json", SWAPPED_LEDGER)
    _segments(tmp_path, BASE + ".es.segments.json", [])
    with pytest.raises(DocumentRefused, match="unfinished translation swap"):
        transcript_files(tmp_path, BASE, "es")
    _segments(tmp_path, BASE + ".segments.json", [])
    assert _variants(tmp_path, "es") == {"en": BASE + ".txt", "raw": BASE + ".es.txt"}


def test_a_body_that_does_not_cut_is_refused_naming_its_file(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "one\n")
    _write(tmp_path, BASE + ".segments.json", "not json")
    item = _item(conn, _source(conn))
    with pytest.raises(DocumentRefused, match=r"0001 - An episode_abc\.txt: "):
        import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    conn.rollback()


def test_an_article_is_cut_into_paragraphs_with_its_fetch_time_and_hash(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    body = "First paragraph.\nStill first.\n\nSecond one.\n"
    _write(tmp_path, BASE + ".txt", body)
    _write(tmp_path, BASE + ".cleaned.txt", "First.\n\nSecond.\n")
    _write(tmp_path, BASE + ".raw.html", "<html></html>")
    item = _item(conn, _source(conn), content_type="news_article")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    fetched = datetime(2026, 11, 24, 6, 17, 36, tzinfo=timezone.utc)
    imported = import_documents(
        conn,
        item,
        transcript_files(tmp_path, BASE, "en"),
        kind=ARTICLE,
        fetched_at=fetched,
        body_sha256=digest,
        extraction="trafilatura",
        extractor_version="trafilatura/2.0.0",
    )
    assert [(d.variant, d.segments) for d in imported] == [("raw", 2), ("cleaned", 2)]
    row = conn.execute(
        text(
            "SELECT kind, fetched_at, body_sha256, extraction, extractor_version "
            "FROM corpus.documents WHERE document_id = :d"
        ),
        {"d": imported[0].document_id},
    ).one()
    assert tuple(row) == (ARTICLE, fetched, digest, "trafilatura", "trafilatura/2.0.0")
    assert joined_body(conn, item, imported[0].document_id) == body
    conn.rollback()


def test_an_article_whose_body_is_not_the_metadatas_hash_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "changed\n")
    item = _item(conn, _source(conn), content_type="news_article")
    with pytest.raises(DocumentRefused, match="not the metadata's body_sha256"):
        import_documents(
            conn, item, transcript_files(tmp_path, BASE, "en"), kind=ARTICLE, body_sha256="0" * 64
        )
    conn.rollback()
