"""A transcript's segment entries read back from ``corpus.segments`` (db.transcript_segments)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_documents import (
    import_documents,
    served_document,
    TRANSCRIPT,
    transcript_files,
)
from podcast_scraper.db.transcript_segments import raw_segments, raw_segments_of_documents
from podcast_scraper.server.segments_view import to_contract_segments
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, conn, url  # noqa: F401

BASE = "0001 - An episode_abc"


def _import(conn: Connection, directory: Path, body: str, entries: list) -> int:  # noqa: F811
    (directory / (BASE + ".txt")).write_text(body, encoding="utf-8")
    (directory / (BASE + ".segments.json")).write_text(json.dumps(entries), encoding="utf-8")
    item = _item(conn, _source(conn))
    import_documents(conn, item, transcript_files(directory, BASE, "en"))
    return item


def test_rows_and_the_file_give_the_same_contract_ids_by_position(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The contract's id is ``seg_`` plus the entry's 0-based position in the file on both paths,
    whatever the file's own ``id`` says (database's decision (a), 2026-11-30: 2,517,146 entries of
    2,603 files of snapshot-prod-20261129 number from 1 or otherwise not by position). Position is
    the one segment id: the rows', the file's and the word timings'."""
    entries = [
        {"id": 1, "start": 0.0, "end": 1.5, "text": " Hello there.", "speaker_label": "Maya"},
        {
            "id": 2,
            "start": 1.5,
            "end": 2.25,
            "text": " Hi.",
            "speaker_label": "SPEAKER_01",
            "voice_type": "unidentified",
            "speaker_role": "guest",
        },
    ]
    item = _import(conn, tmp_path, "Maya: Hello there.\nSPEAKER_01: Hi.\n", entries)
    from_rows = to_contract_segments(raw_segments(conn, item, "raw"))
    from_file = to_contract_segments(entries)
    assert [s.id for s in from_rows] == ["seg_0000", "seg_0001"]
    assert [s.id for s in from_file] == ["seg_0000", "seg_0001"]
    strip = [
        (s.start, s.end, s.text.strip(), s.speaker, s.speaker_kind, s.speaker_index)
        for s in from_file
    ]
    assert [
        (s.start, s.end, s.text, s.speaker, s.speaker_kind, s.speaker_index) for s in from_rows
    ] == strip
    conn.rollback()


def test_each_entry_reads_back_its_raw_voice_so_the_label_to_voices_map_is_the_files(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``speaker`` is the diarization voice (``SPEAKER_NN``) the file names per entry, stored as
    ``segments.voice_id``; an entry that names none reads back none."""
    entries = [
        {
            "start": 0.0,
            "end": 1.0,
            "text": "Hello.",
            "speaker_label": "Maya",
            "speaker": "SPEAKER_00",
        },
        {"start": 1.0, "end": 2.0, "text": "Hi.", "speaker_label": "Liam", "speaker": "SPEAKER_01"},
        {
            "start": 2.0,
            "end": 3.0,
            "text": "Again.",
            "speaker_label": "Maya",
            "speaker": "SPEAKER_02",
        },
        {"start": 3.0, "end": 4.0, "text": "Bye.", "speaker_label": "Liam"},
    ]
    item = _import(conn, tmp_path, "Maya: Hello.\nLiam: Hi.\nMaya: Again.\nLiam: Bye.\n", entries)
    got = raw_segments(conn, item, "raw")
    assert got is not None
    assert [e.get("speaker") for e in got] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02", None]

    def voices(rows: list) -> dict:
        out: dict = {}
        for e in rows:
            if e.get("speaker"):
                out.setdefault(e["speaker_label"], set()).add(e["speaker"])
        return out

    assert (
        voices(got)
        == voices(entries)
        == {
            "Maya": {"SPEAKER_00", "SPEAKER_02"},
            "Liam": {"SPEAKER_01"},
        }
    )
    conn.rollback()


def test_an_inverted_window_keeps_its_words_at_the_end_of_the_cut_before(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Entry 435 of one episode: end before start, stored with
    no times (``segments_span_check``)."""
    entries = [
        {"start": 1187.49, "end": 1189.57, "text": "Why don't you"},
        {"start": 1189.77, "end": 1181.51, "text": "rough So the big changes"},
        {"start": 1203.22, "end": 1206.899, "text": "Those were huge."},
    ]
    body = "Why don't you rough So the big changes Those were huge."
    item = _import(conn, tmp_path, body, entries)
    got = raw_segments(conn, item, "raw")
    assert got is not None
    assert [(e["start"], e["end"], e["text"]) for e in got] == [
        (1187.49, 1189.57, "Why don't you"),
        (1189.57, 1189.57, "rough So the big changes"),
        (1203.22, 1206.899, "Those were huge."),
    ]
    conn.rollback()


def test_no_served_document_or_no_entry_cuts_is_none(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    item = _item(conn, _source(conn))
    assert raw_segments(conn, item, "raw") is None
    (tmp_path / (BASE + ".txt")).write_text("one\ntwo\n", encoding="utf-8")
    import_documents(conn, item, transcript_files(tmp_path, BASE, "en"))
    assert raw_segments(conn, item, "raw") is None
    assert raw_segments(conn, item, "adfree") is None
    conn.rollback()


def test_an_untimed_first_cut_is_a_zero_length_window_at_zero(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    entries = [
        {"start": 5.0, "end": 2.0, "text": "Inverted first."},
        {"start": 6.0, "end": 7.5, "text": "Then timed."},
    ]
    item = _import(conn, tmp_path, "Inverted first. Then timed.", entries)
    got = raw_segments(conn, item, "raw")
    assert got is not None
    assert [(e["id"], e["start"], e["end"]) for e in got] == [(0, 0.0, 0.0), (1, 6.0, 7.5)]
    conn.rollback()


def test_many_documents_are_read_under_the_bind_limit_with_the_same_entries(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """One statement binds at most 65,535 parameters, and this one takes an item and a document
    per document: about 3.7 times the walk corpus's 4,721 items and 12,932 segment documents
    reached it (database's sweep, 2026-12-13). 35,000 documents bind 70,000."""
    entries = [{"start": 0.0, "end": 1.0, "text": "Only."}]
    item = _import(conn, tmp_path, "Only.", entries)
    served = served_document(conn, item, TRANSCRIPT, "raw")
    assert served is not None
    asked = {served[0]: item, **{10_000_000 + i: 20_000_000 + i for i in range(35_000)}}

    got = raw_segments_of_documents(conn, asked)

    assert got[served[0]] == raw_segments(conn, item, "raw")
    assert sum(v is None for v in got.values()) == 35_000
    conn.rollback()


def test_a_window_reads_the_segment_that_ends_inside_it_across_a_gap(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``entries_in_windows`` (batch 5 row 4): a window from 6 s before a quote at 60 s starts at
    the first entry that ends inside it, so a lead-in that starts before the window and ends
    before the quote, across a gap, is read; a lower bound on the start (``by_start``) loses it."""
    from sqlalchemy import text

    from podcast_scraper.db.transcript_segments import entries_in_windows, Window

    entries = [
        {"start": 0.0, "end": 50.0, "text": "Long before.", "speaker_label": "Maya"},
        {"start": 53.0, "end": 59.0, "text": "The lead-in.", "speaker_label": "Maya"},
        {"start": 60.5, "end": 80.0, "text": "The quote.", "speaker_label": "Liam"},
        {"start": 80.0, "end": 100.0, "text": "After.", "speaker_label": "Maya"},
    ]
    body = "Maya: Long before.\nMaya: The lead-in.\nLiam: The quote.\nMaya: After.\n"
    item = _import(conn, tmp_path, body, entries)
    document = conn.execute(
        text(
            "SELECT document_id FROM corpus.documents"
            " WHERE item_id = :i AND kind = 'transcript' AND variant = 'raw'"
        ),
        {"i": item},
    ).scalar_one()
    window = Window(item, document, 60_000 - 6_000, 60_000 + 30_000)

    def texts(read: object) -> list:
        return [e["text"].strip() for e in read.entries]  # type: ignore[attr-defined]

    (read,) = entries_in_windows(conn, [window], before=True)
    assert texts(read) == ["The lead-in.", "The quote.", "After."]
    assert [e["text"].strip() for e in read.before] == ["Long before."]
    (start_bound,) = entries_in_windows(conn, [window], by_start=True)
    assert texts(start_bound) == ["The quote.", "After."]
    conn.rollback()


def _plan_nodes(node: dict) -> list:
    return [node] + [n for child in node.get("Plans", []) for n in _plan_nodes(child)]


@pytest.mark.parametrize("before", [False, True])
def test_each_window_is_read_on_its_own_not_filtered_against_every_segment(
    conn: Connection, tmp_path: Path, before: bool  # noqa: F811
) -> None:
    """The ad-free twins' read (no lookback, batch 5 row 4c) once let the planner pull the window's
    rows into the join: every segment of the document, filtered against each window's bounds
    (146 s for 1,840 windows on a prod-sized copy, the reel warm timed out on every chunk). The
    plan of both reads is driven by the windows, as one lookup each: the windows' ``unnest`` is
    the first row source, and no join filters a row against a window's first or last seq."""
    from sqlalchemy import event, text

    from podcast_scraper.db.transcript_segments import entries_in_windows, Window

    entries = [
        {"start": float(k), "end": k + 1.0, "text": f"Line {k}.", "speaker_label": "Maya"}
        for k in range(200)
    ]
    item = _import(conn, tmp_path, "".join(f"Maya: Line {k}.\n" for k in range(200)), entries)
    document = conn.execute(
        text(
            "SELECT document_id FROM corpus.documents"
            " WHERE item_id = :i AND kind = 'transcript' AND variant = 'raw'"
        ),
        {"i": item},
    ).scalar_one()
    windows = [Window(item, document, k * 1000, k * 1000 + 5000) for k in range(0, 150, 7)]
    seen: list = []

    def statement(_c: object, _cur: object, sql: str, params: object, *_rest: object) -> None:
        if sql.startswith("WITH w("):
            seen.append((sql, params))

    event.listen(conn, "before_cursor_execute", statement)
    try:
        reads = entries_in_windows(conn, windows, by_start=not before, before=before)
    finally:
        event.remove(conn, "before_cursor_execute", statement)
    alone = [entries_in_windows(conn, [w], by_start=not before, before=before)[0] for w in windows]
    assert reads == alone and all(r.entries for r in reads)
    ((sql, params),) = seen
    (plan,) = conn.exec_driver_sql("EXPLAIN (FORMAT JSON) " + sql, params).scalar_one()
    nodes = _plan_nodes(plan["Plan"])
    assert [n["Join Filter"] for n in nodes if "InitPlan" in n.get("Join Filter", "")] == []
    first = plan["Plan"]
    while first.get("Plans"):
        first = first["Plans"][0]
    assert (first["Node Type"], first.get("Alias")) == ("Function Scan", "unnest")
    conn.rollback()


def test_any_number_of_windows_is_one_statement_compiled_once(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Batch 5 row 4c: the windows were written into the SQL as five binds each, so every window
    count was its own statement and its own compiled-cache entry (65 after one reel_topics call on
    a prod-sized copy, holding 425,788 objects). The windows are now bound as arrays: one text for
    any count, compiled once, read as before."""
    from sqlalchemy import event, text

    from podcast_scraper.db.transcript_segments import (
        documents_with_entries,
        entries_in_windows,
        Window,
    )

    entries = [
        {"start": float(k), "end": k + 1.0, "text": f"Line {k}.", "speaker_label": "Maya"}
        for k in range(40)
    ]
    item = _import(conn, tmp_path, "".join(f"Maya: Line {k}.\n" for k in range(40)), entries)
    document = conn.execute(
        text(
            "SELECT document_id FROM corpus.documents"
            " WHERE item_id = :i AND kind = 'transcript' AND variant = 'raw'"
        ),
        {"i": item},
    ).scalar_one()
    windows = [Window(item, document, k * 1000, k * 1000 + 3000) for k in range(0, 30, 3)]
    sent: list = []

    def statement(_c: object, _cur: object, sql: str, *_rest: object) -> None:
        if sql.lstrip().startswith("WITH"):
            sent.append(sql)

    cache = conn.engine._compiled_cache
    assert cache is not None
    event.listen(conn, "before_cursor_execute", statement)
    try:
        for before in (False, True):
            sent.clear()
            one = entries_in_windows(conn, windows[:1], by_start=not before, before=before)
            size = len(cache)
            many = entries_in_windows(conn, windows, by_start=not before, before=before)
            assert len(cache) == size
            assert len(set(sent)) == 1 and len(sent) == 2
            assert one == many[:1] and all(r.entries for r in many)
        sent.clear()
        assert documents_with_entries(conn, {document: item}) == {document}
        size = len(cache)
        assert documents_with_entries(conn, {document: item, document + 10_000: item}) == {document}
        assert len(cache) == size
        assert len(set(sent)) == 1 and len(sent) == 2
    finally:
        event.remove(conn, "before_cursor_execute", statement)
    conn.rollback()
