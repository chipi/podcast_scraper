"""Where a segment's label differs from the last printed name, every surface that reads the joined
transcript text shows a turn prefix with the segment's shown name (database's ruling, 2026-12-19:
the 96 served items whose later voice has no ``Name:`` of its own sit under the other voice's
printed name). Split into segments, then substitute; no stored row is written. Synthetic text."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db import engines, intents
from podcast_scraper.db.schema import segments
from podcast_scraper.db.transcript_segments import shown_body
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search
from podcast_scraper.server import rows_transcript_files as rtf
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_shown_speakers import _chunk, _World

#: The stored body: Ben's second and fourth segments open with no name of their own.
STORED = (
    "Ann: Hello there.\n"
    "A line of the second voice.\n"
    "Ben: With a name now.\n"
    "Another unnamed line of the second voice.\n"
    "More of Ben, same voice, no name needed.\n"
    "A line of the first voice.\n"
)
SHOWN = (
    "Ann: Hello there.\n"
    "Ben Cole: A line of the second voice.\n"
    "Ben Cole: With a name now.\n"
    "Another unnamed line of the second voice.\n"
    "More of Ben, same voice, no name needed.\n"
    "Ann: A line of the first voice.\n"
)


def _fill(w: _World) -> dict[str, int]:
    ids = {"ann": w.speaker("person:ann", "Ann"), "ben": w.speaker("person:ben", "Ben Cole")}
    # Seg 2 is printed under the stored label's own spelling; 3 and 4 follow it unprinted.
    w.say("Ann: Hello there.\n", "Ann", ids["ann"])
    w.say("A line of the second voice.\n", "Ben", ids["ben"])
    w.say("Ben: With a name now.\n", "Ben", ids["ben"])
    w.say("Another unnamed line of the second voice.\n", "Ben", ids["ben"])
    w.say("More of Ben, same voice, no name needed.\n", "Ben", ids["ben"])
    w.say("A line of the first voice.\n", "Ann", ids["ann"])
    return ids


def test_the_plain_body_shows_the_later_voice_under_its_own_name(
    conn: Connection,  # noqa: F811
) -> None:
    w = _World(conn)
    _fill(w)
    assert shown_body(conn, w.item, w.document) == SHOWN
    conn.rollback()


def test_the_text_file_of_the_plain_tab_shows_it_and_the_stored_body_is_untouched(
    conn: Connection,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _World(conn)
    _fill(w)
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", lambda _engine: contextlib.nullcontext(conn))
    monkeypatch.setattr(rtf, "_item_id", lambda _root, _relpath, **_k: w.item)
    relpath = "feeds/rss_x_1/run_1/transcripts/0001 - E.txt"
    plain = rtf.rows_text_file(Path("/r"), relpath, viewer=Viewer.ADMIN, shown=True)
    assert plain == (SHOWN, "text/plain; charset=utf-8")
    stored = rtf.rows_text_file(Path("/r"), relpath, viewer=Viewer.ADMIN)
    assert stored == (STORED, "text/plain; charset=utf-8")
    conn.rollback()


def test_a_search_hit_shows_the_turn_prefix_where_the_label_changes(
    conn: Connection,  # noqa: F811
) -> None:
    w = _World(conn)
    ids = _fill(w)
    both = [ids["ann"], ids["ben"]]
    _chunk(w, "chunk:s__1:0", (0, 0, 5, 27), both)
    # Starts inside the second voice's first segment: no name above it to be mistaken for.
    _chunk(w, "chunk:s__1:1", (1, 2, 3, 20), [ids["ben"]])
    found = {
        r["natural_id"]: r
        for r in intents.chunks_by_natural_ids(conn, ["chunk:s__1:0", "chunk:s__1:1"])
    }
    assert found["chunk:s__1:0"]["text"] == SHOWN
    assert found["chunk:s__1:1"]["text"] == (
        "line of the second voice.\nBen Cole: With a name now.\nAnother unnamed line"
    )
    out = corpus_search._hydrate_transcript_hits(
        [{"doc_id": "chunk:s__1:0", "text": "index", "metadata": {"doc_type": "transcript"}}],
        lambda keys: intents.chunks_by_natural_ids(conn, keys),
        viewer=Viewer.ADMIN,
    )
    assert out[0]["text"] == SHOWN
    conn.rollback()


def test_an_english_render_hit_shows_the_turn_prefix_where_the_label_changes(
    conn: Connection,  # noqa: F811
) -> None:
    w = _World(conn)
    ids = _fill(w)
    english = _document(conn, w.item, variant="en")
    lines = [
        ("Ann: Hello there.\n", "Ann", "ann"),
        ("A line of the second voice.\n", "Ben", "ben"),
        ("Ben: With a name now.\n", "Ben", "ben"),
    ]
    for seq, (text, label, who) in enumerate(lines):
        conn.execute(
            insert(segments).values(
                item_id=w.item,
                document_id=english,
                seq=seq,
                start_ms=seq * 1000,
                end_ms=seq * 1000 + 900,
                speaker_id=ids[who],
                speaker_label=label,
                source_segment_id=f"e{seq}",
                text=text,
            )
        )
    got = intents.english_passages(
        conn, [("hit-a", w.item, 0, 3000), ("hit-b", w.item, 1000, 3000)]
    )
    assert got["hit-a"] == (
        "Ann: Hello there.\nBen Cole: A line of the second voice.\nBen Cole: With a name now."
    )
    # The window opens on the second voice's unnamed line: nothing above it in the hit.
    assert got["hit-b"] == "A line of the second voice.\nBen Cole: With a name now."
    conn.rollback()


def test_the_rule_in_one_place() -> None:
    from podcast_scraper.document_cut import show_turns

    def parts(*rows: Any) -> list[Any]:
        return list(rows)

    # Same shown name under two labels, or no label: nothing is added.
    assert show_turns(parts(("A: x\n", "A", "Al"), ("y\n", "B", "Al"), ("z\n", None, None))) == [
        "Al: x\n",
        "y\n",
        "z\n",
    ]
    # A mid-line start is a new turn line of its own.
    assert show_turns(parts(("A: x ", "A", None), ("  y\n", "B", None))) == [
        "A: x ",
        "\nB: y\n",
    ]
    # A name printed inside a later segment is the last printed.
    assert show_turns(parts(("A: x\n", "A", None), ("B: y\n", "B", None), ("z\n", "B", None))) == [
        "A: x\n",
        "B: y\n",
        "z\n",
    ]
    # An empty segment and a diarization prefix are not turns to add to.
    assert show_turns(
        parts(("A: x\n", "A", None), ("", "B", None), ("SPEAKER_01: y\n", "B", None))
    ) == ["A: x\n", "", "SPEAKER_01: y\n"]
    # A chunk that starts mid-line, and a first segment with no name above it.
    assert show_turns(parts(("tail\n", "A", None), ("z\n", "B", None)), at_line_start=False) == [
        "tail\n",
        "B: z\n",
    ]
