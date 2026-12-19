"""A segment's speaker is shown by its ledger display, at read time, on every reader that shows it
(operator's ruling (5), 2026-12-19): the transcript viewer's body, the served segment entries, a
transcript search hit's text and its speakers. No stored row is written."""

from __future__ import annotations

import contextlib
import json
from typing import Any, Optional

import pytest
from sqlalchemy import insert, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import engines, intents
from podcast_scraper.db.schema import content_items, identity_clusters, search_chunks, segments
from podcast_scraper.db.transcript_segments import raw_segments, shown_body
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.document_cut import show_turn_label
from podcast_scraper.search import corpus_search
from podcast_scraper.server import rows_transcript_files as rtf
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _build,
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _named, _typed

DECIDED = {"rule": "publisher"}

#: (stored label, display of its speaker's canonical, decided?) of the four of 0083, 0025's kept
#: respelling and an undecided one.
FOUR = [
    ("swyx", "Swyx"),
    ("Yushan", "Yushan Li"),
    ("Tatiana Teixeira", "Tatiana"),
    ("Dr Carla Mitchell", "Dr. Carla Mitchell"),
]


class _World:
    def __init__(self, c: Connection) -> None:
        self.conn = c
        self.item = _item(c, _source(c), "1", served=1)
        self.document = _document(c, self.item, variant="raw")
        self.build = _build(c, "published")
        self.seq = 0
        self.rows: list[dict[str, Any]] = []

    def speaker(
        self, natural_id: str, display: Optional[str], evidence: Optional[dict[str, Any]] = DECIDED
    ) -> int:
        entity = _typed(self.conn, natural_id, "person", natural_id.split(":")[1])
        if display is not None:
            self.conn.execute(
                insert(identity_clusters),
                [_named(self.build, entity, display, evidence or {})],
            )
        return entity

    def say(self, text: str, label: Optional[str], speaker: Optional[int]) -> int:
        seq = self.seq
        self.seq += 1
        self.conn.execute(
            insert(segments).values(
                item_id=self.item,
                document_id=self.document,
                seq=seq,
                start_ms=seq * 1000,
                end_ms=seq * 1000 + 900,
                speaker_id=speaker,
                speaker_label=label,
                source_segment_id=str(seq),
                text=text,
            )
        )
        return seq


def _world(c: Connection) -> tuple[_World, dict[str, int]]:  # noqa: F811
    w = _World(c)
    ids = {
        "swyx": w.speaker("person:swyx", "Swyx"),
        "Yushan": w.speaker("person:yushan", "Yushan Li"),
        "Tatiana Teixeira": w.speaker("person:tatiana", "Tatiana"),
        "Dr Carla Mitchell": w.speaker("person:carla", "Dr. Carla Mitchell"),
        "Yu Shan": w.speaker("person:yu-shan", "Yushan"),
        "Bob": w.speaker("person:bob", "Robert Undecided", evidence={}),
        "Liam": w.speaker("person:liam", None),
    }
    # An alias of Swyx shows its canonical's display, as shown_label does.
    ids["swyx-alias"] = _typed(c, "person:swyx-2", "person", "swyx2", canonical_id=ids["swyx"])
    return w, ids


def _fill(w: _World, ids: dict[str, int]) -> None:
    w.say("swyx: Hello there.\n", "swyx", ids["swyx-alias"])
    w.say("Yushan: Hi. Yushan: said mid-line\n", "Yushan", ids["Yushan"])
    w.say(
        "Tatiana Teixeira: Ok.\nTatiana Teixeira: Again.\n",
        "Tatiana Teixeira",
        ids["Tatiana Teixeira"],
    )
    w.say("Dr Carla Mitchell: Well.\n", "Dr Carla Mitchell", ids["Dr Carla Mitchell"])
    w.say("Yu Shan: Respelled.\n", "Yu Shan", ids["Yu Shan"])
    w.say("Bob: Undecided.\n", "Bob", ids["Bob"])
    w.say("Liam: Plain. He said swyx: no.\nswyx: another speaker's line\n", "Liam", ids["Liam"])
    w.say("Narrator: no speaker id.\n", "Narrator", None)
    w.say("He quoted Yushan: and left\n", "Yushan", ids["Yushan"])


BODY = (
    "Swyx: Hello there.\n"
    "Yushan Li: Hi. Yushan: said mid-line\n"
    "Tatiana: Ok.\nTatiana: Again.\n"
    "Dr. Carla Mitchell: Well.\n"
    "Yushan: Respelled.\n"
    "Bob: Undecided.\n"
    "Liam: Plain. He said swyx: no.\nswyx: another speaker's line\n"
    "Narrator: no speaker id.\n"
    "Yushan Li: He quoted Yushan: and left\n"
)


def test_shown_speakers_is_the_decided_display_of_the_canonical_and_nothing_else(
    conn: Connection,  # noqa: F811
) -> None:
    w, ids = _world(conn)
    got = intents.shown_speakers(conn, ids.values())
    assert got[ids["swyx"]] == got[ids["swyx-alias"]] == "Swyx"
    assert got[ids["Yushan"]] == "Yushan Li"
    assert got[ids["Tatiana Teixeira"]] == "Tatiana"
    assert got[ids["Dr Carla Mitchell"]] == "Dr. Carla Mitchell"
    assert got[ids["Yu Shan"]] == "Yushan"
    assert ids["Bob"] not in got and ids["Liam"] not in got
    assert intents.shown_speakers(conn, []) == {}
    conn.rollback()


def test_the_four_labels_of_0083_show_their_ledger_display_in_the_body(
    conn: Connection,  # noqa: F811
) -> None:
    w, ids = _world(conn)
    _fill(w, ids)
    body = shown_body(conn, w.item, w.document)
    assert body == BODY
    for label, display in FOUR:
        assert f"\n{display}:" in "\n" + body
    conn.rollback()


def test_respelled_stored_text_an_undecided_display_and_no_speaker_id_keep_what_is_stored(
    conn: Connection,  # noqa: F811
) -> None:
    w, ids = _world(conn)
    _fill(w, ids)
    body = shown_body(conn, w.item, w.document)
    assert "Yushan: Respelled.\n" in body and "Yu Shan:" not in body
    assert "Bob: Undecided.\n" in body
    assert "Narrator: no speaker id.\n" in body
    conn.rollback()


def test_only_a_segments_own_label_at_a_line_start_is_rewritten(
    conn: Connection,  # noqa: F811
) -> None:
    w, ids = _world(conn)
    _fill(w, ids)
    body = shown_body(conn, w.item, w.document)
    assert "Yushan Li: Hi. Yushan: said mid-line\n" in body
    assert "He said swyx: no.\nswyx: another speaker's line\n" in body
    assert "He quoted Yushan: and left\n" in body
    assert show_turn_label("a Yushan: b", "Yushan", "Z") == "a Yushan: b"
    assert show_turn_label("x\nYushan: b", "Yushan", "Z", at_line_start=False) == "x\nZ: b"
    assert show_turn_label("Yushan: b", "Yushan", "Z", at_line_start=False) == "Yushan: b"
    conn.rollback()


def test_the_served_entries_carry_the_shown_speaker_in_speaker_label(
    conn: Connection,  # noqa: F811
) -> None:
    w, ids = _world(conn)
    _fill(w, ids)
    entries = raw_segments(conn, w.item, "raw")
    assert entries is not None
    assert [e["speaker_label"] for e in entries] == [
        "Swyx",
        "Yushan Li",
        "Tatiana",
        "Dr. Carla Mitchell",
        "Yushan",
        "Bob",
        "Liam",
        "Narrator",
        "Yushan Li",
    ]
    # The text still loses its turn's stored label.
    assert entries[0]["text"] == "Hello there."
    # The stored label rides along only where it differs from the one shown.
    assert [e.get("label_in_text") for e in entries] == [
        "swyx",
        "Yushan",
        "Tatiana Teixeira",
        "Dr Carla Mitchell",
        "Yu Shan",
        None,
        None,
        None,
        "Yushan",
    ]
    assert entries[2]["text"].startswith("Ok.")
    conn.rollback()


def _chunk(
    w: _World, natural_id: str, span: tuple[int, int, int, int], speakers: list[int]
) -> None:
    w.conn.execute(
        insert(search_chunks).values(
            natural_id=natural_id,
            item_id=w.item,
            document_id=w.document,
            start_seq=span[0],
            start_offset=span[1],
            end_seq=span[2],
            end_offset=span[3],
            speakers=speakers,
        )
    )


def test_a_search_hit_shows_the_same_name_in_its_text_and_its_speakers(
    conn: Connection,  # noqa: F811
) -> None:
    w, ids = _world(conn)
    _fill(w, ids)
    _chunk(w, "chunk:s__1:0", (0, 0, 3, 24), [ids["swyx-alias"], ids["Tatiana Teixeira"]])
    # Starts inside the segment, after its label: nothing there to rewrite.
    _chunk(w, "chunk:s__1:1", (1, 8, 1, 33), [ids["Yushan"]])
    # Starts at a segment's start, the next segment before its end.
    _chunk(w, "chunk:s__1:2", (4, 0, 5, 9), [ids["Yu Shan"], ids["Bob"]])
    found = {
        r["natural_id"]: r
        for r in intents.chunks_by_natural_ids(
            conn, ["chunk:s__1:0", "chunk:s__1:1", "chunk:s__1:2"]
        )
    }
    assert found["chunk:s__1:0"]["text"] == (
        "Swyx: Hello there.\nYushan Li: Hi. Yushan: said mid-line\n"
        "Tatiana: Ok.\nTatiana: Again.\nDr. Carla Mitchell: Well."
    )
    assert found["chunk:s__1:0"]["speaker_names"] == {
        "person:swyx": "Swyx",
        "person:tatiana": "Tatiana",
    }
    assert found["chunk:s__1:1"]["text"] == "Hi. Yushan: said mid-line"
    assert found["chunk:s__1:2"]["text"] == "Yushan: Respelled.\nBob: Unde"
    assert found["chunk:s__1:2"]["speaker_names"] == {
        "person:yu-shan": "Yushan",
        "person:bob": "bob",
    }
    assert "pieces" not in found["chunk:s__1:0"] and "displays" not in found["chunk:s__1:0"]
    conn.rollback()


def test_every_reader_shows_the_same_name_for_the_same_segment(
    conn: Connection,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w, ids = _world(conn)
    w.say("Tatiana Teixeira: Ok.\n", "Tatiana Teixeira", ids["Tatiana Teixeira"])
    _chunk(w, "chunk:s__1:0", (0, 0, 0, 22), [ids["Tatiana Teixeira"]])
    conn.execute(
        update(content_items).where(content_items.c.item_id == w.item).values(withheld=False)
    )
    shown = "Tatiana"

    assert shown_body(conn, w.item, w.document) == "Tatiana: Ok.\n"
    entries = raw_segments(conn, w.item, "raw")
    assert entries is not None and entries[0]["speaker_label"] == shown

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", lambda _engine: contextlib.nullcontext(conn))
    monkeypatch.setattr(rtf, "_item_id", lambda _root, _relpath, **_k: w.item)
    from pathlib import Path

    run = "feeds/rss_x_1/run_1"
    text_file = rtf.rows_text_file(
        Path("/r"), f"{run}/transcripts/0001 - E.txt", viewer=Viewer.ADMIN
    )
    # The viewer's fetch is the stored body: quote highlights are measured on its offsets.
    assert text_file == ("Tatiana Teixeira: Ok.\n", "text/plain; charset=utf-8")
    plain_tab = rtf.rows_text_file(
        Path("/r"), f"{run}/transcripts/0001 - E.txt", viewer=Viewer.ADMIN, shown=True
    )
    assert plain_tab == ("Tatiana: Ok.\n", "text/plain; charset=utf-8")
    seg_file = rtf.rows_text_file(
        Path("/r"), f"{run}/transcripts/0001 - E.segments.json", viewer=Viewer.ADMIN
    )
    assert seg_file is not None
    served = json.loads(seg_file[0])[0]
    assert served["speaker_label"] == shown and served["label_in_text"] == "Tatiana Teixeira"

    hit = {"doc_id": "chunk:s__1:0", "text": "index text", "metadata": {"doc_type": "transcript"}}
    out = corpus_search._hydrate_transcript_hits(
        [hit], lambda keys: intents.chunks_by_natural_ids(conn, keys), viewer=Viewer.ADMIN
    )
    assert out[0]["text"] == "Tatiana: Ok.\n"
    assert out[0]["metadata"]["speakers"] == ["person:tatiana"]
    assert out[0]["metadata"]["speaker_names"] == {"person:tatiana": shown}
    conn.rollback()
