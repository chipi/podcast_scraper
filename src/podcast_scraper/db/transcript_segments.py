"""A transcript's segment entries from ``corpus.segments``, in the shape ``.segments.json`` holds.

The served readers (``server.app_episode_search``, Player's routes) map a segment list to the
player's contract with ``segments_view.to_contract_segments``; served from rows they get the same
list from here, so the contract has one builder. One entry per cut that came from an entry
(``source_segment_id``), in ``seq`` order:

- ``id``: the entry's position in its file, so the contract's id is ``seg_`` plus the position
  (database, 2026-11-30, option 1: a file's own ``id`` may differ, and Player re-anchors a saved
  highlight by time and quote, not by id);
- ``start`` / ``end``: seconds, from the stored milliseconds;
- ``text``: :func:`document_cut.turn_text`, the cut without its turn's label;
- ``speaker_label``: the speaker as shown (:func:`podcast_scraper.db.intents.shown_speakers`: the
  decided ledger display of the segment's ``speaker_id``, else the stored label);
  ``label_in_text``: the stored label, present only when it differs, so a reader that shows the
  stored body knows which line-start prefix to write as ``speaker_label``; ``voice_type``,
  ``speaker_role``: as stored;
- ``speaker``: the entry's diarization voice, ``segments.voice_id`` (``None`` when it named none).

A cut whose entry had an inverted window is stored with no times; it is served as a zero-length
window where the cut before it ends, so its words stay in the transcript and anchor nothing.
A document none of whose cuts came from an entry (no segment list, or rows written before the
cuts carried one) has no segments: ``None``, as a missing ``.segments.json`` is.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from sqlalchemy import and_, select, text as sql_text
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.engines import bulk_rows
from podcast_scraper.db.importers.corpus_documents import served_document, TRANSCRIPT
from podcast_scraper.db.intents import shown_speakers
from podcast_scraper.db.schema import CORPUS_SCHEMA, segments
from podcast_scraper.document_cut import show_turns, turn_text

_SEGMENTS = f"{CORPUS_SCHEMA}.segments"

_ENTRY_COLUMNS = (
    segments.c.text,
    segments.c.start_ms,
    segments.c.end_ms,
    segments.c.speaker_label,
    segments.c.voice_type,
    segments.c.speaker_role,
    segments.c.source_segment_id,
    segments.c.voice_id,
    segments.c.speaker_id,
)


#: Documents per statement of :func:`raw_segments_of_documents`, which binds a document and its
#: item each: Postgres binds at most 65,535 parameters in one, and the walk corpus's 4,721 items
#: and 12,932 segment documents put the limit at about 3.7 times its size (2026-12-13).
_DOCUMENTS_CHUNK = 10_000


def raw_segments(conn: Connection, item_id: int, variant: str) -> Optional[List[Dict[str, Any]]]:
    """The segment entries of the item's served ``variant`` transcript, or ``None``."""
    served = served_document(conn, item_id, TRANSCRIPT, variant)
    if served is None:
        return None
    rows = conn.execute(
        select(*_ENTRY_COLUMNS)
        .where(and_(segments.c.item_id == item_id, segments.c.document_id == served[0]))
        .order_by(segments.c.seq)
    ).all()
    return _entries_of(rows, _shown(conn, rows))


def raw_segments_of_documents(
    conn: Connection, documents: Mapping[int, int]
) -> Dict[int, Optional[List[Dict[str, Any]]]]:
    """:func:`raw_segments` of many documents (``document_id`` to its ``item_id``), each the
    served document of its variant, one statement per :data:`_DOCUMENTS_CHUNK` documents: per
    document id, its entries or ``None``."""
    ids = sorted(documents)
    by_document: Dict[int, List[Any]] = {}
    for start in range(0, len(ids), _DOCUMENTS_CHUNK):
        chunk = ids[start : start + _DOCUMENTS_CHUNK]
        # In FETCHes (``bulk_rows``): a subject reel's episodes' segments, read by a GIL-starved API
        # as one statement, hit the 5 s statement_timeout (the load gate's reel-topics 500,
        # 2026-12-23).
        rows = bulk_rows(
            conn,
            select(segments.c.document_id, *_ENTRY_COLUMNS)
            .where(
                segments.c.item_id.in_(sorted({documents[d] for d in chunk})),
                segments.c.document_id.in_(chunk),
            )
            .order_by(segments.c.document_id, segments.c.seq),
        )
        for row in rows:
            by_document.setdefault(row[0], []).append(row[1:])
    shown = _shown(conn, [row for rows in by_document.values() for row in rows])
    return {
        document_id: _entries_of(by_document.get(document_id, []), shown)
        for document_id in documents
    }


#: Rows read before a window's first, newest first, for the last voiced entry before it.
WINDOW_LOOKBACK = 8

#: Windows per statement of :func:`entries_in_windows`: five binds each, under Postgres' 65,535.
_WINDOWS_CHUNK = 10_000


class Window(NamedTuple):
    """A stretch of one document's segments, in milliseconds."""

    item_id: int
    document_id: int
    lo: int
    hi: int


class WindowEntries(NamedTuple):
    """A window's entries in ``seq`` order with their ``seq`` (``seqs``), and up to
    :data:`WINDOW_LOOKBACK` entries before it, also in ``seq`` order (empty unless asked)."""

    before: List[Dict[str, Any]]
    entries: List[Dict[str, Any]]
    seqs: List[int]


def documents_with_entries(conn: Connection, documents: Mapping[int, int]) -> set[int]:
    """Of ``documents`` (``document_id`` to its ``item_id``), those :func:`raw_segments` gives
    entries for (a cut that came from an entry), one row looked up each."""
    found: set[int] = set()
    ids = sorted(documents)
    for at in range(0, len(ids), _WINDOWS_CHUNK):
        chunk = ids[at : at + _WINDOWS_CHUNK]
        binds: Dict[str, int] = {}
        rows_sql = []
        for k, doc in enumerate(chunk):
            binds.update({f"i{k}": documents[doc], f"d{k}": doc})
            rows_sql.append(f"(CAST(:i{k} AS bigint), CAST(:d{k} AS bigint))")
        # Only constants and bind names are formatted into the SQL; every value is bound.
        statement = sql_text(f"""WITH d(item_id, document_id) AS (VALUES {", ".join(rows_sql)})
            SELECT d.document_id FROM d WHERE EXISTS (SELECT 1 FROM {_SEGMENTS} s
                WHERE s.item_id = d.item_id AND s.document_id = d.document_id
                AND s.source_segment_id IS NOT NULL)""")  # nosec B608
        found.update(int(row[0]) for row in conn.execute(statement, binds))
    return found


def entries_in_windows(
    conn: Connection, windows: Sequence[Window], *, by_start: bool = False, before: bool = False
) -> List[WindowEntries]:
    """The entries of each window, as :func:`raw_segments` gives them, in one statement per
    :data:`_WINDOWS_CHUNK` windows: the rows of the document from the first ``seq`` that ends at or
    after ``lo`` (``by_start``: that starts at or after it) to the last that starts at or before
    ``hi``, so a cut stored with no times between them is kept, as the whole list keeps it.
    ``before``: also the :data:`WINDOW_LOOKBACK` rows before the window's first. ``item_id`` is
    in each lookup, so each reads one partition (batch 5 row 4: no index on ``start_ms``)."""
    cols = ", ".join(f"s.{c.name}" for c in _ENTRY_COLUMNS)
    first = "s.start_ms >= w.lo" if by_start else "s.end_ms >= w.lo"
    # Only constants and bind names are formatted into the SQL; every value is bound.
    lookback = (
        f"""UNION ALL (SELECT 1 AS part, s.seq, {cols} FROM {_SEGMENTS} s
            WHERE s.item_id = w.item_id AND s.document_id = w.document_id AND s.seq < f.a
            ORDER BY s.seq DESC LIMIT {WINDOW_LOOKBACK})"""  # nosec B608
        if before
        else ""
    )
    grouped: Dict[int, Tuple[List[Any], List[Any]]] = {}
    for at in range(0, len(windows), _WINDOWS_CHUNK):
        chunk = windows[at : at + _WINDOWS_CHUNK]
        binds: Dict[str, int] = {}
        rows_sql = []
        for k, w in enumerate(chunk):
            n = at + k
            binds.update({f"n{k}": n, f"i{k}": w.item_id, f"d{k}": w.document_id})
            binds.update({f"l{k}": w.lo, f"h{k}": w.hi})
            rows_sql.append(
                f"(CAST(:n{k} AS int), CAST(:i{k} AS bigint), CAST(:d{k} AS bigint), "
                f"CAST(:l{k} AS int), CAST(:h{k} AS int))"
            )
        # Only constants and bind names are formatted into the SQL; every value is bound. OFFSET 0
        # fences the window's rows: with no lookback beside them the planner pulls them into the
        # join and filters every segment of the document against each window's bounds (146 s for
        # 1,840 windows on a prod-sized copy, against 0.23 s read per window).
        statement = sql_text(
            f"""WITH w(n, item_id, document_id, lo, hi) AS (VALUES {", ".join(rows_sql)})
            SELECT w.n, r.* FROM w
            CROSS JOIN LATERAL (SELECT min(s.seq) AS a FROM {_SEGMENTS} s
                WHERE s.item_id = w.item_id AND s.document_id = w.document_id AND {first}) f
            CROSS JOIN LATERAL (SELECT max(s.seq) AS b FROM {_SEGMENTS} s
                WHERE s.item_id = w.item_id AND s.document_id = w.document_id
                AND s.start_ms <= w.hi) l
            CROSS JOIN LATERAL (
                (SELECT 0 AS part, s.seq, {cols} FROM {_SEGMENTS} s
                WHERE s.item_id = w.item_id AND s.document_id = w.document_id
                AND s.seq BETWEEN f.a AND l.b OFFSET 0)
                {lookback}
            ) r
            ORDER BY w.n, r.part, r.seq"""  # nosec B608
        )
        for row in conn.execute(statement, binds):
            inside, ahead = grouped.setdefault(int(row[0]), ([], []))
            (inside if row[1] == 0 else ahead).append(tuple(row[2:]))
    shown = _shown(conn, [r[1:] for pair in grouped.values() for rows in pair for r in rows])
    out = []
    for n in range(len(windows)):
        inside, ahead = grouped.get(n, ([], []))
        kept = [r for r in inside if r[7] is not None]  # source_segment_id, as _entries_of skips
        out.append(
            WindowEntries(
                _entries_of([r[1:] for r in ahead], shown) or [],
                _entries_of([r[1:] for r in inside], shown) or [],
                [int(r[0]) for r in kept],
            )
        )
    return out


def _entries_of(rows: Sequence[Any], shown: Mapping[int, str]) -> Optional[List[Dict[str, Any]]]:
    entries: List[Dict[str, Any]] = []
    last_end_ms = 0
    for text, start_ms, end_ms, label, voice_type, role, position, voice, speaker_id in rows:
        if position is None:
            continue
        if start_ms is None or end_ms is None:
            start_ms = end_ms = last_end_ms
        last_end_ms = end_ms
        shown_label = shown.get(speaker_id, label)
        entry: Dict[str, Any] = {
            "id": int(position),
            "position": int(position),
            "start": start_ms / 1000,
            "end": end_ms / 1000,
            "text": turn_text(text, label),
            "speaker_label": shown_label,
            "voice_type": voice_type,
            "speaker_role": role,
            "speaker": voice,
        }
        if shown_label != label:
            entry["label_in_text"] = label
        entries.append(entry)
    return entries or None


def _shown(conn: Connection, rows: Sequence[Any]) -> Dict[int, str]:
    """The decided display of each entry's speaker (``speaker_id`` is the row's last column)."""
    ids = sorted({row[-1] for row in rows if row[-1] is not None})
    shown: Dict[int, str] = {}
    for start in range(0, len(ids), intents.MAX_KEYS):
        shown.update(shown_speakers(conn, ids[start : start + intents.MAX_KEYS]))
    return shown


def shown_body(conn: Connection, item_id: int, document_id: int) -> str:
    """The document's segments joined in ``seq`` order, as :func:`joined_body` joins them, with
    each line-start ``<stored label>:`` of a segment written as its speaker is shown, and a turn
    prefix where a segment's speaker is not the name last printed (:func:`show_turns`). For a
    reader that uses no offsets (the plain tab); the stored body, whose offsets quote highlights
    are measured on and which the writers check a document against, is :func:`joined_body`."""
    rows = conn.execute(
        select(segments.c.text, segments.c.speaker_label, segments.c.speaker_id)
        .where(and_(segments.c.item_id == item_id, segments.c.document_id == document_id))
        .order_by(segments.c.seq)
    ).all()
    shown = _shown(conn, rows)
    return "".join(show_turns([(text, label, shown.get(sid)) for text, label, sid in rows]))
