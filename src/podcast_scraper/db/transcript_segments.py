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
- ``speaker_label``, ``voice_type``, ``speaker_role``: as stored;
- ``speaker``: the entry's diarization voice, ``segments.voice_id`` (``None`` when it named none).

A cut whose entry had an inverted window is stored with no times; it is served as a zero-length
window where the cut before it ends, so its words stay in the transcript and anchor nothing.
A document none of whose cuts came from an entry (no segment list, or rows written before the
cuts carried one) has no segments: ``None``, as a missing ``.segments.json`` is.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from sqlalchemy import and_, select
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_documents import served_document, TRANSCRIPT
from podcast_scraper.db.schema import segments
from podcast_scraper.document_cut import turn_text

_ENTRY_COLUMNS = (
    segments.c.text,
    segments.c.start_ms,
    segments.c.end_ms,
    segments.c.speaker_label,
    segments.c.voice_type,
    segments.c.speaker_role,
    segments.c.source_segment_id,
    segments.c.voice_id,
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
    return _entries_of(rows)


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
        rows = conn.execute(
            select(segments.c.document_id, *_ENTRY_COLUMNS)
            .where(
                segments.c.item_id.in_(sorted({documents[d] for d in chunk})),
                segments.c.document_id.in_(chunk),
            )
            .order_by(segments.c.document_id, segments.c.seq)
        ).all()
        for row in rows:
            by_document.setdefault(row[0], []).append(row[1:])
    return {document_id: _entries_of(by_document.get(document_id, [])) for document_id in documents}


def _entries_of(rows: Sequence[Any]) -> Optional[List[Dict[str, Any]]]:
    entries: List[Dict[str, Any]] = []
    last_end_ms = 0
    for text, start_ms, end_ms, label, voice_type, role, position, voice in rows:
        if position is None:
            continue
        if start_ms is None or end_ms is None:
            start_ms = end_ms = last_end_ms
        last_end_ms = end_ms
        entries.append(
            {
                "id": int(position),
                "position": int(position),
                "start": start_ms / 1000,
                "end": end_ms / 1000,
                "text": turn_text(text, label),
                "speaker_label": label,
                "voice_type": voice_type,
                "speaker_role": role,
                "speaker": voice,
            }
        )
    return entries or None
