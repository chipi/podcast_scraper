"""A podcast transcript's word timings and an ad-free transcript's ad map, imported beside its
documents (s-modules, corpus_0023).

The documents import keeps a segment's text and times; the words inside a ``.segments.json``
entry and the ad map beside an ad-free base are stored evidence that diarization and the ad-cut
migrations read. Each is one row per document, written in the caller's transaction, and left as
it is when an equal row is already there.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from sqlalchemy import and_, insert, select
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_documents import (
    DocumentRefused,
    ImportedDocument,
    read_segments,
    TranscriptFile,
)
from podcast_scraper.db.schema import item_sidecars, podcast_ad_maps, podcast_word_timings
from podcast_scraper.document_cut import seconds_to_ms

RAW = "raw"
ADFREE = "adfree"


def _word(entry: Mapping[str, Any]) -> list[Any]:
    return [
        seconds_to_ms(entry.get("start")),
        seconds_to_ms(entry.get("end")),
        entry.get("word"),
        entry.get("probability"),
    ]


def file_words(segments: Optional[Sequence[Any]]) -> Optional[list[list[list[Any]]]]:
    """One list of words per entry of a ``.segments.json``, in file order; ``None`` when no entry
    carries words."""
    if not segments:
        return None
    out: list[list[list[Any]]] = []
    for segment in segments:
        words = segment.get("words") if isinstance(segment, Mapping) else None
        out.append([_word(w) for w in words or [] if isinstance(w, Mapping)])
    return out if any(out) else None


def ad_map_path(adfree_body: Path) -> Path:
    """``<base>.adfree.admap.json`` beside ``<base>.adfree.txt``."""
    return adfree_body.with_name(adfree_body.name[: -len(".txt")] + ".admap.json")


def _put(conn: Connection, table: Any, column: str, key: Mapping[str, int], value: Any) -> bool:
    stored = conn.execute(
        select(table.c[column]).where(
            and_(table.c.item_id == key["item_id"], table.c.document_id == key["document_id"])
        )
    ).first()
    if stored is None:
        conn.execute(insert(table).values(**key, **{column: value}))
        return True
    if stored[0] != value:
        raise DocumentRefused(f"document {key['document_id']} already has another {table.name} row")
    return False


#: ``item_sidecars`` kinds read whole from a file beside the raw transcript, by suffix.
TRANSCRIPT_SIDECARS = {
    "asr": ".asr.json",
    "speaker_diagnostics": ".speakers.diagnostics.json",
    "turns": ".turns.json",
    "translation": ".translation.json",
}
TIME_MAPS_FILE = "audio_time_maps.json"


def read_time_maps(corpus_root: Path) -> dict[str, Any]:
    """``audio_time_maps.json`` at the corpus root, by episode metadata path; ``{}`` when absent.
    A file that is not a JSON object refuses the whole import: its maps would be lost."""
    path = Path(corpus_root) / TIME_MAPS_FILE
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{TIME_MAPS_FILE}: not JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{TIME_MAPS_FILE}: not an object")
    return doc


def _put_sidecar(conn: Connection, item_id: int, kind: str, body: Any) -> bool:
    stored = conn.execute(
        select(item_sidecars.c.body).where(
            and_(item_sidecars.c.item_id == item_id, item_sidecars.c.kind == kind)
        )
    ).first()
    if stored is None:
        conn.execute(insert(item_sidecars).values(item_id=item_id, kind=kind, body=body))
        return True
    if stored[0] != body:
        raise DocumentRefused(f"item {item_id} already has another {kind} sidecar")
    return False


def _json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise DocumentRefused(f"{path.name}: not JSON: {exc}") from exc


def import_item_sidecars(
    conn: Connection,
    item_id: int,
    transcripts: Path,
    base: str,
    metadata_path: Path,
    time_map: Optional[Any] = None,
) -> int:
    """Write an episode's sidecars as ``item_sidecars`` rows, one per kind, each the file's JSON
    whole: the four of :data:`TRANSCRIPT_SIDECARS` beside ``<transcripts>/<base>.txt``, the
    ``context`` beside its metadata, and its entry of ``audio_time_maps.json``. A missing file
    writes nothing; ``audioref`` waits for its smaller form (closelistening-common#121). Returns
    the rows written. Raises :class:`DocumentRefused` on a file that is not JSON or a row that
    differs from the stored one."""
    found: list[tuple[str, Any]] = []
    for kind, suffix in TRANSCRIPT_SIDECARS.items():
        path = transcripts / f"{base}{suffix}"
        if path.is_file():
            found.append((kind, _json_file(path)))
    context = metadata_path.with_name(metadata_path.name.replace(".metadata.json", ".context.json"))
    if context != metadata_path and context.is_file():
        found.append(("context", _json_file(context)))
    if time_map is not None:
        found.append(("audio_time_map", time_map))
    return sum(_put_sidecar(conn, item_id, kind, body) for kind, body in found)


def import_podcast_modules(
    conn: Connection,
    item_id: int,
    files: Sequence[TranscriptFile],
    written: Sequence[ImportedDocument],
) -> tuple[int, int]:
    """Write the word timings of the raw transcript and the ad map of the ad-free one;
    ``(word timing rows, ad map rows)`` written. ``written`` is ``import_documents``'s result for
    ``files``, in the same order. Raises :class:`DocumentRefused` on a row that differs from one
    already stored, or an ad map that is not JSON."""
    timings = ad_maps = 0
    for file, document in zip(files, written):
        key = {"item_id": item_id, "document_id": document.document_id}
        if file.variant == RAW:
            words = file_words(read_segments(file.segments_path))
            if words is not None and _put(conn, podcast_word_timings, "words", key, words):
                timings += 1
        elif file.variant == ADFREE:
            path = ad_map_path(file.path)
            if not path.is_file():
                continue
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise DocumentRefused(f"{path.name}: not JSON: {exc}") from exc
            if _put(conn, podcast_ad_maps, "body", key, body):
                ad_maps += 1
    return timings, ad_maps
