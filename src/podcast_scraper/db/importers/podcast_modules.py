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
from typing import Any, Mapping, Optional, Protocol, Sequence

from sqlalchemy import and_, bindparam, delete, insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DataError

from podcast_scraper.builders.bridge_artifact_paths import bridge_json_path_adjacent_to_metadata
from podcast_scraper.db.importers.corpus_documents import (
    DocumentRefused,
    read_segments,
    TranscriptFile,
)
from podcast_scraper.db.schema import item_sidecars, podcast_ad_maps, podcast_word_timings
from podcast_scraper.document_cut import seconds_to_ms


class HasDocumentId(Protocol):
    """A document written for a file: ``ImportedDocument`` or ``corpus_writer.SyncedDocument``."""

    @property
    def document_id(self) -> int: ...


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


class NotStorable(DocumentRefused):
    """A value JSONB cannot hold (NaN, Infinity, ``\\u0000``, a lone surrogate)."""


def _store(
    conn: Connection, table: Any, column: str, key: Mapping[str, Any], value: Any, what: str
) -> bool:
    """Insert ``value`` as ``key``'s row; ``False`` when the stored row holds an equal value, as
    Postgres compares JSONB (a float it returns as an integer is not a change). Raises
    :class:`DocumentRefused` on a row that differs or a value JSONB cannot hold (NaN, Infinity,
    ``\\u0000``, a lone surrogate), so the caller's savepoint refuses only this item."""
    where = and_(*(table.c[k] == v for k, v in key.items()))
    try:
        # A typed bind: a bare None would compile to IS NULL, which a stored JSON null is not.
        probe = table.c[column] == bindparam(None, value, type_=table.c[column].type)
        same = conn.execute(select(probe).where(where)).first()
        if same is None:
            conn.execute(insert(table).values(**key, **{column: value}))
            return True
    except DataError as exc:
        raise NotStorable(f"{what}: JSONB cannot hold it: {exc.orig}") from exc
    if not same[0]:
        raise DocumentRefused(f"{what} already has another value")
    return False


def _upsert(
    conn: Connection, table: Any, column: str, key: Mapping[str, Any], value: Any, what: str
) -> bool:
    """Write ``value`` as ``key``'s row, replacing a different stored one; ``False`` when the
    stored row is equal. The nightly's write: a rerun's file is the newer evidence."""
    stmt = pg_insert(table).values(**key, **{column: value})
    try:
        changed = conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[table.c[k] for k in key],
                set_={column: stmt.excluded[column]},
                where=table.c[column].is_distinct_from(stmt.excluded[column]),
            ).returning(table.c[next(iter(key))])
        ).first()
    except DataError as exc:
        raise NotStorable(f"{what}: JSONB cannot hold it: {exc.orig}") from exc
    return changed is not None


def _put(
    conn: Connection,
    table: Any,
    column: str,
    key: Mapping[str, int],
    value: Any,
    replace: bool = False,
) -> bool:
    what = f"document {key['document_id']}'s {table.name} row"
    if replace:
        return _upsert(conn, table, column, key, value, what)
    return _store(conn, table, column, key, value, what)


#: ``item_sidecars`` kinds read whole from a file beside the raw transcript, by suffix.
TRANSCRIPT_SIDECARS = {
    "asr": ".asr.json",
    "speaker_diagnostics": ".speakers.diagnostics.json",
    "turns": ".turns.json",
    "translation": ".translation.json",
}
TIME_MAPS_FILE = "audio_time_maps.json"


def read_translation(transcripts: Path, base: str) -> Optional[dict[str, Any]]:
    """The episode's ``.translation.json`` beside ``<transcripts>/<base>.txt``, for its English
    title and description on the item row (#2776); None when absent or not a JSON object, as the
    sidecar import skips it then."""
    path = transcripts / f"{base}{TRANSCRIPT_SIDECARS['translation']}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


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


def write_time_maps(conn: Connection, maps: Mapping[int, Any], *, replace: bool = False) -> int:
    """Write each item's time map (an entry as ``audio_time_maps.json`` holds it) as its
    ``audio_time_map`` sidecar, in ``conn``'s transaction, and return how many changed. With
    ``replace``, ``maps`` is the whole set, as ``build-maps`` rewrites the maps file: the map of
    every item not in it is deleted too, and counted, so an episode whose ads stopped drifting is
    no longer shifted. When anything changed, the corpus revision moves once, which moves the
    catalog token the app's maps cache keys on (``app_audio_drift.time_maps``): the map is served
    without the maps file."""
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    changed = sum(
        _put_sidecar(conn, item_id, "audio_time_map", body, replace=True)
        for item_id, body in sorted(maps.items())
    )
    if replace:
        changed += conn.execute(
            delete(item_sidecars).where(
                item_sidecars.c.kind == "audio_time_map",
                item_sidecars.c.item_id.not_in(sorted(maps)),
            )
        ).rowcount
    if changed:
        bump_corpus_revision(conn)
    return changed


def _put_sidecar(
    conn: Connection, item_id: int, kind: str, body: Any, replace: bool = False
) -> bool:
    if replace:
        key = {"item_id": item_id, "kind": kind}
        return _upsert(conn, item_sidecars, "body", key, body, f"item {item_id}'s {kind} sidecar")
    from podcast_scraper.db.sidecars import put_sidecar

    return put_sidecar(conn, item_id, kind, body, replace=False)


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
    *,
    replace: bool = False,
) -> tuple[int, list[str]]:
    """Write an episode's sidecars as ``item_sidecars`` rows, one per kind, each the file's JSON
    whole: the four of :data:`TRANSCRIPT_SIDECARS` beside ``<transcripts>/<base>.txt``, the
    ``context`` beside its metadata, and its entry of ``audio_time_maps.json``. A missing file
    writes nothing; ``audioref`` waits for its smaller form (Common's #121). Returns the rows
    written and the sidecars skipped, with why: one that is not JSON or holds a value JSONB
    cannot is skipped in its own savepoint and the episode kept, as the files serve it with that
    sidecar's surface empty. Raises :class:`DocumentRefused` on a row that differs from the
    stored one, unless ``replace`` (the nightly sync, ``db.corpus_writer``) replaces it."""
    found: list[tuple[str, Path]] = [
        (kind, transcripts / f"{base}{suffix}") for kind, suffix in TRANSCRIPT_SIDECARS.items()
    ]
    context = metadata_path.with_name(metadata_path.name.replace(".metadata.json", ".context.json"))
    if context != metadata_path:
        found.append(("context", context))
    extra = [] if time_map is None else [("audio_time_map", time_map)]
    return _store_sidecars(conn, item_id, found, extra, replace)


def import_bridge_sidecar(
    conn: Connection, item_id: int, metadata_path: Path, *, replace: bool = False
) -> tuple[int, list[str]]:
    """Write an item's ``*.bridge.json`` beside its metadata, an episode's or a news item's, as its
    ``bridge`` sidecar, as :func:`import_item_sidecars` writes the others: nothing when there is
    none, a skip in its own savepoint when it is not storable, :class:`DocumentRefused` on a
    differing stored row unless ``replace``."""
    path = Path(bridge_json_path_adjacent_to_metadata(str(metadata_path)))
    return _store_sidecars(conn, item_id, [("bridge", path)], [], replace)


def _store_sidecars(
    conn: Connection,
    item_id: int,
    found: Sequence[tuple[str, Path]],
    extra: Sequence[tuple[str, Any]],
    replace: bool,
) -> tuple[int, list[str]]:
    bodies: list[tuple[str, Any]] = []
    skipped: list[str] = []
    for kind, path in found:
        if not path.is_file():
            continue
        try:
            bodies.append((kind, _json_file(path)))
        except DocumentRefused as exc:
            skipped.append(f"{kind} sidecar: {exc}")
    bodies.extend(extra)
    written = 0
    for kind, body in bodies:
        savepoint = conn.begin_nested()
        try:
            written += _put_sidecar(conn, item_id, kind, body, replace)
        except NotStorable as exc:
            savepoint.rollback()
            skipped.append(f"{kind} sidecar: {exc}")
            continue
        except BaseException:
            savepoint.rollback()
            raise
        savepoint.commit()
    return written, skipped


def import_podcast_modules(
    conn: Connection,
    item_id: int,
    files: Sequence[TranscriptFile],
    written: Sequence[HasDocumentId],
    *,
    replace: bool = False,
) -> tuple[int, int]:
    """Write the word timings of the raw transcript and the ad map of the ad-free one;
    ``(word timing rows, ad map rows)`` written. ``written`` is the documents written for
    ``files``, in the same order (``import_documents``'s or ``corpus_writer.sync_documents``').
    Raises :class:`DocumentRefused` on a row that differs from one already stored, unless
    ``replace`` (the nightly sync) replaces it, or on an ad map that is not JSON."""
    timings = ad_maps = 0
    for file, document in zip(files, written):
        key = {"item_id": item_id, "document_id": document.document_id}
        if file.variant == RAW:
            words = file_words(read_segments(file.segments_path))
            if words is not None and _put(conn, podcast_word_timings, "words", key, words, replace):
                timings += 1
        elif file.variant == ADFREE:
            path = ad_map_path(file.path)
            if not path.is_file():
                continue
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise DocumentRefused(f"{path.name}: not JSON: {exc}") from exc
            if _put(conn, podcast_ad_maps, "body", key, body, replace):
                ad_maps += 1
    return timings, ad_maps
