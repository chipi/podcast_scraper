"""An item's transcript or article files as ``documents`` and ``segments`` rows (CRFC-005 §3.5).

The variant of each file is :func:`file_variant`'s: ``kg.as_v3.document_variant``'s, the rule the
pipeline writes by, with a never-translated item's body ``raw``. A
file's body becomes its document's segments through ``document_cut.cut_body`` (with the file's own
``.segments.json`` when it has one, else one cut per line), so the segments joined in ``seq``
order are the file byte for byte; :func:`import_documents` asserts that per document after it
writes.

What is refused, never guessed (the item is listed and nothing of it is written):

- ``<base>.cleaned.adfree.txt``: a stacked variant (none on snapshot-prod-20261124);
- ``<base>.<lang>.txt`` without a ``<base>.translation.json`` that records the swap
  (``ledger_records_swap``): a source text nothing says was translated;
- an ``en`` document (a translated item's ``<base>.txt``) with no ``<base>.<lang>.txt`` beside
  it: the translation says the source moved there, and it is not there;
- an ``en`` document with no ``.segments.json`` while its ``<base>.<lang>.txt`` has one: a swap
  that stopped between its renames;
- a body that does not cut (a ``.segments.json`` that is not JSON, or cuts that do not join back);
- two files with one variant;
- an existing document of the same (item, kind, variant) whose newest version has another body:
  a new version is the writer's (``db.corpus_writer``), not the importer's.

Version 1 is written with ``change_kind`` ``created``, as the writer writes it.

``<base>.anon.txt`` is skipped: it is a derived copy, not a document.
"""

from __future__ import annotations

import collections
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Collection, Optional, Sequence

from sqlalchemy import and_, func, insert, select
from sqlalchemy.engine import Connection

# ARTICLE and TRANSCRIPT are read from here by the importers and the writer.
from podcast_scraper.content_types import (  # noqa: F401
    ARTICLE,
    ContentType,
    registry,
    TRANSCRIPT,
    WRITTEN,
)
from podcast_scraper.db.graph import not_superseded
from podcast_scraper.db.schema import (
    content_items,
    corpus_migrations,
    documents,
    documents_retired,
    segments,
)
from podcast_scraper.document_cut import Cut, cut_body, DocumentCutError, paragraph_cuts
from podcast_scraper.kg.as_v3 import document_variant
from podcast_scraper.languages import TARGET_LANGUAGE
from podcast_scraper.translation.artifacts import ledger_records_swap

CREATED = "created"

_SEGMENTS_BATCH = 1000


class DocumentRefused(ValueError):
    """The item's transcript files cannot be imported as they are; nothing of it is written."""


def declared_type(conn: Connection, item_id: int, kind: Optional[str] = None) -> ContentType:
    """The item's registered content type, which declares ``kind`` when one is given: the corpus
    holds only the documents a type declares (#2830; the rows no longer restrict the kind,
    corpus_0039). Refuses an item of a type nothing registers, and an undeclared kind."""
    name = conn.execute(
        select(content_items.c.content_type).where(content_items.c.item_id == item_id)
    ).scalar_one()
    ctype = registry()[0].get(name)
    if ctype is None:
        raise DocumentRefused(f"content type {name!r} is not registered")
    if kind is not None and kind not in ctype.document_kinds:
        raise DocumentRefused(
            f"content type {name!r} declares no {kind!r} documents "
            f"(ContentType.document_kinds: {list(ctype.document_kinds)})"
        )
    return ctype


def cut_document(ctype: ContentType, body: str, file: "TranscriptFile") -> list[Cut]:
    """``body``'s cuts by its type's text shape: a written text's paragraphs, or a timed text's
    segments from its ``.segments.json``."""
    if ctype.text_shape == WRITTEN:
        return paragraph_cuts(body)
    return cut_body(body, read_segments(file.segments_path))


@dataclass(frozen=True)
class TranscriptFile:
    """One transcript file of an item, its variant, and its `.segments.json` when it has one."""

    path: Path
    variant: str
    segments_path: Optional[Path]


@dataclass(frozen=True)
class ImportedDocument:
    """A written (or already present) document, its segment count and, when written, how many of
    its segments absorbed entries without a cut of their own (``absorbed``) and how many entries
    they absorbed (``absorbed_entries``)."""

    document_id: int
    variant: str
    segments: int
    inserted: bool
    absorbed: int = 0
    absorbed_entries: int = 0


def _lang_files(transcripts_dir: Path, base: str) -> list[tuple[str, Path]]:
    pattern = re.compile(re.escape(base) + r"\.([a-z]{2,3})\.txt")
    found = []
    for path in sorted(transcripts_dir.iterdir()):
        match = pattern.fullmatch(path.name)
        if match:
            found.append((match.group(1), path))
    return found


def _segments_path(body: Path) -> Optional[Path]:
    path = body.with_name(body.name[: -len(".txt")] + ".segments.json")
    return path if path.is_file() else None


def file_variant(path: Path, language: Optional[str] = None) -> str:
    """The variant of the transcript file at ``path``: ``document_variant``'s, except that a
    ``<base>.txt`` is the English render (``en``) only once ``<base>.translation.json`` says a
    translation was made (``ledger_records_swap``: units, not ``skipped``). An item that was never
    translated has one body, in its own language, and it is ``raw`` (database, 2026-11-29), also
    when its ledger holds only its English title and description (#2776)."""
    variant = document_variant(path.name, language)
    if variant == "en" and not ledger_records_swap(
        path.with_name(f"{path.name[: -len('.txt')]}.translation.json")
    ):
        return "raw"
    return variant


#: What a reader of a transcript is for (architecture review D1.3): the text an analysis reads
#: (search chunks, insights, evidence point at it) or the timeline an audio player follows.
ANALYSIS = "analysis"
PLAYBACK = "playback"
READING = "reading"
PURPOSES = (ANALYSIS, PLAYBACK, READING)


def variant_for(
    purpose: str, variants: Collection[str], language: Optional[str] = None
) -> Optional[str]:
    """The variant of an item's served transcript a reader of ``purpose`` takes, among the
    ``variants`` it has (``None``: it has none that purpose can use). The one place the order is
    decided; every reader names a purpose and never a variant.

    - ``analysis``: ``adfree`` (the ad-free text the insights, evidence and chunks are cut from),
      else ``en`` when the item was translated (an ``en`` document of an item whose ``language``
      is not English; for an English or unknown language the swap did not happen), else ``raw``.
    - ``playback``: ``raw``, the original timeline the audio runs on (``segments_view``).
    - ``reading``: what a listener reads beside the audio: ``en`` when the item was translated,
      else ``raw`` (its own language), else ``adfree`` (Player's ``SEGMENT_VARIANTS`` order).
    """
    if purpose == ANALYSIS:
        if "adfree" in variants:
            return "adfree"
        translated = "en" in variants and language not in (None, TARGET_LANGUAGE)
        want = "en" if translated else "raw"
        return want if want in variants else None
    if purpose == PLAYBACK:
        return "raw" if "raw" in variants else None
    if purpose == READING:
        if "en" in variants and language not in (None, TARGET_LANGUAGE):
            return "en"
        return next((v for v in ("raw", "adfree") if v in variants), None)
    raise ValueError(f"purpose {purpose!r} is not one of {PURPOSES}")


def transcript_files(
    transcripts_dir: Path, base: str, language: Optional[str] = None
) -> list[TranscriptFile]:
    """The item's transcript files, each with its variant; raises :class:`DocumentRefused`."""
    if (transcripts_dir / f"{base}.cleaned.adfree.txt").exists():
        raise DocumentRefused(f"{base}: a stacked .cleaned.adfree.txt")
    translated = ledger_records_swap(transcripts_dir / f"{base}.translation.json")
    lang_files = _lang_files(transcripts_dir, base)
    if lang_files and not translated:
        raise DocumentRefused(f"{base}: {lang_files[0][1].name} with no {base}.translation.json")
    paths = [
        transcripts_dir / f"{base}{suffix}" for suffix in (".txt", ".cleaned.txt", ".adfree.txt")
    ]
    candidates = [p for p in paths if p.is_file()] + [p for _, p in lang_files]
    files: list[TranscriptFile] = []
    seen: dict[str, Path] = {}
    for path in candidates:
        variant = file_variant(path, language)
        if variant == "en" and not lang_files:
            raise DocumentRefused(
                f"{base}: {path.name} reads as the English render of a {language} item, but no "
                f"{base}.<lang>.txt holds its source"
            )
        if variant == "en" and not _segments_path(path):
            # The swap is finished only when the render's segments moved in beside it
            # (translation/artifacts.py _swap_in_translation); a crash between its renames
            # leaves the source's segments tagged and the render's missing.
            tagged = [p for _, p in lang_files if _segments_path(p)]
            if tagged:
                raise DocumentRefused(
                    f"{base}: {tagged[0].name} has its segments but {path.name} has none: an "
                    "unfinished translation swap"
                )
        if variant in seen:
            raise DocumentRefused(
                f"{base}: {seen[variant].name} and {path.name} are both variant {variant}"
            )
        seen[variant] = path
        files.append(TranscriptFile(path, variant, _segments_path(path)))
    return files


def read_body(path: Path) -> str:
    """The file's text exactly: no newline translation, so ``\\r\\n`` survives."""
    return path.read_bytes().decode("utf-8")


def read_segments(path: Optional[Path]) -> Optional[Sequence[Any]]:
    """The entries of a ``.segments.json`` (a list, or a mapping's ``segments``), else ``None``."""
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    found = raw.get("segments") if isinstance(raw, dict) else raw
    return found if isinstance(found, list) else None


logger = logging.getLogger(__name__)

#: What an import skipped, as ``corpus_writer.OUTCOMES`` counts a sync's: ``retired_document``
#: is a file whose series ``documents_retired`` holds.
IMPORT_OUTCOMES: collections.Counter[str] = collections.Counter()


def retired_by(conn: Connection, item_id: int, kind: str, variant: str) -> Optional[str]:
    """The natural id of the migration that retired this (item, kind, variant), or ``None``: a
    migration took the series away for good (``documents_retired``, corpus_0038) and no writer
    may write it again. One lookup by the table's primary key per document written; the
    migration's name is read only for a series that is retired."""
    row = conn.execute(
        select(documents_retired.c.migration_id).where(
            documents_retired.c.item_id == item_id,
            documents_retired.c.kind == kind,
            documents_retired.c.variant == variant,
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    name: str = conn.execute(
        select(corpus_migrations.c.natural_id).where(corpus_migrations.c.migration_id == row)
    ).scalar_one()
    return name


def refuse_retired(conn: Connection, item_id: int, kind: str, file: TranscriptFile) -> bool:
    """Whether ``file``'s series is retired; logs it (item, kind, variant, migration) and says so,
    and the caller skips that document only. Never raises: a stale file is not a failed episode."""
    migration = retired_by(conn, item_id, kind, file.variant)
    if migration is None:
        return False
    logger.warning(
        "document retired: item %s %s %s is not written (%s retired it); %s left as it is",
        item_id,
        kind,
        file.variant,
        migration,
        file.path.name,
    )
    return True


def served_document(
    conn: Connection, item_id: int, kind: str, variant: str
) -> Optional[tuple[int, int, Optional[str]]]:
    """``(document_id, version, body_sha256)`` of the item's served ``kind`` / ``variant``: the one
    nothing supersedes, which need not be the highest version (database, 2026-11-29)."""
    row = conn.execute(
        select(documents.c.document_id, documents.c.version, documents.c.body_sha256)
        .where(
            and_(
                documents.c.item_id == item_id,
                documents.c.kind == kind,
                documents.c.variant == variant,
                not_superseded(documents),
            )
        )
        .order_by(documents.c.version.desc())
        .limit(1)
    ).first()
    return (row[0], row[1], row[2]) if row else None


def joined_body(conn: Connection, item_id: int, document_id: int) -> str:
    """The document's segments joined in ``seq`` order."""
    texts = conn.execute(
        select(segments.c.text)
        .where(and_(segments.c.item_id == item_id, segments.c.document_id == document_id))
        .order_by(segments.c.seq)
    ).scalars()
    return "".join(texts)


def import_documents(
    conn: Connection,
    item_id: int,
    files: Sequence[TranscriptFile],
    *,
    kind: str = TRANSCRIPT,
    fetched_at: Optional[datetime] = None,
    body_sha256: Optional[str] = None,
    extraction: Optional[str] = None,
    extractor_version: Optional[str] = None,
) -> list[ImportedDocument]:
    """Write each file as version 1 of its (item, kind, variant) and its segments, then check
    every document joins back to its file. Idempotent: a document already there with the same
    body is left as it is. Runs in the caller's transaction.

    An ``article`` is cut into paragraphs (``paragraph_cuts``), carries ``fetched_at`` and the
    ``extraction`` and ``extractor_version`` its metadata states (null for an item written before
    the metadata recorded them), and its ``raw`` body must hash to the metadata's
    ``body_sha256`` when one is given.
    """
    imported: list[ImportedDocument] = []
    ctype = declared_type(conn, item_id, kind)
    for file in files:
        if refuse_retired(conn, item_id, kind, file):
            IMPORT_OUTCOMES["retired_document"] += 1
            continue
        body = read_body(file.path)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if body_sha256 and file.variant == "raw" and digest != body_sha256:
            raise DocumentRefused(
                f"{file.path.name}: its sha256 is not the metadata's body_sha256 {body_sha256}"
            )
        existing = served_document(conn, item_id, kind, file.variant)
        if existing is not None:
            document_id, _, stored = existing
            if stored != digest:
                raise DocumentRefused(
                    f"{file.path.name}: item {item_id} already has a {file.variant} {kind} "
                    "with another body"
                )
            count = conn.execute(
                select(func.count()).where(
                    and_(segments.c.item_id == item_id, segments.c.document_id == document_id)
                )
            ).scalar_one()
            imported.append(ImportedDocument(document_id, file.variant, count, False))
            continue
        try:
            cuts = cut_document(ctype, body, file)
        except (DocumentCutError, ValueError) as exc:
            raise DocumentRefused(f"{file.path.name}: {exc}") from exc
        document_id = conn.execute(
            insert(documents)
            .values(
                item_id=item_id,
                kind=kind,
                variant=file.variant,
                change_kind=CREATED,
                body_sha256=digest,
                fetched_at=fetched_at,
                extraction=extraction,
                extractor_version=extractor_version,
            )
            .returning(documents.c.document_id)
        ).scalar_one()
        rows = [{"item_id": item_id, "document_id": document_id, **cut.columns()} for cut in cuts]
        for start in range(0, len(rows), _SEGMENTS_BATCH):
            conn.execute(insert(segments), rows[start : start + _SEGMENTS_BATCH])
        if joined_body(conn, item_id, document_id) != body:
            raise DocumentRefused(f"{file.path.name}: the written segments do not join back")
        imported.append(
            ImportedDocument(
                document_id,
                file.variant,
                len(rows),
                True,
                absorbed=sum(1 for cut in cuts if cut.absorbed),
                absorbed_entries=sum(cut.absorbed for cut in cuts),
            )
        )
    return imported
