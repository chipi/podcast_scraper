"""The pipeline's writes to the corpus database: an item's source and item rows, its transcript
documents and their segments, and a podcast episode's KG rows, sidecars, word timings and ad map
(:func:`write_kg`, :func:`write_modules`: what the one-shot import writes for the episode, through
the importer's per-item writers, plan row 22).

CRFC-005 §3.5, tracker row ``w-public``. After a stage writes an episode's files the pipeline syncs
them, one transaction per item on the ``pipeline_rw`` engine
(:func:`~podcast_scraper.db.engines.pipeline_rw_engine`). The files stay the source until the
cut-over; no reader reads these rows before it.

Each sync takes its own job leases (:mod:`podcast_scraper.db.leases`): ``corpus`` shared, then its
source's exclusive, released when the sync ends; the transaction starts with their heartbeat. The
lease lives for one episode, so its TTL never needs a heartbeat between episodes. While a row
migration or ``db migrate`` holds ``corpus`` exclusive, every episode synced in that window is
``lease_refused`` and has no rows until something syncs it again: before the cut-over the
importer's run writes every item from the files, and after it the strict setting fails the item,
which the run's retry path picks up. The importer takes no lease: it runs into an empty database
with the pipeline stopped (the cut-over runbook), so the two never write one source at once.

An episode refused or losing its lease is not left without rows: it is remembered, retried once
when the run ends (:func:`flush_deferred`), written to the run directory's ``DEFERRED_FILE`` if
still refused, and retried from there when a later run starts (:func:`retry_deferred`) until it
syncs. A sync that already landed writes nothing, so a repeated retry is harmless.

The rules, settled with the database session (tracker ``w-public``, ``note_rules_2``):

- The files and their variants are the importer's (``db.importers.corpus_documents``
  ``transcript_files``), read the same way (``read_body``), so a document hashes the same
  whichever side wrote it.
- The source row is found on its natural id, inserted from the item when missing. Each item row
  stores the source columns its own metadata states (``source_attrs``, corpus_0008); after the
  item is written, the source's columns are merged again from every served item's
  ``source_attrs``, newest first (:func:`~podcast_scraper.db.corpus_rows.newest_key`), by the
  merge ``source_row_for`` uses. So the row is the same whatever order items arrive in, and an
  item that stops being served stops deciding it. A source with no served item keeps its columns.
- The item row is upserted on its natural id, every column ``item_row`` decides overwritten.
  ``has_transcript`` is this writer's: whether the item has a transcript document after the sync;
  so are ``has_kg`` (whether it has ``item_nodes`` rows) and ``has_moments`` (:func:`write_flags`).
  ``has_gi`` is the GI writer's (Common's ``artifact_rows`` hook, from the insights it writes);
  the publisher and the artwork are their writers'. An item whose
  stored source differs, or whose slug or ``(source_id, external_item_id)`` is another item's, is
  refused: moving or merging items is a migration.
- A body that equals the served version's (the one nothing supersedes) writes nothing. What a
  different body does is the content type's policy (:data:`DOCUMENT_VERSIONS`, the operator,
  2026-11-29): a podcast's replaces its document in place (the same row, its segments cut again,
  and its search chunks and evidence deleted in the same transaction, since they point into the
  old body). Its insights
  stay, for the GI sync after it to rewrite keeping their ids, so the published insight clusters
  (``cluster_members``, ON DELETE CASCADE) keep them; a news article's is a new version, one above
  the highest, that supersedes the served one, keeping the old version's segments.
  ``change_kind`` is ``created`` on version 1 and the caller's cause on a later one or a replace;
  ``version`` counts both.
- A failure is logged and counted before the cut-over; with ``PODCAST_CORPUS_WRITE_STRICT`` set
  it fails the item.

A podcast item only, in this slice: an article body (``workflow/text_in.py``) syncs in the next.
"""

from __future__ import annotations

import collections
import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import yaml
from sqlalchemy import and_, delete, exists, func, insert, or_, select, Text, update
from sqlalchemy.engine import Connection

from podcast_scraper.builders.bridge_artifact_paths import bridge_json_path_adjacent_to_metadata
from podcast_scraper.content_types import ContentType, item_content_type, PODCAST_EPISODE, WRITTEN
from podcast_scraper.db import audience, audio_fingerprints, leases
from podcast_scraper.db.corpus_flags import item_flags
from podcast_scraper.db.corpus_keys import (
    external_item_id,
    is_news,
    item_natural_id,
    KeyNotDerivable,
    raw_feed_id,
    source_natural_id,
)
from podcast_scraper.db.corpus_rows import (
    _instant,
    item_row,
    KG_SOURCE_ATTRS,
    merge_source_attrs,
    newest_key,
    source_attrs,
    source_row,
    unreadable_times,
    unregistered_source_title,
)
from podcast_scraper.db.importers.corpus_documents import (
    ARTICLE,
    cut_document,
    declared_type,
    DocumentRefused,
    joined_body,
    read_body,
    refuse_retired,
    served_document,
    TRANSCRIPT,
    transcript_files,
    TranscriptFile,
)
from podcast_scraper.db.importers.podcast_modules import read_time_maps, read_translation
from podcast_scraper.db.schema import (
    content_items,
    documents,
    entities,
    evidence,
    insights,
    item_entities,
    item_nodes,
    item_readings,
    item_sidecars,
    person_roles,
    podcast_ad_maps,
    podcast_word_timings,
    processing_stages,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.settings import corpus_served_from_rows, pipeline_is_configured
from podcast_scraper.document_cut import DocumentCutError
from podcast_scraper.languages import episode_language
from podcast_scraper.publishers import load_registry, Registry
from podcast_scraper.server.corpus_catalog import _gi_kg_relpaths_from_metadata
from podcast_scraper.translation.english import show_translation
from podcast_scraper.utils.corpus_walk import corpus_rglob

logger = logging.getLogger(__name__)

ENV_STRICT = "PODCAST_CORPUS_WRITE_STRICT"

CREATED = "created"
RETRANSCRIBED = "retranscribed"
REPUNCTUATED = "repunctuated"
TRANSLATED = "translated"
CORRECTED = "corrected"
#: A news article's later version (CRFC-006 R6); a news ``corrected`` is only for a version a
#: source's notice pattern or the operator marks so, and nothing marks one yet.
UPDATED = "updated"
CHANGE_KINDS = (RETRANSCRIBED, REPUNCTUATED, TRANSLATED, CORRECTED, UPDATED)

#: The change a later version of an episode's transcript records, by the run's ``pipeline_stage``.
#: Every reprocess stage reaches the metadata stage, whose hook syncs the episode, so the stage
#: names its change there: ``translate_only`` re-translates, ``repunctuate_only`` re-transcribes
#: windows to restore punctuation, and the stages that keep the transcription and change the text
#: around it (speaker names: ``relabel_only``, ``rediarize_only``; the cleaned render:
#: ``rederive_only``) correct it. A full run, ``retranscript_only`` and any other stage
#: re-transcribe.
STAGE_CHANGE_KINDS = {
    "translate_only": TRANSLATED,
    "repunctuate_only": REPUNCTUATED,
    "relabel_only": CORRECTED,
    "rediarize_only": CORRECTED,
    "rederive_only": CORRECTED,
}


def change_kind_for(pipeline_stage: Optional[str]) -> str:
    """The ``change_kind`` a sync in a run of ``pipeline_stage`` records: its
    :data:`STAGE_CHANGE_KINDS` entry, else ``retranscribed``."""
    return STAGE_CHANGE_KINDS.get(pipeline_stage or "", RETRANSCRIBED)


#: How each sync ended, by outcome, since the process started; the run's metrics read it.
OUTCOMES: collections.Counter[str] = collections.Counter()
#: Items written with a time column null because the metadata states it unreadably, by column
#: (``corpus_rows.unreadable_times``), since the process started.
UNREADABLE: collections.Counter[str] = collections.Counter()

_SEGMENTS_BATCH = 1000

#: Items written with no ``type_attrs.metadata_relative_path``: the metadata file is in no corpus
#: layout ``corpus_scope.classify_metadata_relpath`` knows, since the process started.
UNPLACED: collections.Counter[str] = collections.Counter()

#: The run directory's record of episodes whose sync is to be tried again, one JSON object a line.
DEFERRED_FILE = "corpus_sync_deferred.jsonl"
#: This process's episodes whose sync is to be tried again (a lease refused or lost, or the write
#: ``failed``): metadata path to (transcript, change_kind, the files its run wrote). ``refused`` is
#: final: the same files would be refused again.
Deferred = Tuple[Optional[str], str, Tuple[str, ...]]
_DEFERRED: dict[str, Deferred] = {}


class SyncFailed(RuntimeError):
    """A sync failed while ``PODCAST_CORPUS_WRITE_STRICT`` is set."""


class RowRefused(RuntimeError):
    """The item's rows contradict the stored ones in a way only a migration may change."""


@dataclass(frozen=True)
class SyncedDocument:
    """One variant after a sync: its newest version, and whether this sync wrote it."""

    variant: str
    document_id: int
    version: int
    segments: int
    written: bool
    #: Written over its own row, the earlier body gone (a type without versions).
    replaced: bool = False


def _strict() -> bool:
    return os.environ.get(ENV_STRICT, "").strip().lower() in ("1", "true", "yes")


#: ``documents.change_kind`` of a withdrawal (``db.news_recheck.withdraw``, CRFC-006 B.1).
WITHDRAW = "withdraw"

#: CHANGE_KINDS are a later version's kinds, a withdrawal is its own, and a series' first version is
#: CREATED. These are the kinds ``documents_change_kind_check`` allows (corpus_0024).
DOCUMENT_CHANGE_KINDS = (CREATED, *CHANGE_KINDS, WITHDRAW)


def is_withdrawn(conn: Connection, natural_id: str) -> bool:
    """Whether the item's newest version of any document series is a withdrawal: the re-check
    withdrew it on the rows, and its files, which still state it served, must not undo that.

    A withdrawal is final: no code path writes a version over a withdraw row (the row sync stops
    here, and a withdrawn item is never re-checked again). Undoing a wrong one is a row migration
    written by hand that adds the next version over the withdraw row (CRFC-006 B.5: a wrong
    version is undone by a new version, never a delete); then this is false and the files sync
    again."""
    newer = documents.alias("newer")
    return bool(
        conn.execute(
            select(
                exists()
                .select_from(
                    documents.join(content_items, content_items.c.item_id == documents.c.item_id)
                )
                .where(
                    content_items.c.natural_id == natural_id,
                    documents.c.change_kind == WITHDRAW,
                    ~exists().where(newer.c.supersedes_id == documents.c.document_id),
                )
            )
        ).scalar()
    )


def item_id_for(conn: Connection, natural_id: str) -> Optional[int]:
    """The ``content_items`` row id of ``natural_id``, or ``None`` when there is no row."""
    found: Optional[int] = conn.execute(
        select(content_items.c.item_id).where(content_items.c.natural_id == natural_id)
    ).scalar_one_or_none()
    return found


def _next_version(conn: Connection, item_id: int, variant: str, kind: str) -> int:
    highest: Optional[int] = conn.execute(
        select(func.max(documents.c.version)).where(
            and_(
                documents.c.item_id == item_id,
                documents.c.kind == kind,
                documents.c.variant == variant,
            )
        )
    ).scalar_one()
    return 1 if highest is None else highest + 1


def ensure_source(
    conn: Connection,
    doc: Mapping[str, Any],
    *,
    registry: Optional[Registry] = None,
    show: Optional[Mapping[str, Any]] = None,
) -> int:
    """The ``source_id`` of item ``doc``'s source, inserting the row from ``doc`` when it is
    missing; :func:`merge_source` decides its columns once the item's row is written. A news
    item's source needs ``registry`` for its title; ``show`` is a podcast's
    ``show.translation.json`` (:func:`corpus_rows.source_row`)."""
    wanted = source_row(doc, registry=registry, show=show)
    stored = (
        conn.execute(
            select(sources.c.source_id, sources.c.content_type, sources.c.raw_feed_id).where(
                sources.c.natural_id == wanted["natural_id"]
            )
        )
        .mappings()
        .first()
    )
    if stored is None:
        if wanted["title"] is None and is_news(doc):
            # Never refuse an item over its source's title: a source the registry does not name
            # starts with its URL's host, kept until a registered name replaces it.
            wanted["title"] = unregistered_source_title(doc)
            logger.warning(
                "source %s: no registered publisher names it; titled %r from its URL. Register "
                "this source (publishers.yaml sources:)",
                wanted["natural_id"],
                wanted["title"],
            )
        if wanted["title"] is None:
            raise RowRefused(f"source {wanted['natural_id']}: the metadata names no source title")
        stated = audience.declared_for(wanted)
        if stated is not None:
            wanted["audience"] = stated
        source_id: int = conn.execute(
            insert(sources).values(**wanted).returning(sources.c.source_id)
        ).scalar_one()
        return source_id
    if stored["content_type"] != wanted["content_type"] or (
        stored["raw_feed_id"] is not None
        and wanted["raw_feed_id"] is not None
        and stored["raw_feed_id"] != wanted["raw_feed_id"]
    ):
        raise RowRefused(f"source {wanted['natural_id']}: its stored type or feed id differs")
    source_id = stored["source_id"]
    return source_id


def publisher_entity_id(conn: Connection, registry: Registry, natural_id: str) -> Optional[int]:
    """The ``entities`` row of the publisher ``registry`` names for the source ``natural_id``
    (a registry id is the org's entity ``natural_id``), for ``sources.publisher_id``. That row,
    not its canonical: the rows graph follows a merge at read time. None when the registry names
    no publisher or no entity row holds it; an entity is the KG writer's to create, never this."""
    publisher = registry.for_source(natural_id)
    if publisher is None:
        return None
    return conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == publisher.id)
    ).scalar_one_or_none()


def merge_source(conn: Connection, source_id: int, registry: Optional[Registry] = None) -> bool:
    """Set the source's columns to :func:`~podcast_scraper.db.corpus_rows.merge_source_attrs`
    over its served items' ``source_attrs``, newest first (``newest_key``); returns whether a
    column changed. A source with no served item keeps those columns, and every source keeps the
    feed attributes its items' KG wrote (``corpus_rows.KG_SOURCE_ATTRS``), which no item's
    ``source_attrs`` holds. With ``registry``, ``publisher_id`` is set too
    (:func:`publisher_entity_id`), served items or not; without one it is left as it is."""
    stored = conn.execute(select(sources).where(sources.c.source_id == source_id)).mappings().one()
    rows = conn.execute(
        select(
            content_items.c.published_at, content_items.c.natural_id, content_items.c.source_attrs
        ).where(and_(content_items.c.source_id == source_id, content_items.c.served > 0))
    ).all()
    wanted: dict[str, Any] = {}
    if rows:
        ordered = sorted(rows, key=lambda row: newest_key(row[0], row[1]), reverse=True)
        wanted = merge_source_attrs(row[2] for row in ordered)
        from_kg = set(KG_SOURCE_ATTRS.values())
        wanted["type_attrs"] = {
            **{k: v for k, v in (stored["type_attrs"] or {}).items() if k in from_kg},
            **wanted["type_attrs"],
        }
    if registry is not None:
        wanted["publisher_id"] = publisher_entity_id(conn, registry, stored["natural_id"])
    changes = {
        column: value
        for column, value in wanted.items()
        if stored[column] != value and (value is not None or column != "title")
    }
    if not changes:
        return False
    conn.execute(
        update(sources)
        .where(sources.c.source_id == source_id)
        .values(**changes, updated_at=func.now())
    )
    return True


def corpus_relpath(metadata_path: Path) -> Optional[str]:
    """The metadata file's path from the served corpus root: the longest end of ``metadata_path``
    that ``corpus_scope.classify_metadata_relpath`` recognises as a corpus layout (the importer
    passes the same path, relative to the corpus root); ``None`` when there is none."""
    from podcast_scraper.search.corpus_scope import classify_metadata_relpath

    parts = metadata_path.parts[1:] if metadata_path.is_absolute() else metadata_path.parts
    for start in range(len(parts)):
        rel = "/".join(parts[start:])
        if classify_metadata_relpath(rel) is not None:
            return rel
    return None


def upsert_item(
    conn: Connection,
    doc: Mapping[str, Any],
    source_id: int,
    *,
    metadata_relpath: str = "",
    has_bridge: Optional[bool] = None,
    registry: Optional[Registry] = None,
    keep_migration_keys: bool = False,
    translation: Optional[Mapping[str, Any]] = None,
    show: Optional[Mapping[str, Any]] = None,
) -> int:
    """Insert or update the item row of ``doc`` under ``source_id``; returns its ``item_id``.
    ``metadata_relpath``, ``has_bridge`` and ``translation`` go to :func:`item_row`; a news item's
    ``source_attrs`` need ``registry``. With ``keep_migration_keys`` (an existing item under rows,
    :func:`sync_rows`) a :data:`ROWS_MIGRATION_KEYS` key the stored row holds and the metadata
    does not state is kept: a rows migration wrote it, and no file has it."""
    wanted = {
        **item_row(
            doc,
            metadata_relpath=metadata_relpath,
            has_bridge=has_bridge,
            translation=translation,
        ),
        "source_id": source_id,
        "source_attrs": source_attrs(doc, registry=registry, show=show),
    }
    clash = conn.execute(
        select(content_items.c.natural_id)
        .where(
            and_(
                content_items.c.natural_id != wanted["natural_id"],
                or_(
                    content_items.c.slug == wanted["slug"],
                    and_(
                        content_items.c.source_id == source_id,
                        content_items.c.external_item_id == wanted["external_item_id"],
                    ),
                ),
            )
        )
        .limit(1)
    ).scalar_one_or_none()
    if clash is not None:
        raise RowRefused(f"item {wanted['natural_id']}: its slug or source id is {clash}'s")
    stored = (
        conn.execute(
            select(content_items).where(content_items.c.natural_id == wanted["natural_id"])
        )
        .mappings()
        .first()
    )
    if stored is None:
        item_id: int = conn.execute(
            insert(content_items)
            .values(**wanted, audience=audience.of_source(source_id))
            .returning(content_items.c.item_id)
        ).scalar_one()
        claim_earlier_stages(conn, item_id, wanted["natural_id"])
        return item_id
    if stored["source_id"] != source_id:
        raise RowRefused(f"item {wanted['natural_id']}: it is stored under another source")
    if keep_migration_keys:
        _keep_migration_keys(dict(stored), wanted)
    _keep_english(dict(stored), wanted, ITEM_ENGLISH)
    if wanted["source_attrs"] is not None:
        _keep_english(stored["source_attrs"] or {}, wanted["source_attrs"], SHOW_ENGLISH)
    changes = {column: value for column, value in wanted.items() if stored[column] != value}
    if changes:
        conn.execute(
            update(content_items)
            .where(content_items.c.item_id == stored["item_id"])
            .values(**changes, updated_at=func.now())
        )
    item_id = stored["item_id"]
    return item_id


def claim_earlier_stages(conn: Connection, item_id: int, natural_id: str) -> None:
    """Give the new item its ``processing_stages`` rows written before it existed.

    A stage that runs before the item's metadata sync (asr, diarization, naming, turns,
    translation) is written with a NULL ``item_id`` and the episode id in ``detail``
    (``operations_rows.record_stage``), and no later call fills it (batch 4 item 42). The row's
    creation is the one point that knows both ids: :func:`upsert_item` and the rows import
    (``importers.corpus_items``), which creates an item whose run recorded stages but never synced
    it (a failed or deferred write)."""
    conn.execute(
        update(processing_stages)
        .where(
            processing_stages.c.item_id.is_(None),
            processing_stages.c.detail["episode_id"].astext == natural_id,
        )
        .values(item_id=item_id)
    )


def bump_revision(conn: Connection, item_id: int, source_id: int, wrote: bool) -> bool:
    """Bump ``corpus_revision`` when this transaction wrote content; returns whether it did. Last
    in the transaction (DECISIONS rule 7): the graph's slices and the catalog's token read it.
    Content is ``wrote`` (a document version, a card) or the item's or source's row, whose
    ``updated_at`` every writer sets to ``now()``, this transaction's start. That start is also why
    the catalog needs the revision: a sync that began before another committed, and commits after
    it, leaves the newest ``updated_at`` where it was (#2614). An unchanged sync bumps nothing."""
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    if not wrote:
        wrote = bool(
            conn.execute(
                select(
                    or_(
                        exists().where(
                            and_(
                                content_items.c.item_id == item_id,
                                content_items.c.updated_at == func.now(),
                            )
                        ),
                        exists().where(
                            and_(
                                sources.c.source_id == source_id, sources.c.updated_at == func.now()
                            )
                        ),
                    )
                )
            ).scalar_one()
        )
    return wrote and bump_corpus_revision(conn)


def stamp_item(conn: Connection, item_id: int) -> None:
    """Set the item's ``updated_at`` to ``now()``: every writer of what the item serves calls it
    in the item's transaction when it changed a row (plan row 46; no trigger), so readers key
    per-item caches on it."""
    conn.execute(
        update(content_items)
        .where(content_items.c.item_id == item_id)
        .values(updated_at=func.now())
    )


def mark_has_transcript(conn: Connection, item_id: int) -> bool:
    """Set the item's ``has_transcript`` to whether it has a transcript document; returns it."""
    has = bool(
        conn.execute(
            select(func.count()).where(
                and_(documents.c.item_id == item_id, documents.c.kind == TRANSCRIPT)
            )
        ).scalar_one()
    )
    conn.execute(
        update(content_items)
        .where(and_(content_items.c.item_id == item_id, content_items.c.has_transcript != has))
        .values(has_transcript=has, updated_at=func.now())
    )
    return has


#: The ``content_items`` JSON keys a rows migration writes that no metadata file states, each
#: with its migration: under rows an existing item keeps them when its metadata does not state
#: them (:func:`upsert_item`). Every other key is the metadata's, as in files mode, so a key the
#: metadata stops stating (a news item's ``mineable: False``) is cleared.
ROWS_MIGRATION_KEYS: Mapping[tuple[str, ...], str] = {
    ("type_attrs", "podcast_ns"): "0063_podcasting_tags",
    ("source_attrs", "type_attrs", "feed_podcast_ns"): "0063_podcasting_tags",
}


#: The English a sync puts in place of a source text, with the source kept beside it in
#: ``type_attrs`` as ``<field>_original``: (field, whether the field is a ``type_attrs`` key).
#: An item's own, then its show's, which ``source_attrs`` carries to :func:`merge_source`.
ITEM_ENGLISH = (("title", False), ("description", True))
SHOW_ENGLISH = (("title", False), ("feed_description", True), ("category", False))


def _keep_english(
    stored: Mapping[str, Any], wanted: dict[str, Any], fields: tuple[tuple[str, bool], ...]
) -> None:
    """A sync that read no English for a field (no transcript path; a translation or
    ``show.translation.json`` missing, unreadable or with an empty English) keeps the stored
    English and its ``<field>_original`` while the metadata's text is still that source: without
    this the row went back to the source language at every such sync. A changed source is not
    kept: its English is not known yet."""
    stored_attrs = stored.get("type_attrs") or {}
    attrs = dict(wanted.get("type_attrs") or {})
    kept = False
    for field, in_attrs in fields:
        original = f"{field}_original"
        source = stored_attrs.get(original)
        english = (stored_attrs if in_attrs else stored).get(field)
        served = (attrs if in_attrs else wanted).get(field)
        if original in attrs or not source or not english or source != served:
            continue
        attrs[original], kept = source, True
        if in_attrs:
            attrs[field] = english
        else:
            wanted[field] = english
    if kept:
        wanted["type_attrs"] = attrs


def _keep_migration_keys(stored: Mapping[str, Any], wanted: dict[str, Any]) -> None:
    """Each :data:`ROWS_MIGRATION_KEYS` key ``stored`` holds and ``wanted`` does not, put back
    into ``wanted``, creating a mapping on its path that ``wanted`` lacks. A level ``wanted``
    holds as something else than a mapping is the metadata's, and the key is not put back."""
    for path in ROWS_MIGRATION_KEYS:
        have: Any = stored
        for key in path:
            have = have.get(key) if isinstance(have, Mapping) else None
        if have is None:
            continue
        into: dict[str, Any] = wanted
        for key in path[:-1]:
            nxt = into.get(key)
            if nxt is not None and not isinstance(nxt, Mapping):
                break
            into[key] = dict(nxt or {})
            into = into[key]
        else:
            into.setdefault(path[-1], have)


def write_flags(
    conn: Connection, corpus_root: Path, metadata_relpath: str, item_id: int, item: dict[str, Any]
) -> bool:
    """The episode's ``has_kg`` and ``has_moments`` flags (CRFC-005 §3.2: the item's writers write
    them in the item's transaction); returns whether a flag changed. ``has_kg`` is whether the
    item has ``item_nodes`` rows, the rows this transaction wrote (:func:`write_kg`), as
    check-corpus's ``item_flags`` states it; ``has_moments`` is ``corpus_flags.item_flags``' from
    the files, cleared for an episode the catalog does not show (unusable). ``has_gi`` is the GI
    writer's (Common's ``artifact_rows`` hook, which writes the insights it summarises; plan row
    22, seam M2). Files that cannot be read (``ValueError``, a corrupt GI file) refuse the item,
    as the importer refuses it, rather than failing it on every run. The flags are the item row's:
    :func:`bump_revision` sees them there."""
    try:
        from_files = item_flags(corpus_root, metadata_relpath)
    except ValueError as exc:
        raise RowRefused(f"item {item.get('natural_id')}: its flags cannot be read: {exc}") from exc
    has_kg = conn.execute(select(exists().where(item_nodes.c.item_id == item_id))).scalar_one()
    flags = {
        "has_kg": bool(has_kg),
        "has_moments": bool(from_files and from_files["has_moments"]),
    }
    changed = conn.execute(
        update(content_items)
        .where(
            and_(
                content_items.c.item_id == item_id,
                or_(*(content_items.c[flag] != value for flag, value in flags.items())),
            )
        )
        .values(**flags, updated_at=func.now())
    ).rowcount
    return bool(changed)


def _kg_rows(conn: Connection, item_id: int) -> tuple[list[Any], ...]:
    """The item's KG rows as :func:`write_kg` writes them, to tell whether a write changed them."""
    found = []
    for table, columns in (
        (item_nodes, ("entity_id", "position", "props")),
        (item_entities, ("entity_id", "role", "edge_props", "published_at")),
        (person_roles, ("person_id", "role")),
    ):
        found.append(
            sorted(
                tuple(r)
                for r in conn.execute(
                    select(*(table.c[c].cast(Text) for c in columns)).where(
                        table.c.item_id == item_id
                    )
                )
            )
        )
    return tuple(found)


def write_kg(conn: Connection, metadata_path: Path, item_id: int, item: Mapping[str, Any]) -> bool:
    """The item's KG rows from its ``*.kg.json`` (``importers.corpus_kg.import_kg``, the
    importer's per-item writer), in the item's transaction; no file clears them, as an import of
    the item writes none. Returns whether they changed. A file the importer refuses refuses the
    item (plan row 22: the nightly wrote no KG rows, so every episode synced after the cut-over
    failed ``item_flags`` and its card showed no people or topics)."""
    from podcast_scraper.db.importers.corpus_kg import delete_claims, import_kg, read_kg

    before = _kg_rows(conn, item_id)
    kg_path = artifact_paths(metadata_path)[1]
    if kg_path is None:
        for table in (item_nodes, person_roles):
            conn.execute(delete(table).where(table.c.item_id == item_id))
        delete_claims(conn, item_id)
        conn.execute(
            delete(item_entities).where(
                item_entities.c.item_id == item_id,
                item_entities.c.role.in_(("mentions", "contributes_to")),
            )
        )
    else:
        import_kg(
            conn,
            item_id,
            read_kg(kg_path),
            published_at=item["published_at"],
            content_type=item["content_type"],
        )
    changed = _kg_rows(conn, item_id) != before
    if changed:
        stamp_item(conn, item_id)
    return changed


def write_modules(
    conn: Connection,
    item_id: int,
    files: Sequence[TranscriptFile],
    synced: Sequence[SyncedDocument],
    transcript_path: Path,
    metadata_path: Path,
    time_map: Any,
) -> bool:
    """The episode's word timings, ad map and ``item_sidecars`` from the files beside its
    transcript, through the importer's per-item writers (``importers.podcast_modules``), in the
    item's transaction, replacing a stored row a rerun changed. Returns whether a row changed.
    A sidecar that is not JSON is skipped and logged, as the importer skips it."""
    from podcast_scraper.db.importers.podcast_modules import (
        import_item_sidecars,
        import_podcast_modules,
    )

    timings, ad_maps = import_podcast_modules(conn, item_id, files, synced, replace=True)
    sidecars, skipped = import_item_sidecars(
        conn,
        item_id,
        transcript_path.parent,
        _base(transcript_path),
        metadata_path,
        time_map,
        replace=True,
    )
    for why in skipped:
        logger.warning("corpus write: %s: %s", metadata_path.name, why)
    changed = bool(timings or ad_maps or sidecars)
    if changed:
        stamp_item(conn, item_id)
    return changed


def write_bridge(conn: Connection, item_id: int, metadata_path: Path) -> bool:
    """The item's ``bridge`` sidecar from the ``*.bridge.json`` beside its metadata, an episode's
    or a news item's, replacing a stored row a rerun changed (``importers.podcast_modules``).
    Returns whether the row changed. One that is not JSON is skipped and logged."""
    from podcast_scraper.db.importers.podcast_modules import import_bridge_sidecar

    written, skipped = import_bridge_sidecar(conn, item_id, metadata_path, replace=True)
    for why in skipped:
        logger.warning("corpus write: %s: %s", metadata_path.name, why)
    if written:
        stamp_item(conn, item_id)
    return bool(written)


_REGISTRY: Optional[Registry] = None


def _registry() -> Registry:
    """The publisher registry a news source's title comes from, read once per process."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = load_registry()
    return _REGISTRY


def _corpus_root(metadata_path: Path, metadata_relpath: str) -> Path:
    return metadata_path.parents[len(Path(metadata_relpath).parts) - 1]


def _register_artwork(
    conn: Connection,
    metadata_path: Path,
    metadata_relpath: str,
    doc: Mapping[str, Any],
    source_id: int,
    item_id: int,
) -> None:
    """The feed's and the episode's art this run stored (``image_local_relpath``), registered as
    the source's and the item's artwork (plan row 14), in the item's transaction."""
    from podcast_scraper.db.importers.corpus_assets import register_stored_artwork

    def ref(block: str) -> Optional[str]:
        found = doc.get(block)
        value = found.get("image_local_relpath") if isinstance(found, Mapping) else None
        return value if isinstance(value, str) else None

    register_stored_artwork(
        conn,
        _corpus_root(metadata_path, metadata_relpath),
        [("source", source_id, ref("feed")), ("item", item_id, ref("episode"))],
    )


def artifact_paths(metadata_path: Path) -> tuple[Optional[Path], Optional[Path]]:
    """The item's GI and KG files beside its metadata (the catalog's naming rule), each ``None``
    when it is not there."""
    gi, kg = _gi_kg_relpaths_from_metadata(str(metadata_path))
    return (
        Path(gi) if os.path.isfile(gi) else None,
        Path(kg) if os.path.isfile(kg) else None,
    )


#: Every table holding rows cut from a document's body or read from the files beside it (its
#: word timings and ad map), by ``(item_id, document_id)``. A reading's facts go with it.
_CUT_FROM_BODY = (
    search_chunks,
    evidence,
    item_readings,
    segments,
    podcast_word_timings,
    podcast_ad_maps,
)


def keeps_versions(conn: Connection, item_id: int) -> bool:
    """Whether the item's content type keeps its documents' earlier versions, as the type declares
    (:attr:`ContentType.keeps_versions`; the operator, 2026-11-29): a podcast's changed
    transcript replaces its document in place, and a news article's later body is a new version
    that supersedes it (CRFC-006). Refuses a type that states no policy, so each new type states
    one when it is added."""
    ctype = declared_type(conn, item_id)
    if ctype.keeps_versions is None:
        raise DocumentRefused(
            f"content type {ctype.name!r} states no document version policy "
            "(ContentType.keeps_versions)"
        )
    return ctype.keeps_versions


def _clear_cut_rows(conn: Connection, item_id: int, document_id: int) -> None:
    """Delete every row that points into the document's body (its segments, search chunks and
    evidence, whose ``insight_support`` rows cascade), so none names text the replaced body may
    not hold. The GI sync of the same run (Common's ``artifact_rows`` hook, after this one, in its
    own transaction) writes the evidence and support again; if it fails, the item's insights show
    no quotes until a later run, rather than wrong words.

    Insights are not deleted: deleting one drops it from every published insight cluster
    (``cluster_members`` cascades), and the GI sync rewrites them keeping their ids."""
    for table in _CUT_FROM_BODY:
        conn.execute(
            delete(table).where(
                and_(table.c.item_id == item_id, table.c.document_id == document_id)
            )
        )


def _segment_count(conn: Connection, item_id: int, document_id: int) -> int:
    count: int = conn.execute(
        select(func.count()).where(
            and_(segments.c.item_id == item_id, segments.c.document_id == document_id)
        )
    ).scalar_one()
    return count


def sync_documents(
    conn: Connection,
    item_id: int,
    files: Sequence[TranscriptFile],
    *,
    change_kind: str,
    kind: str = TRANSCRIPT,
    fetched_at: Optional[datetime] = None,
    body_sha256: Optional[str] = None,
    extraction: Optional[str] = None,
    extractor_version: Optional[str] = None,
) -> list[SyncedDocument]:
    """Write each file whose body differs from its variant's served version of ``kind``, in the
    caller's transaction. ``change_kind`` names why a later version exists; version 1 is
    ``created``. ``kind`` must be one the item's type declares (``declared_type``), and the body
    is cut by the type's text shape (``cut_document``). An ``article`` is cut into paragraphs and
    carries
    ``fetched_at``, ``extraction`` and ``extractor_version`` (G9), and its ``raw`` body must hash
    to the metadata's ``body_sha256`` when one is given, as the importer writes it.

    A file of a retired series (``documents_retired``: a migration deleted it for good) is not
    written, whatever it holds: it is logged, counted in ``OUTCOMES['retired_document']`` and
    left out of the result, and the item's other files sync. It is not an error."""
    if change_kind not in CHANGE_KINDS:
        raise ValueError(f"change_kind {change_kind!r} is not one of {CHANGE_KINDS}")
    ctype = declared_type(conn, item_id, kind)
    versioned = keeps_versions(conn, item_id)
    synced: list[SyncedDocument] = []
    for file in files:
        if refuse_retired(conn, item_id, kind, file):
            OUTCOMES["retired_document"] += 1
            continue
        body = read_body(file.path)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if body_sha256 and file.variant == "raw" and digest != body_sha256:
            raise DocumentRefused(
                f"{file.path.name}: its sha256 is not the metadata's body_sha256 {body_sha256}"
            )
        newest = served_document(conn, item_id, kind, file.variant)
        if newest is not None and newest[2] == digest:
            document_id, version, _ = newest
            count = _segment_count(conn, item_id, document_id)
            synced.append(SyncedDocument(file.variant, document_id, version, count, False))
            continue
        try:
            cuts = cut_document(ctype, body, file)
        except (DocumentCutError, ValueError) as exc:
            raise DocumentRefused(f"{file.path.name}: {exc}") from exc
        version = _next_version(conn, item_id, file.variant, kind)
        if newest is not None and not versioned:
            # In place: the same row, its version counting the replacements, nothing superseded.
            document_id = newest[0]
            _clear_cut_rows(conn, item_id, document_id)
            conn.execute(
                update(documents)
                .where(documents.c.document_id == document_id)
                .values(
                    version=version,
                    change_kind=change_kind,
                    body_sha256=digest,
                    fetched_at=fetched_at,
                    extraction=extraction,
                    extractor_version=extractor_version,
                )
            )
        else:
            document_id = conn.execute(
                insert(documents)
                .values(
                    item_id=item_id,
                    kind=kind,
                    variant=file.variant,
                    version=version,
                    supersedes_id=None if newest is None else newest[0],
                    change_kind=CREATED if newest is None else change_kind,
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
        replaced = newest is not None and not versioned
        synced.append(SyncedDocument(file.variant, document_id, version, len(rows), True, replaced))
    if any(d.written for d in synced):
        stamp_item(conn, item_id)
    return synced


def _load(metadata_path: Path) -> Mapping[str, Any]:
    text = metadata_path.read_text(encoding="utf-8")
    doc = (
        yaml.safe_load(text)
        if metadata_path.suffix.lower() in (".yaml", ".yml")
        else json.loads(text)
    )
    if not isinstance(doc, Mapping):
        raise ValueError(f"{metadata_path.name} is not a metadata document")
    return doc


def _base(transcript_path: Path) -> str:
    """The episode's base name: the transcript's name without its extension (``.txt``, or a
    downloaded ``.vtt`` / ``.srt``, whose ``.txt`` siblings are what is written)."""
    return transcript_path.name.rsplit(".", 1)[0]


def _outcome(synced: Sequence[SyncedDocument]) -> str:
    written = [d for d in synced if d.written]
    if any(d.replaced for d in written):
        return "replaced"
    if any(d.version > 1 for d in written):
        return "superseded"
    return "written" if written else "unchanged"


#: The outcomes in which the item's rows are written or already right: the artifact hooks run (and
#: after ``replaced``, Common's GI sync rewrites the insights the replace kept and writes the
#: evidence it cleared).
ROWS_KEPT = ("written", "superseded", "replaced", "unchanged", "no_files")


def sync_episode(
    metadata_path: Path,
    transcript_path: Optional[Path],
    *,
    change_kind: str = RETRANSCRIBED,
    written: Iterable[Path] = (),
) -> str:
    """Sync one item's rows and documents (:func:`sync_rows`), then, when its rows are kept
    (:data:`ROWS_KEPT`), run every ``artifact_rows`` stage hook on its metadata, GI and KG files
    (:func:`artifact_paths`), after the rows' transaction: those writers own their transaction,
    their counts. A hook that fails is counted in ``OUTCOMES["hook_failed"]`` and deferred like a
    failed row write (retried at the run's end and the next run, its rows then ``unchanged``); a
    hook that cannot succeed returns ``"refused"`` instead. It never stops the others or the
    pipeline, unless ``PODCAST_CORPUS_WRITE_STRICT`` is set (:class:`SyncFailed`).

    ``written`` is every artifact file this run wrote for the item, as its writers reported them.
    Under rows (:func:`corpus_served_from_rows`), a file of an existing item's that is not in it
    does not replace its rows (:func:`sync_rows`); a GI file not in it is not given to the hooks."""
    done = frozenset(Path(p) for p in written)
    kept: set[str] = set()
    outcome = sync_rows(
        metadata_path, transcript_path, change_kind=change_kind, written=done, kept=kept
    )
    if outcome in ROWS_KEPT:
        from podcast_scraper import stage_hooks

        gi_path, kg_path = artifact_paths(metadata_path)
        hooked = stage_hooks.artifact_rows(metadata_path, None if GI in kept else gi_path, kg_path)
        failed = hooked.count("failed")
        if failed:
            OUTCOMES["hook_failed"] += failed
            _defer(metadata_path, transcript_path, change_kind, done)
            if _strict():
                raise SyncFailed(f"{failed} artifact_rows hooks failed for {metadata_path.name}")
    return outcome


#: The artifacts whose rows an existing item keeps under rows when this run wrote no new file
#: for them (:func:`sync_rows`): the files beside it predate every rows migration since the
#: cut-over (0066 re-keyed the rows of all three; lock rehearsal C1, 2026-12-06).
GI, KG, BRIDGE = "gi", "kg", "bridge"


def _kept_kinds(
    conn: Connection,
    item_id: int,
    metadata_path: Path,
    written: frozenset[Path],
) -> set[str]:
    """Which of :data:`GI`, :data:`KG`, :data:`BRIDGE` an existing item keeps: those with rows and
    no file of this run's. A kind with no rows is written from its file as before."""
    gi_path, kg_path = artifact_paths(metadata_path)
    bridge_path = Path(bridge_json_path_adjacent_to_metadata(str(metadata_path)))
    has = {
        GI: exists().where(insights.c.item_id == item_id),
        KG: exists().where(item_nodes.c.item_id == item_id),
        BRIDGE: exists().where(
            and_(item_sidecars.c.item_id == item_id, item_sidecars.c.kind == "bridge")
        ),
    }
    files = {GI: gi_path, KG: kg_path, BRIDGE: bridge_path}
    return {
        kind
        for kind, path in files.items()
        if (path is None or Path(path) not in written)
        and conn.execute(select(has[kind])).scalar_one()
    }


def _transcripts_of_this_run(
    conn: Connection,
    item_id: int,
    files: Sequence[TranscriptFile],
    written: frozenset[Path],
    keeping: set[str],
) -> list[TranscriptFile]:
    """The transcript files an existing item's rows may take: those this run wrote, and those
    whose body the served document already holds. A rows migration changes the rows and leaves the
    files (0082 cuts ads from rows only; 0084 deletes a variant's document), so an older file would
    undo it, a variant with no document included; a document kept so puts :data:`TRANSCRIPT` in
    ``keeping``."""
    out: list[TranscriptFile] = []
    for file in files:
        if file.path in written:
            out.append(file)
            continue
        newest = served_document(conn, item_id, TRANSCRIPT, file.variant)
        digest = hashlib.sha256(read_body(file.path).encode("utf-8")).hexdigest()
        if newest is not None and newest[2] == digest:
            out.append(file)
        else:
            keeping.add(TRANSCRIPT)
    return out


def _replaced_in_place(
    conn: Connection, item_id: int, files: Sequence[TranscriptFile], kind: str = TRANSCRIPT
) -> list[str]:
    """The variants :func:`sync_documents` would replace in place for this item: a served
    document whose body differs from its file's, of a type that keeps no versions."""
    if keeps_versions(conn, item_id):
        return []
    out = []
    for file in files:
        newest = served_document(conn, item_id, kind, file.variant)
        digest = hashlib.sha256(read_body(file.path).encode("utf-8")).hexdigest()
        if newest is not None and newest[2] != digest:
            out.append(file.variant)
    return out


def sync_rows(
    metadata_path: Path,
    transcript_path: Optional[Path],
    *,
    change_kind: str = RETRANSCRIBED,
    written: Iterable[Path] = (),
    kept: Optional[set[str]] = None,
) -> str:
    """Sync one item's source and item rows and its documents (a podcast episode's transcripts
    and flags, a news item's article); returns and counts the outcome.

    The outcome names the documents: ``written`` (version 1 of every variant written),
    ``superseded`` (a later version written, recording ``change_kind``: the metadata hook passes
    :func:`change_kind_for` its run's stage; a news item's later article is ``updated``,
    CRFC-006 R6), ``unchanged`` or ``no_files`` (no ``transcript_path``, or no body beside it);
    the rows are upserted in each of these. Otherwise nothing is written: ``lease_refused``
    (another job holds a conflicting lease), ``lease_lost``, ``refused`` (the keys cannot be
    derived, a stored row contradicts the item, or a body does not cut or hash), ``failed``
    (anything else), ``not_configured`` (no pipeline database URL) or ``withdrawn`` (a news item
    the re-check withdrew, :func:`is_withdrawn`: its rows are left as they are). A news item's
    ``transcript_path`` is its body file, and it has no flags yet (the importer writes none
    either). Never raises unless the strict setting is on. An item the pipeline marked not served
    is synced too, with ``served`` 0: which items are served is the read side's.

    Under rows (:func:`corpus_served_from_rows`), for an item already stored: its KG and bridge
    rows are not replaced from a file that is not in ``written`` (this run's files), its
    ``type_attrs`` and ``source_attrs`` keep the keys the metadata does not state
    (:func:`upsert_item`), and each kind kept (:data:`GI` too, which :func:`sync_episode` then
    withholds from the hooks) goes in ``kept`` and is logged once for the item. Outside rows
    nothing of this applies.
    """
    if not pipeline_is_configured():
        return _count("not_configured")
    done = frozenset(Path(p) for p in written)
    keeping: set[str] = set() if kept is None else kept
    engine = None
    holder = ""
    try:
        doc = _load(metadata_path)
        news = is_news(doc)
        registry = _registry() if news else None
        translation = (
            None
            if news or transcript_path is None
            else read_translation(transcript_path.parent, _base(transcript_path))
        )
        show = None if news else show_translation(metadata_path)
        natural_id = item_natural_id(doc)
        source = source_natural_id(doc)
        relpath = corpus_relpath(metadata_path)
        has_bridge = os.path.isfile(bridge_json_path_adjacent_to_metadata(str(metadata_path)))
        language = doc.get("language") if news else episode_language(dict(doc))
        files = (
            transcript_files(transcript_path.parent, _base(transcript_path), language)
            if transcript_path is not None and transcript_path.parent.is_dir()
            else []
        )
        from podcast_scraper.db.engines import pipeline_rw_engine

        engine = pipeline_rw_engine()
        holder = f"pipeline:{uuid.uuid4().hex[:12]}:{natural_id}"
        held = leases.acquire(
            engine,
            [
                leases.LeaseRequest(leases.CORPUS, leases.SHARED),
                leases.LeaseRequest(leases.source_resource(source), leases.EXCLUSIVE),
            ],
            holder,
        )
        with engine.begin() as conn:
            leases.heartbeat(conn, holder, held)
            if news and is_withdrawn(conn, natural_id):
                # A withdrawal is the rows' own (CRFC-006 B.1): a sync of the item's files, which
                # still state it served, would serve it again and write its body over the
                # withdraw row.
                _DEFERRED.pop(str(metadata_path), None)
                return _count("withdrawn")
            stored = corpus_served_from_rows() and item_id_for(conn, natural_id) is not None
            source_id = ensure_source(conn, doc, registry=registry, show=show)
            item_id = upsert_item(
                conn,
                doc,
                source_id,
                metadata_relpath=relpath or "",
                has_bridge=has_bridge,
                registry=registry,
                keep_migration_keys=stored,
                translation=translation,
                show=show,
            )
            if stored:
                keeping.update(_kept_kinds(conn, item_id, metadata_path, done))
                if not news:
                    files = _transcripts_of_this_run(conn, item_id, files, done, keeping)
                replaced = _replaced_in_place(conn, item_id, files) if GI in keeping else []
                if replaced:
                    # Replacing the document clears the evidence cut from it (_clear_cut_rows),
                    # which only the GI writer puts back; a GI file this run did not write
                    # would put the pre-migration ids back instead.
                    raise RowRefused(
                        f"item {natural_id}: its {', '.join(replaced)} transcript would be "
                        "replaced while its GI rows are kept (no GI file of this run's): its "
                        "insights would lose their evidence"
                    )
            # The gate's fingerprints held for this feed (db.audio_fingerprints): after the item,
            # so a fingerprint links to it; one an earlier sync wrote for this episode links now.
            feed = None if news else raw_feed_id(doc)
            fingerprints = audio_fingerprints.write_held(conn, feed, source_id)
            if not news:
                audio_fingerprints.link_item(conn, source_id, external_item_id(doc), item_id)
            if not news and relpath is not None:
                _register_artwork(conn, metadata_path, relpath, doc, source_id, item_id)
            carded = False
            item = item_row(
                doc, metadata_relpath=relpath or "", has_bridge=has_bridge, translation=translation
            )
            root = _corpus_root(metadata_path, relpath) if relpath is not None else None
            written_type = None if news else item_written_type(conn, item_id, doc)
            if written_type is not None:
                synced = sync_documents(
                    conn,
                    item_id,
                    files,
                    change_kind=UPDATED,
                    kind=written_type.document_kinds[0],
                )
            elif news:
                synced = sync_documents(
                    conn,
                    item_id,
                    files,
                    change_kind=UPDATED,
                    kind=ARTICLE,
                    fetched_at=_instant(doc.get("fetched_at")),
                    body_sha256=_str_or_none(doc.get("body_sha256")),
                    extraction=_str_or_none(_own(doc).get("extraction")),
                    extractor_version=_str_or_none(_own(doc).get("extractor_version")),
                )
            else:
                synced = sync_documents(conn, item_id, files, change_kind=change_kind)
                mark_has_transcript(conn, item_id)
                if transcript_path is not None:
                    time_map = (
                        read_time_maps(root).get(relpath)
                        if root is not None and relpath is not None
                        else None
                    )
                    # Pairs of file and document: a retired variant has neither.
                    live = [f for f in files if f.variant in {d.variant for d in synced}]
                    carded |= write_modules(
                        conn, item_id, live, synced, transcript_path, metadata_path, time_map
                    )
            # Every item's KG, a news item's as an episode's (plan row 24, item 11: row 22 wrote
            # it for episodes only). Before the flags, which read the rows it writes.
            if KG not in keeping:
                carded |= write_kg(conn, metadata_path, item_id, item)
            if not news and root is not None and relpath is not None:
                carded |= write_flags(conn, root, relpath, item_id, item)
            if BRIDGE not in keeping:
                carded |= write_bridge(conn, item_id, metadata_path)
            # After the KG import, which writes the publisher's org entity publisher_id names.
            merge_source(conn, source_id, registry=_registry())
            bump_revision(conn, item_id, source_id, carded or any(d.written for d in synced))
        audio_fingerprints.forget_held(feed, fingerprints)
        _DEFERRED.pop(str(metadata_path), None)
        if keeping:
            logger.info(
                "corpus write: %s: rows kept, no file of this run's for %s",
                natural_id,
                ", ".join(sorted(keeping)),
            )
        if relpath is None:
            UNPLACED["metadata_relative_path"] += 1
            logger.warning(
                "corpus write: %s is in no corpus layout; written with no metadata_relative_path",
                metadata_path,
            )
        for column in unreadable_times(doc):
            UNREADABLE[column] += 1
            logger.warning(
                "corpus write: %s states a %s that is not ISO 8601; written null",
                metadata_path.name,
                column,
            )
        return _count(_outcome(synced) if files else "no_files")
    except (leases.LeaseRefused, leases.LeaseLost) as exc:
        _defer(metadata_path, transcript_path, change_kind, done)
        outcome = "lease_refused" if isinstance(exc, leases.LeaseRefused) else "lease_lost"
        return _fail(outcome, metadata_path, exc)
    except (DocumentRefused, KeyNotDerivable, RowRefused) as exc:
        return _fail("refused", metadata_path, exc)
    except Exception as exc:  # noqa: BLE001 - a corpus write never stops the pipeline (yet)
        _defer(metadata_path, transcript_path, change_kind, done)
        return _fail("failed", metadata_path, exc)
    finally:
        if engine is not None and holder:
            _release(engine, holder)


def item_written_type(
    conn: Connection, item_id: int, doc: Mapping[str, Any]
) -> Optional[ContentType]:
    """The item's registered type when it is a written one other than news (batch 4 A33): the
    text-in path writes its metadata episode-shaped, so its keys are a podcast's, but its body is
    its type's first declared kind, cut as written text, and it has none of a podcast's audio
    rows. ``None`` for a podcast and for a timed type, which keep the podcast path; an item of a
    type nothing registers is refused (``declared_type``), as the podcast path refused it."""
    if item_content_type(doc) == PODCAST_EPISODE:
        return None
    ctype = declared_type(conn, item_id)
    return ctype if ctype.text_shape == WRITTEN else None


def _defer(
    metadata_path: Path,
    transcript_path: Optional[Path],
    change_kind: str,
    written: frozenset[Path] = frozenset(),
) -> None:
    """Keep the item to try again, with the files its run wrote: a retry is that run's sync."""
    _DEFERRED[str(metadata_path)] = (
        None if transcript_path is None else str(transcript_path),
        change_kind,
        tuple(sorted(str(p) for p in written)),
    )


def _own(doc: Mapping[str, Any]) -> Mapping[str, Any]:
    own = doc.get("news_article")
    return own if isinstance(own, Mapping) else {}


def _str_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _release(engine: Any, holder: str) -> None:
    try:
        leases.release(engine, holder)
    except Exception as exc:  # noqa: BLE001 - an unreleased lease expires with its TTL
        logger.warning("corpus write could not release %s: %s", holder, exc)


def _count(outcome: str) -> str:
    OUTCOMES[outcome] += 1
    return outcome


def _fail(outcome: str, metadata_path: Path, exc: BaseException) -> str:
    _count(outcome)
    logger.warning("corpus write %s for %s: %s", outcome, metadata_path.name, exc)
    if _strict():
        raise SyncFailed(f"corpus write {outcome} for {metadata_path.name}: {exc}") from exc
    return outcome


def _retry(entries: dict[str, Deferred]) -> dict[str, Deferred]:
    """Sync each entry once more, never raising; returns the ones to try again still (what
    :func:`sync_episode` put back in ``_DEFERRED``: a lease refused or lost, or ``failed``). Each
    outcome, a strict failure included, is the sync's own and is counted and logged there. An
    entry's files are the ones its run wrote; one kept before they were recorded has none, so
    under rows it replaces no stored row from a file."""
    left: dict[str, Deferred] = {}
    for metadata, (transcript, change_kind, written) in entries.items():
        _DEFERRED.pop(metadata, None)
        if not Path(metadata).is_file():
            continue
        try:
            sync_episode(
                Path(metadata),
                None if transcript is None else Path(transcript),
                change_kind=change_kind,
                written=[Path(p) for p in written],
            )
        except SyncFailed:
            pass
        if _DEFERRED.pop(metadata, None) is not None:
            left[metadata] = (transcript, change_kind, written)
    return left


def _write_deferred(path: Path, entries: dict[str, Deferred]) -> None:
    if not entries:
        path.unlink(missing_ok=True)
        return
    lines = [
        json.dumps(
            {"metadata": m, "transcript": t, "change_kind": c, "written": list(w)},
            sort_keys=True,
        )
        for m, (t, c, w) in sorted(entries.items())
    ]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def flush_deferred(run_dir: str, *, retry: bool = True) -> int:
    """At the end of a run: retry this process's deferred episodes once (not when ``retry`` is
    false: a run that raised keeps them as they are) and write those left to ``run_dir``'s
    :data:`DEFERRED_FILE`; returns how many are left."""
    if not _DEFERRED or not pipeline_is_configured():
        return 0
    left = _retry(dict(_DEFERRED)) if retry else dict(_DEFERRED)
    _DEFERRED.clear()
    _write_deferred(Path(run_dir) / DEFERRED_FILE, left)
    if left:
        logger.warning("corpus write: %d episodes to try again, kept in %s", len(left), run_dir)
    return len(left)


def is_deferred(metadata_path: Path) -> bool:
    """Whether the item is kept for the end-of-run retry (:func:`flush_deferred`)."""
    return str(metadata_path) in _DEFERRED


def _read_deferred(path: Path) -> Optional[dict[str, Deferred]]:
    """A :data:`DEFERRED_FILE`'s entries, empty when there is none; ``None`` when unreadable."""
    entries: dict[str, Deferred] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                entries[rec["metadata"]] = (
                    rec.get("transcript"),
                    rec["change_kind"],
                    tuple(rec.get("written") or ()),
                )
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("corpus write: unreadable %s: %s", path, exc)
        return None
    return entries


def deferred_in(run_dir: str) -> set[str]:
    """The metadata paths ``run_dir``'s :data:`DEFERRED_FILE` keeps for a later run."""
    return set(_read_deferred(Path(run_dir) / DEFERRED_FILE) or {})


def retry_deferred(output_root: str) -> int:
    """At the start of a run: retry every :data:`DEFERRED_FILE` under ``output_root`` and rewrite
    each with what is still to try again (removed when empty); returns how many are left."""
    if not pipeline_is_configured():
        return 0
    left_total = 0
    for path in sorted(corpus_rglob(Path(output_root), DEFERRED_FILE, include_sources=True)):
        entries = _read_deferred(path)
        if entries is None:
            continue
        left = _retry(entries)
        _write_deferred(path, left)
        left_total += len(left)
    return left_total
