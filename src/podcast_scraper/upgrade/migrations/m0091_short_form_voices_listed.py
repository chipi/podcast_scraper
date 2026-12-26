"""0091 — a voice labelled with a short form of its person's name takes that person (batch 4, rows).

Common's GI row writer binds a segment label to a quote speaker only where the label compares equal
to the speaker's GI name, stored label or id slug. A diarized voice labelled with one token of the
person's name equals none of them, so its segments name nobody while the item's quotes in that voice
are credited to the person. The rows do not tie the short form to the person, so the change is a
list a reader confirmed by hand (``upgrade/lists/0091_short_form_voices_listed.json``: item, voice,
segment label, entity, ``basis`` and the reader's deciding ``evidence``), which the rows only check.

The rules, per entry, every one checked for every entry before the first write; any failure refuses
the whole run, naming the item, the label and why:

1. the item exists; the entity exists, is a ``person`` and is its own canonical;
2. the entity, or an entity whose canonical it is, is the speaker of one of the item's ``evidence``
   rows;
3. no other evidence speaker of the item has the listed label or the entity's stored label;
3b. every evidence span of the entity (of what resolves to it) lies in segments whose label is the
   listed label or the entity's own stored label, and at least one lies in the listed label only.
   0083's 3b ("no span covers another label") would refuse a person whose quotes sit in two voices;
4. at least one segment of the voice has the label with no ``speaker_id`` and no ``voice_type``;
   none with the label carries another ``speaker_id`` or any ``voice_type``;
4b. every segment with the label is the listed voice's;
5. the list file is the shipped list: its entries are exactly :data:`EXPECTED`.

The write: the entity's id on every such segment (every document of the item), each through
``ctx.rows`` (a receipt, so undo restores NULL); then ``search_chunks.speakers`` of the chunks of
the documents written, recomputed with the writer's own ``range_speakers`` and written where it
differs; then each item stamped, as 0083 stamps. Undo restores the receipts. Record:
``docs/changes/0091_short_form_voices_listed.md``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ...db.schema import (
    content_items,
    corpus_migrations,
    entities,
    migration_receipts,
    search_chunks,
    segments,
)
from ...db.search_chunks_writer import range_speakers
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0091_short_form_voices_listed"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

HAND_CONFIRMED = "hand_confirmed"
BASES = (HAND_CONFIRMED,)

#: The record names no person, so its §4 gives the listed entity's natural id by this sha256;
#: verify checks :data:`EXPECTED` against it.
ENTITY_SHA256 = "f86b8a4495ba7f681344c0307a030a9084cbbd125de5a865b2539e2b861845f3"


class Entry(NamedTuple):
    """One listed entry: the voice, its segment label, and the entity's natural id."""

    voice: str
    label: str
    entity: str
    basis: str


#: ``{item natural id: entry}``.
Listed = Dict[str, Entry]

#: What verify checks the run against, written here and not read from the list file apply reads:
#: the record's one entry, read on rhx_clone_rebuild4. Items and entities by their natural ids.
EXPECTED: Listed = {
    "c22e3a01-0e27-4d49-b742-1fc7ae94d4f3": Entry(
        "SPEAKER_08", "Michael", "person:michael-barbaro", HAND_CONFIRMED
    ),
}


def load_list(path: Path = LIST_FILE) -> Listed:
    """The confirmed list, ``{item: entry}``."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Listed:
    """The confirmed list from the file's bytes, so a caller can hash exactly what it parsed. The
    entry's ``evidence`` is the record's, not the rule's."""
    data = json.loads(raw.decode("utf-8"))
    out: Listed = {}
    for entry in data["entries"]:
        item = str(entry["item"])
        if item in out:
            raise RowsRefused(f"{MIGRATION_ID}: {item} is listed twice")
        basis = str(entry["basis"])
        if basis not in BASES:
            raise RowsRefused(f"{MIGRATION_ID}: {item}: basis {basis!r} is none of {BASES}")
        out[item] = Entry(str(entry["voice"]), str(entry["label"]), str(entry["entity"]), basis)
    return out


def chunk_speakers(by_seq: Dict[int, Optional[int]], start: int, end: int) -> List[int]:
    """The speakers of a chunk over ``start..end``, as the chunk writer derives them."""
    return range_speakers(by_seq, start, end)


_EVIDENCE_SPEAKERS = text("""
    SELECT DISTINCT x.entity_id, x.label, x.canonical_id
    FROM corpus.evidence v JOIN corpus.entities x ON x.entity_id = v.speaker_id
    WHERE v.item_id = :item
    """)

_SPANS = text("""
    SELECT count(DISTINCT v.evidence_id),
           count(DISTINCT v.evidence_id) FILTER (WHERE EXISTS (
             SELECT 1 FROM corpus.segments g
             WHERE g.item_id = v.item_id AND g.document_id = v.document_id
               AND g.seq BETWEEN v.start_seq AND v.end_seq
               AND g.speaker_label IS DISTINCT FROM :label
               AND g.speaker_label IS DISTINCT FROM :stored)),
           count(DISTINCT v.evidence_id) FILTER (WHERE EXISTS (
             SELECT 1 FROM corpus.segments g
             WHERE g.item_id = v.item_id AND g.document_id = v.document_id
               AND g.seq BETWEEN v.start_seq AND v.end_seq) AND NOT EXISTS (
             SELECT 1 FROM corpus.segments g
             WHERE g.item_id = v.item_id AND g.document_id = v.document_id
               AND g.seq BETWEEN v.start_seq AND v.end_seq
               AND g.speaker_label IS DISTINCT FROM :label))
    FROM corpus.evidence v JOIN corpus.entities x ON x.entity_id = v.speaker_id
    WHERE v.item_id = :item AND (x.entity_id = :ent OR x.canonical_id = :ent)
    """)

_LABELLED = text("""
    SELECT count(*) FILTER (WHERE speaker_id IS NULL AND voice_type IS NULL AND voice_id = :voice),
           count(*) FILTER (WHERE speaker_id IS NOT NULL AND speaker_id <> :ent),
           count(*) FILTER (WHERE voice_type IS NOT NULL),
           count(*) FILTER (WHERE voice_id IS DISTINCT FROM :voice),
           count(*) FILTER (WHERE speaker_id IS DISTINCT FROM :ent AND voice_type IS NULL),
           count(*)
    FROM corpus.segments WHERE item_id = :item AND speaker_label = :label
    """)

_PENDING = text("""
    SELECT document_id, seq FROM corpus.segments
    WHERE item_id = :item AND speaker_label = :label AND speaker_id IS NULL AND voice_type IS NULL
    ORDER BY document_id, seq
    """)

_CHUNK_DRIFT = text("""
    SELECT c.chunk_id FROM corpus.search_chunks c
    WHERE c.item_id = ANY(:items)
      AND c.speakers IS DISTINCT FROM COALESCE((
        SELECT array_agg(DISTINCT s.speaker_id ORDER BY s.speaker_id) FROM corpus.segments s
        WHERE s.item_id = c.item_id AND s.document_id = c.document_id
          AND s.seq BETWEEN c.start_seq AND c.end_seq AND s.speaker_id IS NOT NULL
      ), '{}'::bigint[])
    ORDER BY c.chunk_id
    """)


class _Ent(NamedTuple):
    entity_id: int
    label: str
    canonical_id: int


def _item_id(conn: Connection, natural_id: str) -> Optional[int]:
    found = conn.execute(
        select(content_items.c.item_id).where(content_items.c.natural_id == natural_id)
    ).scalar_one_or_none()
    return None if found is None else int(found)


def _spans_in_two_labels(conn: Connection, item: int, ent: int, label: str, stored: str) -> str:
    """Why the entity's evidence spans do not tie it to the label (rule 3b); ``""`` when they do."""
    spans, outside, inside = conn.execute(
        _SPANS, {"item": item, "ent": ent, "label": label, "stored": stored}
    ).one()
    if not spans:
        return "span rule: no evidence span of the entity in the item"
    if outside:
        return (
            f"span rule: {outside} of {spans} evidence span(s) cover a segment whose label is "
            "neither the listed label nor the entity's stored label"
        )
    if not inside:
        return "span rule: no evidence span of the entity lies in the listed label"
    return ""


def _stored_label(conn: Connection, natural_id: str) -> Optional[Tuple[int, str, str, int]]:
    found = conn.execute(
        select(
            entities.c.entity_id, entities.c.type, entities.c.label, entities.c.canonical_id
        ).where(entities.c.natural_id == natural_id)
    ).one_or_none()
    if found is None:
        return None
    return int(found[0]), str(found[1]), str(found[2]), int(found[3])


def _why_not(conn: Connection, natural_id: str, entry: Entry) -> List[str]:
    """Why ``entry`` fails rules 1 to 4b (``[]`` when it holds)."""
    item = _item_id(conn, natural_id)
    if item is None:
        return ["no such item"]
    found = _stored_label(conn, entry.entity)
    if found is None:
        return [f"no entity {entry.entity}"]
    ent, kind, stored, canonical = found
    why: List[str] = []
    if kind != "person":
        why.append(f"{entry.entity} is not a person ({kind})")
    if canonical != ent:
        why.append(f"{entry.entity} is not its own canonical")
    if why:
        return why
    speakers = [
        _Ent(int(r[0]), str(r[1]), int(r[2]))
        for r in conn.execute(_EVIDENCE_SPEAKERS, {"item": item})
    ]
    if not any(s.canonical_id == ent for s in speakers):
        why.append(f"no evidence row of the item names {entry.entity} or what resolves to it")
    others = [s for s in speakers if s.entity_id != ent and s.label in {entry.label, stored}]
    if others:
        why.append(
            f"another entity speaks in the item's evidence with the label: "
            f"{sorted(s.entity_id for s in others)}"
        )
    bad = _spans_in_two_labels(conn, item, ent, entry.label, stored)
    if bad:
        why.append(bad)
    pending, other_id, typed, other_voice, _unnamed, _all = conn.execute(
        _LABELLED, {"item": item, "ent": ent, "label": entry.label, "voice": entry.voice}
    ).one()
    if not pending:
        why.append("no segment of the voice with the label has no speaker_id and no voice_type")
    if other_id:
        why.append(f"{other_id} segment(s) with the label already carry another speaker_id")
    if typed:
        why.append(f"{typed} segment(s) with the label have a voice_type")
    if other_voice:
        why.append(
            f"{other_voice} segment(s) with the label belong to another voice than {entry.voice}"
        )
    return why


def _differences(selected: Listed, listed: Listed) -> str:
    missing = sorted(set(listed) - set(selected))
    extra = sorted(set(selected) - set(listed))
    other = sorted(i for i in set(selected) & set(listed) if selected[i] != listed[i])
    parts = [
        f"{name} {len(ids)} (e.g. {ids[:3]})"
        for name, ids in (
            ("expected, not in the file", missing),
            ("in the file, not expected", extra),
            ("voice, label, entity or basis not the expected one", other),
        )
        if ids
    ]
    return "; ".join(parts)


class ShortFormVoicesListedMigration(RowMigration):
    """0091: a listed short-form voice takes its person's id, and the chunks' speakers follow."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0088.
    to_version = "2.8.41"
    description = "Name each listed short-form voice's segments by the person a reader confirmed"

    list_file: Path = LIST_FILE
    expected: Listed = EXPECTED
    entity_sha256: Optional[str] = ENTITY_SHA256

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Name the listed segments; refused, with nothing written, unless every entry holds
        rules 1 to 4b and the list file is the expected list (rule 5)."""
        raw = self.list_file.read_bytes()
        listed = parse_list(raw)
        differ = _differences(listed, self.expected)
        if differ:
            raise RowsRefused(
                f"{self.id}: the entries are not the shipped list "
                f"({len(listed)} in the file, {len(self.expected)} expected): {differ}"
            )
        refusals = [
            f"{natural_id} {entry.label!r}: {why}"
            for natural_id, entry in sorted(listed.items())
            for why in _why_not(ctx.conn, natural_id, entry)
        ]
        if refusals:
            raise RowsRefused(
                f"{self.id}: {len(refusals)} refusal(s), nothing written: " + "; ".join(refusals)
            )
        counts = {"entries": 0, "segments": 0, "chunks": 0, "refused": 0}
        items: Set[int] = set()
        written: Dict[int, Set[int]] = {}
        for natural_id, entry in sorted(listed.items()):
            item = _item_id(ctx.conn, natural_id)
            if item is None:
                raise RowsRefused(f"{self.id}: {natural_id} has no row")
            ent = ctx.conn.execute(
                select(entities.c.entity_id).where(entities.c.natural_id == entry.entity)
            ).scalar_one()
            # Rule 4b makes every segment with the label the voice's, so the label selects.
            pending = ctx.conn.execute(_PENDING, {"item": item, "label": entry.label}).all()
            for doc, seq in pending:
                if ctx.rows.update(
                    "segments",
                    {"item_id": item, "document_id": int(doc), "seq": int(seq)},
                    {"speaker_id": int(ent)},
                ):
                    counts["segments"] += 1
                    written.setdefault(item, set()).add(int(doc))
            counts["entries"] += 1
            items.add(item)
        for item, docs in sorted(written.items()):
            for doc in sorted(docs):
                counts["chunks"] += self._chunks(ctx, item, doc)
        for item in sorted(items):
            # The stamp ``corpus_writer.stamp_item`` writes, but through ``ctx.rows`` so it has a
            # receipt and undo restores it, as 0083 stamps.
            ctx.rows.update("content_items", {"item_id": item}, {"updated_at": func.now()})
        return RowResult(
            item_ids=items,
            message=(
                f"{counts['segments']} segment(s) of {counts['entries']} listed voice(s) named, "
                f"{counts['chunks']} chunk(s) given their speakers, as listed in "
                f"{self.list_file.name} sha256 {hashlib.sha256(raw).hexdigest()}"
            ),
            counts=counts,
        )

    @staticmethod
    def _chunks(ctx: RowContext, item: int, doc: int) -> int:
        """Rewrite ``speakers`` of the document's chunks where the segments now say otherwise."""
        by_seq: Dict[int, Optional[int]] = dict(
            ctx.conn.execute(
                select(segments.c.seq, segments.c.speaker_id).where(
                    segments.c.item_id == item, segments.c.document_id == doc
                )
            ).all()
        )
        chunks = ctx.conn.execute(
            select(
                search_chunks.c.chunk_id,
                search_chunks.c.start_seq,
                search_chunks.c.end_seq,
                search_chunks.c.speakers,
            )
            .where(search_chunks.c.item_id == item, search_chunks.c.document_id == doc)
            .order_by(search_chunks.c.chunk_id)
        ).all()
        changed = 0
        for chunk_id, start, end, stored in chunks:
            want = chunk_speakers(by_seq, int(start), int(end))
            if want != sorted(stored or []) and ctx.rows.update(
                "search_chunks", {"chunk_id": int(chunk_id)}, {"speakers": want}
            ):
                changed += 1
        return changed

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from this run's receipts, the rows and :data:`EXPECTED` (not
        the list file apply reads), sharing no code with the apply's selection or write: each
        expected entity is the record's by its hash, every expected label's segments carry the
        entity's id and are the voice's, rule 3b still holds, the receipts are the expected items'
        segments, chunks and stamps, and no chunk of those items differs from the derivation of its
        speakers over the stored segments."""
        listed = self.expected
        item_ids: Dict[str, int] = {}
        for natural_id, entry in sorted(listed.items()):
            if self.entity_sha256 is not None:
                digest = hashlib.sha256(entry.entity.encode("utf-8")).hexdigest()
                if digest != self.entity_sha256:
                    return False, f"{natural_id}: the entity's sha256 {digest} is not the record's"
            item = _item_id(conn, natural_id)
            found = _stored_label(conn, entry.entity)
            if item is None or found is None:
                return False, f"{natural_id}: the item or {entry.entity} has no row"
            ent, stored = found[0], found[2]
            item_ids[natural_id] = item
            _p, _o, _t, other_voice, unnamed, total = conn.execute(
                _LABELLED, {"item": item, "ent": ent, "label": entry.label, "voice": entry.voice}
            ).one()
            if not total or unnamed:
                return False, (
                    f"{natural_id} {entry.label!r}: {unnamed} of {total} segment(s) with the "
                    f"label do not carry {entry.entity}'s id"
                )
            if other_voice:
                return (
                    False,
                    f"{natural_id} {entry.label!r}: {other_voice} segment(s) of another voice",
                )
            bad = _spans_in_two_labels(conn, item, ent, entry.label, stored)
            if bad:
                return False, f"{natural_id} {entry.label!r}: {bad}"
        receipts = _this_run(conn)
        tables = {r[0] for r in receipts}
        if not tables <= {"segments", "search_chunks", "content_items"}:
            return False, f"receipts on other tables: {sorted(tables)}"
        by_item = {v: k for k, v in item_ids.items()}
        stamped = {int(r[1]["item_id"]) for r in receipts if r[0] == "content_items"}
        if stamped != set(item_ids.values()):
            return False, f"receipts stamp {sorted(stamped)}, the constants {sorted(by_item)}"
        for table, before in receipts:
            if table == "search_chunks" and before.get("item_id") not in by_item:
                return False, f"a chunk receipt of an item the constants do not name: {before}"
            if table == "segments":
                named = by_item.get(int(before.get("item_id") or 0))
                if (
                    named is None
                    or before.get("speaker_id") is not None
                    or before.get("voice_type") is not None
                    or before.get("speaker_label") != listed[named].label
                    or before.get("voice_id") != listed[named].voice
                ):
                    return False, f"a segment receipt that is not a listed NULL segment: {before}"
        drift = [
            int(r[0]) for r in conn.execute(_CHUNK_DRIFT, {"items": sorted(item_ids.values())})
        ]
        if drift:
            return (
                False,
                f"{len(drift)} chunk(s) differ from their segments' speakers (e.g. {drift[:3]})",
            )
        return True, (
            f"{len(item_ids)} listed voice(s) carry their entity on every segment of the label, "
            f"the span rule holds, {sum(1 for r in receipts if r[0] == 'segments')} segment, "
            f"{sum(1 for r in receipts if r[0] == 'search_chunks')} chunk and "
            f"{len(stamped)} item receipt(s), 0 chunk(s) off their segments"
        )


def _this_run(conn: Connection) -> List[Tuple[str, Dict[str, Any]]]:
    """``[(table, before-image)]`` of this migration's latest run."""
    mid = conn.execute(
        select(corpus_migrations.c.migration_id).where(
            corpus_migrations.c.natural_id == MIGRATION_ID
        )
    ).scalar_one_or_none()
    if mid is None:
        return []
    run = conn.execute(
        select(func.max(migration_receipts.c.run_id)).where(
            migration_receipts.c.migration_id == mid
        )
    ).scalar_one_or_none()
    rows = conn.execute(
        select(migration_receipts.c.target_table, migration_receipts.c.before).where(
            migration_receipts.c.migration_id == mid, migration_receipts.c.run_id == run
        )
    ).all()
    return [(str(r[0]), dict(r[1] or {})) for r in rows]
