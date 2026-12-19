"""0083 — a segment whose label is its speaker's stored label takes that speaker (batch 3, rows).

Common's GI row writer sets ``segments.speaker_id`` only where a segment's ``speaker_label`` equals
the name the GI file gives the speaker. Where the GI spells the name another way (GI "David", the
entity's label "David Tizzard"), or names two ids of one person alike, the segments stay unnamed
while the item's ``evidence`` names the entity. The GI names are not in the rows, so the change is
a measured list (``upgrade/lists/0083_segment_speakers_by_stored_label.json``: item, segment label,
entity, and the ``basis`` of the entry), which the rows only check.

The rules, per entry, every one checked for every entry before the first write; any failure refuses
the whole run, naming the item, the label and why:

1. the item exists; the entity exists, is a ``person`` and is its own canonical; for a
   ``stored_label`` entry its label is the listed label byte for byte;
2. the entity, or an entity whose canonical it is, is the speaker of one of the item's ``evidence``
   rows;
3. no other evidence speaker of the item has the listed label or the entity's label; for a
   ``canonical_twin`` "other" is an entity that does not resolve to the listed one, at least two
   evidence speakers resolve to it and at least one of them has the listed label;
3b. for a ``hand_confirmed`` or ``canonical_twin`` entry the rows' own tie between the label and
   the person: at least one evidence span of the entity (of what resolves to it), and none of them
   covers a segment with another label;
4. at least one segment has the label with no ``speaker_id`` and no ``voice_type``; none with the
   label carries another ``speaker_id`` or any ``voice_type``;
5. the list file is the shipped list: its entries are exactly :data:`EXPECTED`.

The write: the entity's id on every such segment (every document of the item), each through
``ctx.rows`` (a receipt, so undo restores NULL); then ``search_chunks.speakers`` of the chunks of
the documents written, recomputed as ``db/search_chunks_writer`` derives it (the sorted distinct
non-NULL ``speaker_id`` over the chunk's seq range) and written where it differs; then each item
stamped, as 0081 stamps. Undo restores the receipts. Record:
``docs/wip/changes/0083_segment_speakers_by_stored_label.md``.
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
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0083_segment_speakers_by_stored_label"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

STORED_LABEL = "stored_label"
HAND_CONFIRMED = "hand_confirmed"
CANONICAL_TWIN = "canonical_twin"
BASES = (STORED_LABEL, HAND_CONFIRMED, CANONICAL_TWIN)


class Entry(NamedTuple):
    """One listed entry: the segment label, the entity's natural id, and why they are one."""

    label: str
    entity: str
    basis: str


#: ``{item natural id: entry}``.
Listed = Dict[str, Entry]

#: What verify checks the run against, written here and not read from the list file apply reads:
#: the eight entries of the record's §4, read on c_rc_walk. Items and entities are named by their
#: natural ids, never the dump's integer ids.
EXPECTED: Listed = {
    "cbd19afe-4f0a-4c12-82b4-dd79afd8d5a5": Entry(
        "David Tizzard", "person:david-tizzard", STORED_LABEL
    ),
    "0f5fa6cc-9139-43f1-98fc-34b28f9e12c2": Entry(
        "João Jaroszynski Silva", "person:joao-jaroszynski-silva", STORED_LABEL
    ),
    "ad9a591b-bcaa-40e6-8a1c-353e1bbb0704": Entry(
        "Tatiana Teixeira", "person:tatiana-teixeira", HAND_CONFIRMED
    ),
    "https://iono.fm/e/1732633": Entry(
        "Dr Carla Mitchell", "person:carla-mitchell", HAND_CONFIRMED
    ),
    "01a1c6f7-44d3-7eaf-95ea-cb9de51baff2": Entry(
        "swyx", "person:unresolved-swyx-01a1c6f7-44d3-7eaf-95ea-cb9de51baff2", HAND_CONFIRMED
    ),
    "1_2766140": Entry("Yushan", "person:yushan", CANONICAL_TWIN),
    "43627a93-796f-4805-89ae-76c7bed4997d": Entry(
        "Amanda Aronczyk", "person:amanda-aronchik", CANONICAL_TWIN
    ),
    "84e80865-2556-470a-9f62-d1106c5aede6": Entry("Jeff Guo", "person:jeff-guo", CANONICAL_TWIN),
}


def load_list(path: Path = LIST_FILE) -> Listed:
    """The measured list, ``{item: entry}``."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Listed:
    """The measured list from the file's bytes, so a caller can hash exactly what it parsed. Other
    fields of an entry (``operator_accepted``) are the record's, not the rule's."""
    data = json.loads(raw.decode("utf-8"))
    out: Listed = {}
    for entry in data["entries"]:
        item = str(entry["item"])
        if item in out:
            raise RowsRefused(f"{MIGRATION_ID}: {item} is listed twice")
        basis = str(entry["basis"])
        if basis not in BASES:
            raise RowsRefused(f"{MIGRATION_ID}: {item}: basis {basis!r} is none of {BASES}")
        out[item] = Entry(str(entry["label"]), str(entry["entity"]), basis)
    return out


def chunk_speakers(by_seq: Dict[int, Optional[int]], start: int, end: int) -> List[int]:
    """The speakers of a chunk over ``start..end``: the sorted distinct non-NULL ids, as
    ``search_chunks_writer.document_chunk_rows`` derives them."""
    return sorted({s for q in range(start, end + 1) if (s := by_seq.get(q)) is not None})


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
               AND g.speaker_label IS DISTINCT FROM :label))
    FROM corpus.evidence v JOIN corpus.entities x ON x.entity_id = v.speaker_id
    WHERE v.item_id = :item AND (x.entity_id = :ent OR x.canonical_id = :ent)
    """)

_LABELLED = text("""
    SELECT count(*) FILTER (WHERE speaker_id IS NULL AND voice_type IS NULL),
           count(*) FILTER (WHERE speaker_id IS NOT NULL AND speaker_id <> :ent),
           count(*) FILTER (WHERE voice_type IS NOT NULL),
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


def _spans_inside_label(conn: Connection, item: int, ent: int, label: str) -> str:
    """Why the entity's evidence spans do not tie it to the label (rule 3b); ``""`` when they do."""
    spans, other = conn.execute(_SPANS, {"item": item, "ent": ent, "label": label}).one()
    if not spans:
        return "span rule: no evidence span of the entity in the item"
    if other:
        return f"span rule: {other} of {spans} evidence span(s) cover a segment with another label"
    return ""


def _why_not(conn: Connection, natural_id: str, entry: Entry) -> List[str]:
    """Why ``entry`` fails rules 1 to 4 (``[]`` when it holds)."""
    item = _item_id(conn, natural_id)
    if item is None:
        return ["no such item"]
    found = conn.execute(
        select(
            entities.c.entity_id, entities.c.type, entities.c.label, entities.c.canonical_id
        ).where(entities.c.natural_id == entry.entity)
    ).one_or_none()
    if found is None:
        return [f"no entity {entry.entity}"]
    ent, kind, stored, canonical = int(found[0]), str(found[1]), str(found[2]), int(found[3])
    why: List[str] = []
    if kind != "person":
        why.append(f"{entry.entity} is not a person ({kind})")
    if canonical != ent:
        why.append(f"{entry.entity} is not its own canonical")
    if entry.basis == STORED_LABEL and stored != entry.label:
        why.append(f"{entry.entity}'s stored label {stored!r} is not the listed label")
    if why:
        return why
    speakers = [
        _Ent(int(r[0]), str(r[1]), int(r[2]))
        for r in conn.execute(_EVIDENCE_SPEAKERS, {"item": item})
    ]
    resolving = [s for s in speakers if s.canonical_id == ent]
    if not resolving:
        why.append(f"no evidence row of the item names {entry.entity} or what resolves to it")
    names = {entry.label, stored}
    if entry.basis == CANONICAL_TWIN:
        others = [s for s in speakers if s.canonical_id != ent and s.label in names]
        if len(resolving) < 2:
            why.append(f"twin rule: {len(resolving)} evidence speaker(s) resolve to {entry.entity}")
        if not any(s.label == entry.label for s in speakers):
            why.append("twin rule: no evidence speaker holds the listed label")
    else:
        others = [s for s in speakers if s.entity_id != ent and s.label in names]
    if others:
        why.append(
            f"another entity speaks in the item's evidence with the label: "
            f"{sorted(s.entity_id for s in others)}"
        )
    if entry.basis != STORED_LABEL:
        bad = _spans_inside_label(conn, item, ent, entry.label)
        if bad:
            why.append(bad)
    pending, other_id, typed, _unnamed, _all = conn.execute(
        _LABELLED, {"item": item, "ent": ent, "label": entry.label}
    ).one()
    if not pending:
        why.append("no segment with the label has no speaker_id and no voice_type")
    if other_id:
        why.append(f"{other_id} segment(s) with the label already carry another speaker_id")
    if typed:
        why.append(f"{typed} segment(s) with the label have a voice_type")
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
            ("label, entity or basis not the expected one", other),
        )
        if ids
    ]
    return "; ".join(parts)


class SegmentSpeakersByStoredLabelMigration(RowMigration):
    """0083: a listed segment label takes its speaker's id, and the chunks' speakers follow."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0081.
    to_version = "2.8.33"
    description = "Name each listed item's segments of one label by the label's person"

    list_file: Path = LIST_FILE
    expected: Listed = EXPECTED

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Name the listed segments; refused, with nothing written, unless every entry holds
        rules 1 to 4 and the list file is the expected list (rule 5)."""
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
            # receipt and undo restores it, as 0072, 0073, 0080 and 0081 stamp.
            ctx.rows.update("content_items", {"item_id": item}, {"updated_at": func.now()})
        return RowResult(
            item_ids=items,
            message=(
                f"{counts['segments']} segment(s) of {counts['entries']} listed label(s) named, "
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
        the list file apply reads), sharing no code with the apply's selection or write: every
        expected label's segments carry the entity's id, rule 3b still holds, the receipts are the
        expected items' segments, chunks and stamps, and no chunk of those items differs from the
        derivation of its speakers over the stored segments."""
        listed = self.expected
        item_ids: Dict[str, int] = {}
        for natural_id, entry in sorted(listed.items()):
            item = _item_id(conn, natural_id)
            ent = conn.execute(
                select(entities.c.entity_id).where(entities.c.natural_id == entry.entity)
            ).scalar_one_or_none()
            if item is None or ent is None:
                return False, f"{natural_id}: the item or {entry.entity} has no row"
            item_ids[natural_id] = item
            _p, _o, _t, unnamed, total = conn.execute(
                _LABELLED, {"item": item, "ent": int(ent), "label": entry.label}
            ).one()
            if not total or unnamed:
                return False, (
                    f"{natural_id} {entry.label!r}: {unnamed} of {total} segment(s) with the "
                    f"label do not carry {entry.entity}'s id"
                )
            if entry.basis != STORED_LABEL:
                bad = _spans_inside_label(conn, item, int(ent), entry.label)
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
            f"{len(item_ids)} listed label(s) carry their entity on every segment, the span rule "
            f"holds, {sum(1 for r in receipts if r[0] == 'segments')} segment, "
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
