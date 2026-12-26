"""0092 — one feed's quotes take the speaker GI's own rule gives them today (batch 4, rows).

In 35 served items of one feed no quote names its speaker, although each named voice's turns carry
a line-start ``Name:`` marker and the roster names those people. GI's deterministic rule
(``attribute_quote_speakers``: the last marker before a quote, when it names a roster host or
guest) credits 1,608 of their quotes today; an exclusion rule drops 31 that adjoin an unnamed voice.
The replay runs outside this repo, so the change is the measured list it produced
(``upgrade/lists/0092_quote_speakers_attributed_again.json``: item, quote and person, by natural
id), which the rows only check.

The rules, per entry, every one checked for every entry before the first write; any failure refuses
the whole run, naming the item, the quote and why:

1. the item exists and is served; the quote exists in the item and names no speaker;
2. the person exists, is a ``person`` and is its own canonical;
3. the label of the quote's start segment, and of every segment of its span, compares equal
   (``labels.comparable``) to the person's stored label; and no two listed persons of an item
   share a comparable label, so the segment write below is one person per label;
4. no segment right before the start or right after the end belongs to another voice with an
   unnamed label (NULL or ``SPEAKER_nn``) and a ``voice_type`` of NULL, ``person``, ``unidentified``
   or ``unknown`` (the exclusion rule);
5. the list file is the shipped list: its count and sha256 are :data:`EXPECTED_COUNT` and
   :data:`EXPECTED_SHA256`.

The write, each row through ``ctx.rows`` (a receipt, so undo restores it): each listed quote's
``speaker_id``; the person's id on every segment of the item (every document) whose label compares
equal to a listed person's, with no ``speaker_id`` and no ``voice_type``, as Common's GI writer
binds segments to their quotes' speakers; the item's ``search_chunks.speakers`` with the chunk
writer's ``range_speakers``, where they differ; the item's ``insight_attribution`` by the readers'
rule (``first_speakers``), row by row where it differs, as 0072 writes it; and each item stamped.
Record: ``docs/changes/0092_quote_speakers_attributed_again.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ...db.graph import _served, first_speakers
from ...db.labels import comparable
from ...db.schema import (
    content_items,
    corpus_migrations,
    entities,
    evidence,
    insight_attribution,
    insights,
    migration_receipts,
    search_chunks,
    segments,
)
from ...db.search_chunks_writer import range_speakers
from ...db.viewer import Viewer
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0092_quote_speakers_attributed_again"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: What apply and verify hold the list file to: the record's 1,577 entries, measured on
#: rhx_clone_rebuild4, by count and the sha256 of :func:`entries_sha256`.
EXPECTED_COUNT = 1577
EXPECTED_SHA256 = "0c5d187be04ffb260bd729e0bec25c519226c4c258046dfb7a9dfcea72eda2b4"

_UNNAMED = re.compile(r"SPEAKER_\d+")
#: The voice types of a neighbour that may be a person speaking (rule 4).
_PERSON_LIKE = (None, "person", "unidentified", "unknown")
_WRITTEN = {"evidence", "segments", "search_chunks", "insight_attribution", "content_items"}


class Entry(NamedTuple):
    """One listed credit: the item, the quote and the person, by natural id."""

    item: str
    quote: str
    person: str


def load_list(path: Path = LIST_FILE) -> List[Entry]:
    """The measured list."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> List[Entry]:
    """The measured list from the file's bytes; a quote listed twice refuses."""
    data = json.loads(raw.decode("utf-8"))
    out: List[Entry] = []
    seen: Set[Tuple[str, str]] = set()
    for entry in data["entries"]:
        e = Entry(str(entry["item"]), str(entry["quote"]), str(entry["person"]))
        if (e.item, e.quote) in seen:
            raise RowsRefused(f"{MIGRATION_ID}: {e.item} {e.quote} is listed twice")
        seen.add((e.item, e.quote))
        out.append(e)
    return out


def entries_sha256(entries: List[Entry]) -> str:
    """The sha256 of the sorted entries, one ``item<TAB>quote<TAB>person`` line each, joined by
    newlines: what the record states and the replay script prints."""
    lines = sorted(f"{e.item}\t{e.quote}\t{e.person}" for e in entries)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def chunk_speakers(by_seq: Dict[int, Optional[int]], start: int, end: int) -> List[int]:
    """The speakers of a chunk over ``start..end``, as the chunk writer derives them."""
    return range_speakers(by_seq, start, end)


def _unnamed(label: Optional[str]) -> bool:
    return label is None or _UNNAMED.fullmatch(label) is not None


def _by_item(entries: List[Entry]) -> Dict[str, List[Entry]]:
    out: Dict[str, List[Entry]] = defaultdict(list)
    for e in entries:
        out[e.item].append(e)
    return dict(out)


class _Person(NamedTuple):
    entity_id: int
    type: str
    label: str
    canonical_id: int


def _person(conn: Connection, natural_id: str) -> Optional[_Person]:
    found = conn.execute(
        select(
            entities.c.entity_id, entities.c.type, entities.c.label, entities.c.canonical_id
        ).where(entities.c.natural_id == natural_id)
    ).one_or_none()
    if found is None:
        return None
    return _Person(int(found[0]), str(found[1]), str(found[2]), int(found[3]))


def _item(conn: Connection, natural_id: str) -> Optional[Tuple[int, bool]]:
    """``(item_id, served)`` of the item, or ``None``. Served is the visibility rule's, for the
    admin viewer: rule 1 asks whether the item is served, whatever its audience."""
    found = conn.execute(
        select(content_items.c.item_id, _served(content_items, Viewer.ADMIN)).where(
            content_items.c.natural_id == natural_id
        )
    ).one_or_none()
    return None if found is None else (int(found[0]), bool(found[1]))


def _quotes(conn: Connection, item: int) -> Dict[str, Tuple[int, int, int, int, Optional[int]]]:
    """``{natural id: (evidence_id, document_id, start_seq, end_seq, speaker_id)}``."""
    rows = conn.execute(
        select(
            evidence.c.natural_id,
            evidence.c.evidence_id,
            evidence.c.document_id,
            evidence.c.start_seq,
            evidence.c.end_seq,
            evidence.c.speaker_id,
        ).where(evidence.c.item_id == item)
    ).all()
    return {
        str(r[0]): (int(r[1]), int(r[2]), int(r[3]), int(r[4]), None if r[5] is None else int(r[5]))
        for r in rows
    }


def _segments(
    conn: Connection, item: int
) -> Dict[Tuple[int, int], Tuple[Optional[str], Optional[str], Optional[str]]]:
    """``{(document_id, seq): (voice_id, speaker_label, voice_type)}`` of the item."""
    rows = conn.execute(
        select(
            segments.c.document_id,
            segments.c.seq,
            segments.c.voice_id,
            segments.c.speaker_label,
            segments.c.voice_type,
        ).where(segments.c.item_id == item)
    ).all()
    return {(int(r[0]), int(r[1])): (r[2], r[3], r[4]) for r in rows}


def _why_not(conn: Connection, entries: List[Entry]) -> List[str]:
    """Why the entries fail rules 1 to 4 (``[]`` when they hold), one line per failure."""
    why: List[str] = []
    people: Dict[str, Optional[_Person]] = {}
    for natural_id, listed in sorted(_by_item(entries).items()):
        found = _item(conn, natural_id)
        if found is None:
            why.append(f"{natural_id}: no such item")
            continue
        item, served = found
        if not served:
            why.append(f"{natural_id}: is not served")
        quotes, segs = _quotes(conn, item), _segments(conn, item)
        labels: Dict[str, Set[int]] = defaultdict(set)
        for e in sorted(listed, key=lambda x: x.quote):
            at = f"{natural_id} {e.quote}"
            q = quotes.get(e.quote)
            if q is None:
                why.append(f"{at}: no such quote in the item")
                continue
            _eid, doc, start, end, speaker = q
            if speaker is not None:
                why.append(f"{at}: already has a speaker ({speaker})")
            if e.person not in people:
                people[e.person] = _person(conn, e.person)
            p = people[e.person]
            if p is None:
                why.append(f"{at}: no person {e.person}")
                continue
            if p.type != "person":
                why.append(f"{at}: {e.person} is not a person ({p.type})")
            if p.canonical_id != p.entity_id:
                why.append(f"{at}: {e.person} is not its own canonical")
            want = comparable(p.label)
            labels[want].add(p.entity_id)
            first = segs.get((doc, start))
            if first is None or comparable(first[1] or "") != want:
                why.append(f"{at}: the start segment's label is not {e.person}'s")
            elif any(
                (doc, s) not in segs or comparable(segs[(doc, s)][1] or "") != want
                for s in range(start, end + 1)
            ):
                why.append(f"{at}: a segment of the span has another label")
            own = None if first is None else first[0]
            for s in (start - 1, end + 1):
                n = segs.get((doc, s))
                if n and n[0] and n[0] != own and _unnamed(n[1]) and n[2] in _PERSON_LIKE:
                    why.append(f"{at}: adjoins another voice with no name (seq {s})")
        shared = sorted(k for k, ids in labels.items() if len(ids) > 1 or not k)
        if shared:
            why.append(f"{natural_id}: two listed persons of the item share a label ({shared})")
    return why


def _write_segments(ctx: RowContext, item: int, labels: Dict[str, int]) -> int:
    """Bind each unbound, untyped segment of the item whose label is a listed person's."""
    rows = ctx.conn.execute(
        select(segments.c.document_id, segments.c.seq, segments.c.speaker_label)
        .where(
            segments.c.item_id == item,
            segments.c.speaker_id.is_(None),
            segments.c.voice_type.is_(None),
            segments.c.speaker_label.is_not(None),
        )
        .order_by(segments.c.document_id, segments.c.seq)
    ).all()
    written = 0
    for doc, seq, label in rows:
        pid = labels.get(comparable(str(label)))
        if pid is not None and ctx.rows.update(
            "segments",
            {"item_id": item, "document_id": int(doc), "seq": int(seq)},
            {"speaker_id": pid},
        ):
            written += 1
    return written


def _write_chunks(ctx: RowContext, item: int) -> int:
    """Rewrite ``speakers`` of the item's chunks where the segments now say otherwise."""
    chunks = ctx.conn.execute(
        select(
            search_chunks.c.chunk_id,
            search_chunks.c.document_id,
            search_chunks.c.start_seq,
            search_chunks.c.end_seq,
            search_chunks.c.speakers,
        )
        .where(search_chunks.c.item_id == item)
        .order_by(search_chunks.c.chunk_id)
    ).all()
    by_doc: Dict[int, Dict[int, Optional[int]]] = {}
    changed = 0
    for chunk_id, doc, start, end, stored in chunks:
        if int(doc) not in by_doc:
            by_doc[int(doc)] = dict(
                ctx.conn.execute(
                    select(segments.c.seq, segments.c.speaker_id).where(
                        segments.c.item_id == item, segments.c.document_id == doc
                    )
                ).all()
            )
        want = chunk_speakers(by_doc[int(doc)], int(start), int(end))
        if want != sorted(stored or []) and ctx.rows.update(
            "search_chunks", {"chunk_id": int(chunk_id)}, {"speakers": want}
        ):
            changed += 1
    return changed


def _derived_attribution(conn: Connection, item: int) -> Dict[int, int]:
    fs = first_speakers()
    return {
        int(iid): int(pid)
        for iid, pid in conn.execute(
            select(fs.c.insight_id, fs.c.person_id)
            .select_from(fs.join(insights, insights.c.insight_id == fs.c.insight_id))
            .where(insights.c.item_id == item)
        ).all()
    }


def _stored_attribution(conn: Connection, item: int) -> Dict[int, int]:
    return {
        int(r[0]): int(r[1])
        for r in conn.execute(
            select(insight_attribution.c.insight_id, insight_attribution.c.person_id).where(
                insight_attribution.c.item_id == item
            )
        ).all()
    }


def _write_attribution(ctx: RowContext, item: int, counts: Dict[str, int]) -> int:
    """Rewrite the item's ``insight_attribution`` where the readers' rule now says otherwise."""
    found, stored = _derived_attribution(ctx.conn, item), _stored_attribution(ctx.conn, item)
    written = 0
    for iid in sorted(set(found) | set(stored)):
        before, after = stored.get(iid), found.get(iid)
        if before == after:
            continue
        if before is not None:
            ctx.rows.delete(
                "insight_attribution", {"insight_id": iid, "person_id": before}, item=item
            )
        if after is not None:
            ctx.rows.insert(
                "insight_attribution", {"insight_id": iid, "person_id": after, "item_id": item}
            )
        kind = "removed" if after is None else "added" if before is None else "changed"
        counts[f"attribution_{kind}"] += 1
        written += 1
    return written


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


class QuoteSpeakersAttributedAgainMigration(RowMigration):
    """0092: the listed quotes take their person, and segments, chunks and attribution follow."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0091.
    to_version = "2.8.42"
    description = "Credit one feed's quotes to the speaker GI's own rule gives them, by a list"

    list_file: Path = LIST_FILE
    expected_count: int = EXPECTED_COUNT
    expected_sha256: str = EXPECTED_SHA256

    def _shipped(self) -> Tuple[List[Entry], str]:
        """The list file's entries, refused unless they are the expected list (rule 5)."""
        entries = parse_list(self.list_file.read_bytes())
        digest = entries_sha256(entries)
        if len(entries) != self.expected_count or digest != self.expected_sha256:
            raise RowsRefused(
                f"{self.id}: the entries are not the shipped list ({len(entries)} in the file, "
                f"{self.expected_count} expected; sha256 {digest}, {self.expected_sha256} "
                "expected)"
            )
        return entries, digest

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Credit the listed quotes and bring the derived rows along; refused, with nothing
        written, unless the list is the shipped one and every entry holds rules 1 to 4."""
        entries, digest = self._shipped()
        refusals = _why_not(ctx.conn, entries)
        if refusals:
            raise RowsRefused(
                f"{self.id}: {len(refusals)} refusal(s), nothing written: " + "; ".join(refusals)
            )
        counts = {
            "entries": len(entries),
            "quotes": 0,
            "segments": 0,
            "chunks": 0,
            "attribution_added": 0,
            "attribution_removed": 0,
            "attribution_changed": 0,
            "refused": 0,
        }
        items: Set[int] = set()
        for natural_id, listed in sorted(_by_item(entries).items()):
            found = _item(ctx.conn, natural_id)
            if found is None:
                raise RowsRefused(f"{self.id}: {natural_id} has no row")
            item = found[0]
            quotes = _quotes(ctx.conn, item)
            labels: Dict[str, int] = {}
            for e in sorted(listed, key=lambda x: x.quote):
                p = _person(ctx.conn, e.person)
                assert p is not None
                labels[comparable(p.label)] = p.entity_id
                if ctx.rows.update(
                    "evidence", {"evidence_id": quotes[e.quote][0]}, {"speaker_id": p.entity_id}
                ):
                    counts["quotes"] += 1
            counts["segments"] += _write_segments(ctx, item, labels)
            counts["chunks"] += _write_chunks(ctx, item)
            _write_attribution(ctx, item, counts)
            # The stamp ``corpus_writer.stamp_item`` writes, through ``ctx.rows``, as 0083 stamps.
            ctx.rows.update("content_items", {"item_id": item}, {"updated_at": func.now()})
            items.add(item)
        return RowResult(
            item_ids=items,
            message=(
                f"{counts['quotes']} quote(s) of {len(items)} item(s) credited, "
                f"{counts['segments']} segment(s) bound, {counts['chunks']} chunk(s) and "
                f"{counts['attribution_added'] + counts['attribution_removed']} attribution "
                f"row(s) rewritten, as listed in {self.list_file.name} (entries sha256 {digest})"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from the rows, this run's receipts and the list file held to
        :data:`EXPECTED_COUNT` and :data:`EXPECTED_SHA256`: every listed quote carries its person;
        no unbound, untyped segment of a listed item has a listed person's label; each item's
        ``insight_attribution`` is the readers' rule over the stored rows; no chunk of the items
        is off its segments (in SQL, not with the apply's function); and the receipts are only
        the listed quotes, the items' unbound segments, chunks, attribution and stamps."""
        entries = parse_list(self.list_file.read_bytes())
        digest = entries_sha256(entries)
        if len(entries) != self.expected_count or digest != self.expected_sha256:
            return False, f"the list file's count or sha256 ({digest}) is not the expected one"
        ids: Dict[int, str] = {}
        listed_quotes: Dict[int, Set[str]] = defaultdict(set)
        item_labels: Dict[int, Set[str]] = defaultdict(set)
        for natural_id, listed in sorted(_by_item(entries).items()):
            found = _item(conn, natural_id)
            if found is None:
                return False, f"{natural_id} has no row"
            item = found[0]
            ids[item] = natural_id
            quotes = _quotes(conn, item)
            for e in listed:
                p = _person(conn, e.person)
                q = quotes.get(e.quote)
                if p is None or q is None or q[4] != p.entity_id:
                    return False, f"{natural_id} {e.quote} does not carry {e.person}"
                listed_quotes[item].add(e.quote)
                item_labels[item].add(comparable(p.label))
            left = [
                (int(r[0]), int(r[1]))
                for r in conn.execute(
                    select(segments.c.document_id, segments.c.seq, segments.c.speaker_label).where(
                        segments.c.item_id == item,
                        segments.c.speaker_id.is_(None),
                        segments.c.voice_type.is_(None),
                        segments.c.speaker_label.is_not(None),
                    )
                ).all()
                if comparable(str(r[2])) in item_labels[item]
            ]
            if left:
                return False, (
                    f"{natural_id}: {len(left)} unbound segment(s) with a listed person's label "
                    f"(e.g. {left[:3]})"
                )
            if _derived_attribution(conn, item) != _stored_attribution(conn, item):
                return False, f"{natural_id}: insight_attribution is not the readers' rule"
        drift = [int(r[0]) for r in conn.execute(_CHUNK_DRIFT, {"items": sorted(ids)})]
        if drift:
            return False, f"{len(drift)} chunk(s) differ from their segments (e.g. {drift[:3]})"
        receipts = _this_run(conn)
        tables = {r[0] for r in receipts}
        if not tables <= _WRITTEN:
            return False, f"receipts on other tables: {sorted(tables - _WRITTEN)}"
        stamped = {int(r[1]["item_id"]) for r in receipts if r[0] == "content_items"}
        if stamped != set(ids):
            return False, f"receipts stamp {sorted(stamped)}, the list {sorted(ids)}"
        for table, before, after in receipts:
            state = before or after
            item = int(state.get("item_id") or 0)
            if table == "evidence" and (
                item not in ids
                or state.get("natural_id") not in listed_quotes[item]
                or before.get("speaker_id") is not None
            ):
                return False, f"an evidence receipt that is not a listed uncredited quote: {state}"
            if table == "segments" and (
                item not in ids
                or before.get("speaker_id") is not None
                or before.get("voice_type") is not None
                or comparable(str(before.get("speaker_label") or "")) not in item_labels[item]
            ):
                return False, (
                    f"a segment receipt that is not a listed item's unbound segment: {state}"
                )
            if table in ("search_chunks", "insight_attribution") and item not in ids:
                return False, f"a receipt of an item the list does not name: {state}"
        counted = {t: sum(1 for r in receipts if r[0] == t) for t in sorted(tables)}
        return True, (
            f"{len(entries)} listed quote(s) of {len(ids)} item(s) carry their person, no listed "
            f"label is left unbound, attribution and chunks follow their rows; receipts {counted}"
        )


def _this_run(conn: Connection) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """``[(table, before-image, after-image)]`` of this migration's latest run."""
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
        select(
            migration_receipts.c.target_table,
            migration_receipts.c.before,
            migration_receipts.c.after,
        ).where(migration_receipts.c.migration_id == mid, migration_receipts.c.run_id == run)
    ).all()
    return [(str(r[0]), dict(r[1] or {}), dict(r[2] or {})) for r in rows]
