"""0094 — in two episodes, the voice that wrongly shares a host's name is unnamed (batch 4, rows).

In two served items two voices carry one host's name and person, and stored evidence (each
voice's own lines, read by a reader) shows one of them is someone else: a guest, or a second
host. The change is the shipped list (``upgrade/lists/0094_shared_name_voices_unnamed.json``, by
natural id): each voice to unname with its label and person today and the reader's evidence, and
the quotes credited to that person from the voice.

The rules, every one checked for every entry before the first write; any failure refuses the whole
run, naming the item and why:

1. the item exists and is served; the voice has one label today, the listed one, and another
   voice of the item, bound to the listed person, carries the same label (the voice that keeps
   the name);
2. every segment of the voice is bound to the listed person and carries no ``voice_type``;
3. each listed quote exists, starts in the voice and is credited to the listed person, and every
   quote that starts in the voice credited to that person is listed;
4. the list file is the shipped list: its counts and sha256 are :data:`EXPECTED_COUNTS` and
   :data:`EXPECTED_SHA256`.

The write, each row through ``ctx.rows`` (a receipt, so undo restores it): the voice's segments in
every document take the state of a voice the naming stage could not name (``speaker_label`` the
voice id, ``speaker_id`` and ``speaker_role`` NULL), and so do its turns in the ``turns`` sidecar;
the listed quotes lose their speaker; the items' ``search_chunks.speakers`` follow with the chunk
writer's ``range_speakers``, and ``insight_attribution`` the readers' rule (``first_speakers``),
row by row where they differ; each item is stamped. Record:
``docs/changes/0094_shared_name_voices_unnamed.md``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ...db.graph import _served, first_speakers
from ...db.schema import (
    content_items,
    corpus_migrations,
    entities,
    evidence,
    insight_attribution,
    insights,
    item_sidecars,
    migration_receipts,
    search_chunks,
    segments,
)
from ...db.search_chunks_writer import range_speakers
from ...db.viewer import Viewer
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0094_shared_name_voices_unnamed"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: What apply and verify hold the list file to: the record's entries, measured on
#: rhx_clone_rebuild4, by count and the sha256 of :func:`listed_sha256`.
EXPECTED_COUNTS = {"voices": 2, "quotes": 25}
EXPECTED_SHA256 = "9da931540756748debaa62a61214856241c83865365b1e71e344b68ca7fd2ff5"
_WRITTEN = {
    "evidence",
    "segments",
    "item_sidecars",
    "search_chunks",
    "insight_attribution",
    "content_items",
}


class Voice(NamedTuple):
    """A listed voice: its label and person today, and the reader's evidence."""

    item: str
    voice: str
    label: str
    entity: str
    evidence: str


class Quote(NamedTuple):
    """A listed quote and the person it is credited to today."""

    item: str
    quote: str
    credited: str


class Listed(NamedTuple):
    voices: List[Voice]
    quotes: List[Quote]


def load_list(path: Path = LIST_FILE) -> Listed:
    """The shipped list."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Listed:
    """The list from the file's bytes; a voice or a quote listed twice refuses."""
    data = json.loads(raw.decode("utf-8"))
    voices = [
        Voice(
            str(v["item"]), str(v["voice"]), str(v["label"]), str(v["entity"]), str(v["evidence"])
        )
        for v in data["voices"]
    ]
    quotes = [Quote(str(q["item"]), str(q["quote"]), str(q["credited"])) for q in data["quotes"]]
    keyed: Tuple[Tuple[str, List[Tuple[str, str]]], ...] = (
        ("voice", [(v.item, v.voice) for v in voices]),
        ("quote", [(q.item, q.quote) for q in quotes]),
    )
    for what, keys in keyed:
        twice = sorted({k for k in keys if keys.count(k) > 1})
        if twice:
            raise RowsRefused(f"{MIGRATION_ID}: a {what} is listed twice: {twice}")
    return Listed(voices, quotes)


def counts_of(listed: Listed) -> Dict[str, int]:
    """The list's counts, as :data:`EXPECTED_COUNTS` holds them."""
    return {"voices": len(listed.voices), "quotes": len(listed.quotes)}


def listed_sha256(listed: Listed) -> str:
    """The sha256 of the sorted entries, one tab-separated line each (the kind first), joined by
    newlines."""
    lines = [
        "\t".join(["voice", v.item, v.voice, v.label, v.entity, v.evidence]) for v in listed.voices
    ] + [f"quote\t{q.item}\t{q.quote}\t{q.credited}" for q in listed.quotes]
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def chunk_speakers(by_seq: Dict[int, Optional[int]], start: int, end: int) -> List[int]:
    """The speakers of a chunk over ``start..end``, as the chunk writer derives them."""
    return range_speakers(by_seq, start, end)


def _items(listed: Listed) -> List[str]:
    return sorted({v.item for v in listed.voices} | {q.item for q in listed.quotes})


def _entity_id(conn: Connection, natural_id: str) -> Optional[int]:
    found = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    return None if found is None else int(found)


def _item(conn: Connection, natural_id: str) -> Optional[Tuple[int, bool]]:
    """``(item_id, served)`` of the item, or ``None``. Served is the visibility rule's, for the
    admin viewer: rule 1 asks whether the item is served, whatever its audience."""
    found = conn.execute(
        select(content_items.c.item_id, _served(content_items, Viewer.ADMIN)).where(
            content_items.c.natural_id == natural_id
        )
    ).one_or_none()
    return None if found is None else (int(found[0]), bool(found[1]))


def _voice_states(conn: Connection, item: int, voice: str) -> Set[Tuple[Any, Any, Any]]:
    """The distinct ``(speaker_label, speaker_role, speaker_id)`` of the voice's segments."""
    return {
        (r[0], r[1], None if r[2] is None else int(r[2]))
        for r in conn.execute(
            select(segments.c.speaker_label, segments.c.speaker_role, segments.c.speaker_id)
            .where(segments.c.item_id == item, segments.c.voice_id == voice)
            .distinct()
        ).all()
    }


def _keeper(conn: Connection, item: int, voice: str, label: str, person: int) -> bool:
    """Whether another voice of the item carries the label and is bound to the person."""
    return (
        conn.execute(
            select(func.count()).where(
                segments.c.item_id == item,
                segments.c.voice_id != voice,
                segments.c.speaker_label == label,
                segments.c.speaker_id == person,
            )
        ).scalar_one()
        > 0
    )


def _starting_in(conn: Connection, item: int, voice: str) -> Dict[str, Optional[int]]:
    """``{natural id: speaker_id}`` of the item's quotes whose start segment is in the voice."""
    return {
        str(r[0]): None if r[1] is None else int(r[1])
        for r in conn.execute(
            select(evidence.c.natural_id, evidence.c.speaker_id)
            .select_from(
                evidence.join(
                    segments,
                    (segments.c.item_id == evidence.c.item_id)
                    & (segments.c.document_id == evidence.c.document_id)
                    & (segments.c.seq == evidence.c.start_seq),
                )
            )
            .where(evidence.c.item_id == item, segments.c.voice_id == voice)
        ).all()
    }


def _why_not(conn: Connection, listed: Listed) -> List[str]:
    """Why the list fails rules 1 to 3 (``[]`` when they hold), one line per failure."""
    why: List[str] = []
    found: Dict[str, int] = {}
    for natural_id in _items(listed):
        got = _item(conn, natural_id)
        if got is None:
            why.append(f"{natural_id}: no such item")
            continue
        found[natural_id] = got[0]
        if not got[1]:
            why.append(f"{natural_id}: is not served")
    return why + _voices_why(conn, listed, found) + _quotes_why(conn, listed, found)


def _voices_why(conn: Connection, listed: Listed, found: Dict[str, int]) -> List[str]:
    """Rules 1 (the label and the voice that keeps it) and 2 for each listed voice."""
    why: List[str] = []
    for v in listed.voices:
        item, person = found.get(v.item), _entity_id(conn, v.entity)
        if item is None:
            continue
        at = f"{v.item} {v.voice}"
        if person is None:
            why.append(f"{at}: no entity {v.entity}")
            continue
        state = _voice_states(conn, item, v.voice)
        labels = {s[0] for s in state}
        if labels != {v.label}:
            why.append(f"{at}: its label is not the listed one ({len(labels)} found)")
        if {s[2] for s in state} != {person}:
            why.append(f"{at}: a segment is not bound to {v.entity}")
        if not _keeper(conn, item, v.voice, v.label, person):
            why.append(f"{at}: no other voice keeps the label bound to {v.entity}")
        typed = conn.execute(
            select(func.count()).where(
                segments.c.item_id == item,
                segments.c.voice_id == v.voice,
                segments.c.voice_type.is_not(None),
            )
        ).scalar_one()
        if typed:
            why.append(f"{at}: {typed} segment(s) carry a voice_type")
    return why


def _quotes_why(conn: Connection, listed: Listed, found: Dict[str, int]) -> List[str]:
    """Rule 3 for each listed voice's quotes."""
    why: List[str] = []
    for v in listed.voices:
        item, person = found.get(v.item), _entity_id(conn, v.entity)
        if item is None or person is None:
            continue
        starting = _starting_in(conn, item, v.voice)
        mine = {q.quote: q for q in listed.quotes if q.item == v.item}
        stored = {
            str(r[0]): None if r[1] is None else int(r[1])
            for r in conn.execute(
                select(evidence.c.natural_id, evidence.c.speaker_id).where(
                    evidence.c.item_id == item
                )
            ).all()
        }
        for quote, q in sorted(mine.items()):
            at = f"{v.item} {quote}"
            if quote not in stored:
                why.append(f"{at}: no such quote in the item")
                continue
            if quote not in starting:
                why.append(f"{at}: does not start in {v.voice}")
            if stored[quote] is None or stored[quote] != _entity_id(conn, q.credited):
                why.append(f"{at}: is not credited to {q.credited} (credited to {stored[quote]})")
        for quote, speaker in sorted(starting.items()):
            if speaker == person and quote not in mine:
                why.append(
                    f"{v.item} {quote}: starts in {v.voice}, credited to {v.entity}, "
                    "and is not listed"
                )
    voiced = {v.item for v in listed.voices}
    for q in listed.quotes:
        if q.item not in voiced:
            why.append(f"{q.item} {q.quote}: its item lists no voice")
    return why


def _write_voice(ctx: RowContext, item: int, v: Voice) -> int:
    """The voice's segments in every document take an unnamed voice's state."""
    keys = ctx.conn.execute(
        select(segments.c.document_id, segments.c.seq)
        .where(segments.c.item_id == item, segments.c.voice_id == v.voice)
        .order_by(segments.c.document_id, segments.c.seq)
    ).all()
    written = 0
    for doc, seq in keys:
        if ctx.rows.update(
            "segments",
            {"item_id": item, "document_id": int(doc), "seq": int(seq)},
            {"speaker_label": v.voice, "speaker_role": None, "speaker_id": None},
        ):
            written += 1
    return written


def _write_turns(ctx: RowContext, item: int, v: Voice) -> int:
    """The voice's turns in the ``turns`` sidecar take an unnamed voice's label and role;
    returns the turns changed."""
    body = ctx.conn.execute(
        select(item_sidecars.c.body).where(
            item_sidecars.c.item_id == item, item_sidecars.c.kind == "turns"
        )
    ).scalar_one_or_none()
    if body is None:
        return 0
    after = copy.deepcopy(body)
    changed = 0
    for turn in after.get("turns") or []:
        if turn.get("speaker") != v.voice:
            continue
        if (turn.get("speaker_label"), turn.get("speaker_role")) != (v.voice, None):
            turn["speaker_label"], turn["speaker_role"] = v.voice, None
            changed += 1
    if changed:
        ctx.rows.update(
            "item_sidecars",
            {"item_id": item, "kind": "turns"},
            {"body": after, "updated_at": func.now()},
        )
    return changed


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


class SharedNameVoicesUnnamedMigration(RowMigration):
    """0094: the listed voices are unnamed, their quotes uncredited, and the derived rows
    follow."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0093.
    to_version = "2.8.44"
    description = "Unname two voices that wrongly share a host's name, by a list"

    list_file: Path = LIST_FILE
    expected_counts: Dict[str, int] = EXPECTED_COUNTS
    expected_sha256: str = EXPECTED_SHA256

    def _held(self, listed: Listed) -> Optional[str]:
        """Why the list is not the expected one (rule 4), or ``None``."""
        counts, digest = counts_of(listed), listed_sha256(listed)
        if counts != self.expected_counts or digest != self.expected_sha256:
            return (
                f"the entries are not the shipped list (counts {counts}, {self.expected_counts} "
                f"expected; sha256 {digest}, {self.expected_sha256} expected)"
            )
        return None

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Unname the listed voices and bring the derived rows along; refused, with nothing
        written, unless the list is the shipped one and every entry holds rules 1 to 3."""
        listed = parse_list(self.list_file.read_bytes())
        held = self._held(listed)
        if held:
            raise RowsRefused(f"{self.id}: {held}")
        refusals = _why_not(ctx.conn, listed)
        if refusals:
            raise RowsRefused(
                f"{self.id}: {len(refusals)} refusal(s), nothing written: " + "; ".join(refusals)
            )
        counts = {
            "voices": 0,
            "segments": 0,
            "turns": 0,
            "quotes": 0,
            "chunks": 0,
            "attribution_added": 0,
            "attribution_removed": 0,
            "attribution_changed": 0,
            "refused": 0,
        }
        ids: Dict[str, int] = {}
        for natural_id in _items(listed):
            got = _item(ctx.conn, natural_id)
            if got is None:
                raise RowsRefused(f"{self.id}: {natural_id} has no row")
            ids[natural_id] = got[0]
        for v in listed.voices:
            counts["segments"] += _write_voice(ctx, ids[v.item], v)
            counts["turns"] += _write_turns(ctx, ids[v.item], v)
            counts["voices"] += 1
        for q in sorted(listed.quotes):
            quote = ctx.conn.execute(
                select(evidence.c.evidence_id).where(
                    evidence.c.item_id == ids[q.item], evidence.c.natural_id == q.quote
                )
            ).scalar_one()
            if ctx.rows.update("evidence", {"evidence_id": int(quote)}, {"speaker_id": None}):
                counts["quotes"] += 1
        for natural_id in sorted(ids):
            item = ids[natural_id]
            counts["chunks"] += _write_chunks(ctx, item)
            _write_attribution(ctx, item, counts)
            # The stamp ``corpus_writer.stamp_item`` writes, through ``ctx.rows``, as 0083 stamps.
            ctx.rows.update("content_items", {"item_id": item}, {"updated_at": func.now()})
        return RowResult(
            item_ids=set(ids.values()),
            message=(
                f"{counts['voices']} voice(s) of {len(ids)} item(s) unnamed: "
                f"{counts['segments']} segment(s), {counts['turns']} turn(s), "
                f"{counts['quotes']} quote(s) uncredited, {counts['chunks']} chunk(s) rewritten, "
                f"as listed in {self.list_file.name} (sha256 {listed_sha256(listed)})"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from the rows, this run's receipts and the list file held to
        :data:`EXPECTED_COUNTS` and :data:`EXPECTED_SHA256`: each voice's segments and turns are
        an unnamed voice's; the voice that keeps the name still carries it; every listed quote has
        no speaker; each item's ``insight_attribution`` is the readers' rule; no chunk of the items
        is off its segments (in SQL, not with the apply's function); and the receipts are only of
        the rows the list names."""
        listed = parse_list(self.list_file.read_bytes())
        held = self._held(listed)
        if held:
            return False, f"the list file's counts or sha256 are not the expected ones: {held}"
        ids: Dict[str, int] = {}
        for natural_id in _items(listed):
            got = _item(conn, natural_id)
            if got is None:
                return False, f"{natural_id} has no row"
            ids[natural_id] = got[0]
        for v in listed.voices:
            item, person = ids[v.item], _entity_id(conn, v.entity)
            if _voice_states(conn, item, v.voice) != {(v.voice, None, None)}:
                return False, f"{v.item} {v.voice}: the voice still carries a name, role or person"
            if person is None or not _keeper(conn, item, v.voice, v.label, person):
                return (
                    False,
                    f"{v.item} {v.voice}: no other voice keeps the label bound to {v.entity}",
                )
            body = conn.execute(
                select(item_sidecars.c.body).where(
                    item_sidecars.c.item_id == item, item_sidecars.c.kind == "turns"
                )
            ).scalar_one_or_none()
            off = [
                t.get("turn_id")
                for t in (body or {}).get("turns") or []
                if t.get("speaker") == v.voice
                and (t.get("speaker_label"), t.get("speaker_role")) != (v.voice, None)
            ]
            if off:
                return False, f"{v.item} {v.voice}: {len(off)} turn(s) still named {off[:3]}"
        for q in listed.quotes:
            speaker = conn.execute(
                select(evidence.c.speaker_id).where(
                    evidence.c.item_id == ids[q.item], evidence.c.natural_id == q.quote
                )
            ).one_or_none()
            if speaker is None or speaker[0] is not None:
                return False, f"{q.item} {q.quote} still carries a speaker"
        for natural_id, item in sorted(ids.items()):
            if _derived_attribution(conn, item) != _stored_attribution(conn, item):
                return False, f"{natural_id}: insight_attribution is not the readers' rule"
        drift = [int(r[0]) for r in conn.execute(_CHUNK_DRIFT, {"items": sorted(ids.values())})]
        if drift:
            return False, f"{len(drift)} chunk(s) differ from their segments (e.g. {drift[:3]})"
        return self._receipts_hold(conn, listed, ids)

    def _receipts_hold(
        self, conn: Connection, listed: Listed, ids: Dict[str, int]
    ) -> Tuple[bool, str]:
        receipts = _this_run(conn)
        tables = {r[0] for r in receipts}
        if not tables <= _WRITTEN:
            return False, f"receipts on other tables: {sorted(tables - _WRITTEN)}"
        items = set(ids.values())
        stamped = {int(r[1]["item_id"]) for r in receipts if r[0] == "content_items"}
        if stamped != items:
            return False, f"receipts stamp {sorted(stamped)}, the list {sorted(items)}"
        quotes = {(ids[q.item], q.quote) for q in listed.quotes}
        voices = {(ids[v.item], v.voice) for v in listed.voices}
        for table, before, after in receipts:
            state = before or after
            item = int(state.get("item_id") or 0)
            if table == "evidence" and (item, state.get("natural_id")) not in quotes:
                return False, f"an evidence receipt that is not a listed quote's: {state}"
            if table == "segments" and (item, state.get("voice_id")) not in voices:
                return False, f"a segment receipt that is not a listed voice's: {state}"
            if table == "item_sidecars" and (item not in items or state.get("kind") != "turns"):
                return False, f"a sidecar receipt that is not a listed item's turns: {state}"
            if table in ("search_chunks", "insight_attribution") and item not in items:
                return False, f"a receipt of an item the list does not name: {state}"
        counted = {t: sum(1 for r in receipts if r[0] == t) for t in sorted(tables)}
        return True, (
            f"{len(listed.voices)} voice(s) of {len(ids)} item(s) are unnamed and "
            f"{len(listed.quotes)} quote(s) uncredited; attribution and chunks follow their "
            f"rows; receipts {counted}"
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
