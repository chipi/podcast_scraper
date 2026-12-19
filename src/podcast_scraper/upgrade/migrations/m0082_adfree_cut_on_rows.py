"""0082 — the ad cut 0030 measures as missing, applied to the served ad-free rows (batch 3, rows).

Common's 0030 re-runs today's ad cut on each served episode's stored raw text; 150 episodes on
``c_rc_walk`` hold ad-free text that predates the German pattern row, so their German ad reads were
not cut. After the cut-over the corpus is served from rows, so a file rerun changes no served byte;
this migration applies the cut to the ad-free document's rows as they are (they lead the files on
two items, 0072 and 0080). Record: ``docs/wip/changes/0082_adfree_cut_on_rows.md``.

Per listed item (``upgrade/lists/0082_adfree_cut_on_rows.json``), the cut is the
``adfree_cut_from_rows`` stage hook's answer on the raw document's rows, which public cannot
hold (ADR-170): the raw segments it keeps, and the ad map. An ad-free segment is dropped when
its ``(start_ms, end_ms, body)`` is not that of a kept raw one; the run refuses unless the dropped
seqs are the listed ones.
The kept segments are re-rendered the way rows hold the screenplay (the first ``Label: body``, a
same-label continuation a space, a new turn ``\\nLabel: body``, the document's final newline on its
new last segment), renumbered 0..n-1 (a seq is part of the key, so a moved segment is deleted and
inserted), and every surface built from them follows: the document (corrected in place), its
evidence and search chunks (offsets and seqs; a chunk spanning a cut keeps its id and takes the
range of its first and last kept segment), its ad map, the KG pairs found only in the cut text, and
the names of those entities in the ``context`` and ``bridge`` sidecars. Evidence reaching a dropped
segment refuses the run. Undo restores the receipts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ... import stage_hooks
from ...db.schema import (
    content_items,
    corpus_migrations,
    entities,
    item_entities,
    migration_receipts,
    segments,
)
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0082_adfree_cut_on_rows"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: What verify checks the run against, written here and not read from the apply's inputs: the
#: sha256 of the shipped list file's bytes, its item count and the receipts per table (record §4,
#: read on c_rc_walk).
LIST_SHA256 = "3f5c022f11e5796e6ea4e7b88e9b4937c73c9648f5ba89ccf9ed6210639c8632"
EXPECTED_ITEMS = 150
EXPECTED_RECEIPTS: Dict[str, int] = {
    "segments": 216118,
    "evidence": 10178,
    "search_chunks": 3837,
    "documents": 150,
    "podcast_ad_maps": 150,
    "item_sidecars": 49,
    "item_nodes": 39,
    "item_entities": 39,
    "content_items": 150,
}

PREFIX = re.compile(r"^\n?([^\n:]{1,80}): ")

#: ``(item natural id, listed ad-free sha256, listed dropped seqs)``.
Listed = Tuple[str, str, List[int]]
#: ``(item natural id, entity natural id)``.
Pair = Tuple[str, str]


def parse_list(raw: bytes) -> Tuple[List[Listed], List[Pair]]:
    """The measured list from the file's bytes, items in natural-id order."""
    data = json.loads(raw.decode("utf-8"))
    items: Dict[str, Listed] = {}
    for entry in data["items"]:
        natural = str(entry["item"])
        if natural in items:
            raise RowsRefused(f"{MIGRATION_ID}: {natural} is listed twice")
        items[natural] = (
            natural,
            str(entry["adfree_sha256"]),
            sorted(int(s) for s in entry["dropped_seqs"]),
        )
    pairs: List[Pair] = []
    for entry in data["kg_removed"]:
        pair = (str(entry["item"]), str(entry["entity"]))
        if pair in pairs:
            raise RowsRefused(f"{MIGRATION_ID}: {pair[1]} is listed twice for {pair[0]}")
        if pair[0] not in items:
            raise RowsRefused(f"{MIGRATION_ID}: {pair[0]} removes a node but is not a listed item")
        pairs.append(pair)
    return [items[n] for n in sorted(items)], sorted(pairs)


def body_sha256(texts: Sequence[str]) -> str:
    """A document's ``body_sha256``: the sha256 of its joined segment text."""
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


def _labels_and_bodies(texts: Sequence[str]) -> Tuple[List[Optional[str]], List[str]]:
    """Each segment's turn label and its text without the screenplay prefix; a segment that does
    not open a turn takes the label before it."""
    labels: List[Optional[str]] = []
    bodies: List[str] = []
    for i, t in enumerate(texts):
        m = PREFIX.match(t)
        if m and (i == 0 or t.startswith("\n")):
            labels.append(m.group(1))
            bodies.append(t[m.end() :])
        else:
            labels.append(labels[-1] if labels else None)
            bodies.append(t[1:] if t.startswith(" ") else t)
    return labels, bodies


class _Cut:
    """One document's kept segments, re-rendered: each kept old seq's new seq, new character start,
    new text and the change in its length."""

    def __init__(self, who: str, texts: Sequence[str], dropped: Set[int]) -> None:
        labels, bodies = _labels_and_bodies(texts)
        self.old = list(texts)
        self.dropped = dropped
        self.new_text: List[str] = []
        self.delta: List[int] = []
        self.new_seq: Dict[int, int] = {}
        self.new_start: Dict[int, int] = {}
        prev: Optional[int] = None
        pos = 0
        for i, old in enumerate(texts):
            if i in dropped:
                continue
            if labels[i] is None:
                raise RowsRefused(f"{who}: segment {i} has no turn label to render")
            if prev is None:
                new = f"{labels[i]}: {bodies[i]}"
            elif labels[prev] == labels[i]:
                new = f" {bodies[i]}"
            else:
                new = f"\n{labels[i]}: {bodies[i]}"
            self.new_seq[i] = len(self.new_text)
            self.new_start[i] = pos
            pos += len(new)
            self.new_text.append(new)
            self.delta.append(len(new) - len(old))
            prev = i
        if not self.new_text:
            raise RowsRefused(f"{who}: the cut leaves no segment")
        # The final newline rides on the last segment. Appended, so offsets inside that segment
        # and its delta do not move.
        if texts[-1].endswith("\n") and not self.new_text[-1].endswith("\n"):
            self.new_text[-1] += "\n"
        self.joined = "".join(self.new_text)

    def text_of(self, old: int) -> str:
        return self.new_text[self.new_seq[old]]

    def delta_of(self, old: int) -> int:
        return self.delta[self.new_seq[old]]

    def offsets(self, ss: int, so: int, es: int, eo: int) -> Tuple[int, int]:
        """The character span of a segment-relative one, in the new text."""
        return (
            self.new_start[ss] + so + self.delta_of(ss),
            self.new_start[es] + eo + self.delta_of(es),
        )


def _strings_without(values: Any, labels: Set[str]) -> Any:
    if not isinstance(values, list):
        return values
    return [v for v in values if not (isinstance(v, str) and v.casefold() in labels)]


def _context_without(body: Mapping[str, Any], labels: Set[str]) -> Dict[str, Any]:
    """A ``context`` body without the removed entities' names in its people and company lists;
    nothing else moves."""
    out = copy.deepcopy(dict(body))
    basic = out.get("basic")
    if isinstance(basic, dict):
        for key in ("hosts", "guests"):
            if key in basic:
                basic[key] = _strings_without(basic[key], labels)
    for key in ("people", "companies"):
        if key in out:
            out[key] = _strings_without(out[key], labels)
    return out


def _bridge_without(body: Mapping[str, Any], ids: Set[str]) -> Dict[str, Any]:
    """A ``bridge`` body without the identities of the removed entities (0030's rule)."""
    out = copy.deepcopy(dict(body))
    if isinstance(out.get("identities"), list):
        out["identities"] = [
            i for i in out["identities"] if not (isinstance(i, dict) and i.get("id") in ids)
        ]
    return out


_SERVED = text("""
    SELECT d.document_id, d.body_sha256 FROM corpus.documents d
    WHERE d.item_id = :item AND d.kind = 'transcript' AND d.variant = :variant
      AND NOT EXISTS (SELECT 1 FROM corpus.documents s WHERE s.supersedes_id = d.document_id)
    """)


class AdfreeCutOnRowsMigration(RowMigration):
    """0082: today's ad cut, applied to the served ad-free rows of the listed items."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0081.
    to_version = "2.8.32"
    description = "Apply today's ad cut to the served ad-free rows of the listed episodes"

    list_file: Path = LIST_FILE
    list_sha256: str = LIST_SHA256
    expected_items: int = EXPECTED_ITEMS
    expected_receipts: Dict[str, int] = EXPECTED_RECEIPTS

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Cut every listed item's ad-free document; refused, writing nothing, on the first item
        whose rows are not the list's or whose cut is not."""
        raw = self.list_file.read_bytes()
        items, pairs = parse_list(raw)
        if not stage_hooks.provides_adfree_cut_from_rows():
            raise RowsRefused(f"{self.id}: no loaded stage owns the adfree_cut_from_rows hook")
        counts = dict.fromkeys(
            (
                "segments_deleted",
                "segments_reinserted",
                "segments_text_updated",
                "documents_corrected",
                "evidence_moved",
                "chunks_rebounded",
                "chunks_moved",
                "chunks_deleted",
                "chunks_start_in_removed_prefix",
                "admaps",
                "item_nodes",
                "item_entities",
                "context",
                "bridge",
            ),
            0,
        )
        done: Set[int] = set()
        for natural, sha, dropped in items:
            removed = [e for i, e in pairs if i == natural]
            done.add(_ItemCut(self.id, ctx, natural, sha, dropped, removed, counts).run())
        return RowResult(
            item_ids=done,
            message=(
                f"{len(done)} ad-free document(s) cut, as listed in {self.list_file.name} "
                f"sha256 {hashlib.sha256(raw).hexdigest()}"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from this run's receipts and the constants above (not the
        apply's inputs), sharing no code with its cut: the list read is the measured one, the
        receipts per table are the expected ones, and each corrected document's segments are seq
        0..n-1 whose joined text is its ``body_sha256``, with every evidence row slicing to its
        text and every evidence and chunk range inside the document."""
        if hashlib.sha256(self.list_file.read_bytes()).hexdigest() != self.list_sha256:
            return False, f"the list file read is not the measured one ({self.list_sha256})"
        mid = conn.execute(
            select(corpus_migrations.c.migration_id).where(
                corpus_migrations.c.natural_id == MIGRATION_ID
            )
        ).scalar_one_or_none()
        run = conn.execute(
            select(func.max(migration_receipts.c.run_id)).where(
                migration_receipts.c.migration_id == mid
            )
        ).scalar_one_or_none()
        here = (migration_receipts.c.migration_id == mid, migration_receipts.c.run_id == run)
        by_table = {
            str(r[0]): int(r[1])
            for r in conn.execute(
                select(migration_receipts.c.target_table, func.count())
                .where(*here)
                .group_by(migration_receipts.c.target_table)
            )
        }
        if by_table != self.expected_receipts:
            return False, f"receipts per table {by_table}, expected {self.expected_receipts}"
        stamped = conn.execute(
            select(func.count(func.distinct(migration_receipts.c.target_key))).where(
                *here, migration_receipts.c.target_table == "content_items"
            )
        ).scalar_one()
        if stamped != self.expected_items:
            return False, f"{stamped} item(s) stamped, expected {self.expected_items}"
        docs = conn.execute(
            select(migration_receipts.c.before).where(
                *here, migration_receipts.c.target_table == "documents"
            )
        ).scalars()
        bad: List[str] = []
        n_docs = 0
        for before in docs:
            n_docs += 1
            if before.get("variant") != "adfree" or before.get("kind") != "transcript":
                bad.append(f"document {before.get('document_id')}: not an ad-free transcript")
                continue
            bad.extend(_problems(conn, int(before["document_id"])))
        if bad:
            return False, f"{len(bad)} problem(s), e.g. {bad[:3]}"
        return True, f"{n_docs} document(s) hold their segments' text, evidence and chunks inside"


def _problems(conn: Connection, doc: int) -> List[str]:
    segs = conn.execute(
        text("SELECT seq, text FROM corpus.segments WHERE document_id = :d ORDER BY seq"),
        {"d": doc},
    ).all()
    if [s.seq for s in segs] != list(range(len(segs))):
        return [f"document {doc}: segment seqs are not 0..{len(segs) - 1}"]
    body = "".join(s.text for s in segs)
    out: List[str] = []
    stored = conn.execute(
        text("SELECT body_sha256 FROM corpus.documents WHERE document_id = :d"), {"d": doc}
    ).scalar_one()
    if stored != hashlib.sha256(body.encode("utf-8")).hexdigest():
        out.append(f"document {doc}: body_sha256 is not its segments'")
    last = len(segs) - 1
    for e in conn.execute(
        text(
            "SELECT evidence_id, start_seq, end_seq, char_start, char_end, text"
            " FROM corpus.evidence WHERE document_id = :d"
        ),
        {"d": doc},
    ):
        if not 0 <= e.start_seq <= e.end_seq <= last:
            out.append(f"evidence {e.evidence_id}: its seqs leave 0..{last}")
        elif e.char_start is None or body[e.char_start : e.char_end] != e.text:
            out.append(f"evidence {e.evidence_id}: not its char slice")
    for k in conn.execute(
        text(
            "SELECT chunk_id, start_seq, end_seq FROM corpus.search_chunks WHERE document_id = :d"
        ),
        {"d": doc},
    ):
        if not 0 <= k.start_seq <= k.end_seq <= last:
            out.append(f"chunk {k.chunk_id}: its seqs leave 0..{last}")
    return out


class _ItemCut:
    """One item's cut: everything is read and checked first (a refusal writes nothing for the
    item), then written in dependency order: segments, document, evidence, chunks, ad map, KG,
    sidecars, stamp."""

    def __init__(
        self,
        mid: str,
        ctx: RowContext,
        natural: str,
        listed_sha: str,
        listed_dropped: List[int],
        removed: List[str],
        counts: Dict[str, int],
    ) -> None:
        self.mid, self.ctx, self.conn, self.rows = mid, ctx, ctx.conn, ctx.rows
        self.natural, self.listed_sha, self.listed_dropped = natural, listed_sha, listed_dropped
        self.removed, self.counts = removed, counts

    def _refuse(self, why: str) -> RowsRefused:
        return RowsRefused(f"{self.mid}: {self.natural}: {why}")

    def _served(self, variant: str) -> Tuple[int, Optional[str]]:
        found = self.conn.execute(_SERVED, {"item": self.item, "variant": variant}).all()
        if len(found) != 1:
            raise self._refuse(f"{len(found)} served {variant} transcript document(s), not 1")
        return int(found[0][0]), found[0][1]

    def run(self) -> int:
        item = self.conn.execute(
            select(content_items.c.item_id).where(content_items.c.natural_id == self.natural)
        ).scalar_one_or_none()
        if item is None:
            raise self._refuse("names no item (no content_items row)")
        self.item = int(item)
        self.doc, sha = self._served("adfree")
        raw_doc, _ = self._served("raw")
        if sha != self.listed_sha:
            raise self._refuse(
                f"the ad-free document's body_sha256 {sha} is not the listed {self.listed_sha}"
            )
        kept_raw, ad_map = self._hook(raw_doc)
        self.segs = [
            dict(r)
            for r in self.conn.execute(
                select(segments)
                .where(segments.c.item_id == self.item, segments.c.document_id == self.doc)
                .order_by(segments.c.seq)
            ).mappings()
        ]
        if [s["seq"] for s in self.segs] != list(range(len(self.segs))):
            raise self._refuse("the ad-free segments are not seq 0..n-1")
        dropped = self._dropped(kept_raw)
        if dropped != self.listed_dropped:
            raise self._refuse(
                f"the cut drops {len(dropped)} ad-free segment(s) {dropped[:20]}, the list "
                f"names {len(self.listed_dropped)} {self.listed_dropped[:20]}"
            )
        self.cut = _Cut(f"{self.mid}: {self.natural}", [s["text"] for s in self.segs], set(dropped))
        evidence_plan = self._plan_evidence()
        chunk_plan = self._plan_chunks()
        kg_plan = self._plan_kg()
        self._write_segments()
        self._write_document()
        for evidence_id, values in evidence_plan:
            if self.rows.update("evidence", {"evidence_id": evidence_id}, values):
                self.counts["evidence_moved"] += 1
        self._write_chunks(chunk_plan)
        self._write_ad_map(ad_map)
        self._write_kg(kg_plan)
        self._write_sidecars(kg_plan)
        self.rows.update("content_items", {"item_id": self.item}, {"updated_at": func.now()})
        return self.item

    # -- the cut

    def _hook(self, raw_doc: int) -> Tuple[List[int], Dict[str, Any]]:
        raw_rows = self.conn.execute(
            text(
                "SELECT seq, text, start_ms, end_ms, voice_id, speaker_label FROM corpus.segments"
                " WHERE item_id = :i AND document_id = :d ORDER BY seq"
            ),
            {"i": self.item, "d": raw_doc},
        ).all()
        if not raw_rows:
            raise self._refuse("the raw document has no segments")
        self.raw_rows = raw_rows
        answer = stage_hooks.adfree_cut_from_rows(raw_rows)
        if answer is None:
            raise self._refuse("the adfree_cut_from_rows hook gave no cut")
        kept, ad_map = answer
        known = {r.seq for r in raw_rows}
        if not set(kept) <= known or not isinstance(ad_map, dict):
            raise self._refuse("the hook's cut keeps a seq the raw document does not have")
        return list(kept), ad_map

    def _dropped(self, kept_raw: List[int]) -> List[int]:
        """The ad-free seqs whose ``(start_ms, end_ms, body)`` no kept raw segment has."""
        _, raw_bodies = _labels_and_bodies([r.text for r in self.raw_rows])
        keep = set(kept_raw)
        keys = {
            (r.start_ms, r.end_ms, raw_bodies[n].strip())
            for n, r in enumerate(self.raw_rows)
            if r.seq in keep
        }
        _, bodies = _labels_and_bodies([s["text"] for s in self.segs])
        return [
            s["seq"]
            for s, body in zip(self.segs, bodies)
            if (s["start_ms"], s["end_ms"], body.strip()) not in keys
        ]

    # -- reads that decide what is written

    def _plan_evidence(self) -> List[Tuple[int, Dict[str, Any]]]:
        cut, plan = self.cut, []
        for e in self.conn.execute(
            text(
                "SELECT evidence_id, start_seq, start_offset, end_seq, end_offset, char_start,"
                " char_end, text FROM corpus.evidence WHERE item_id = :i AND document_id = :d"
                " ORDER BY evidence_id"
            ),
            {"i": self.item, "d": self.doc},
        ):
            if any(x in cut.dropped for x in range(e.start_seq, e.end_seq + 1)):
                raise self._refuse(f"evidence {e.evidence_id} includes a dropped segment")
            cs, ce = cut.offsets(e.start_seq, e.start_offset, e.end_seq, e.end_offset)
            if cut.joined[cs:ce] != e.text:
                raise self._refuse(f"evidence {e.evidence_id} does not slice to its text after")
            now = {
                "start_seq": cut.new_seq[e.start_seq],
                "end_seq": cut.new_seq[e.end_seq],
                "start_offset": e.start_offset + cut.delta_of(e.start_seq),
                "end_offset": e.end_offset + cut.delta_of(e.end_seq),
                "char_start": cs,
                "char_end": ce,
            }
            if min(now["start_offset"], now["end_offset"]) < 0:
                raise self._refuse(f"evidence {e.evidence_id} starts inside a removed prefix")
            values = {k: v for k, v in now.items() if v != getattr(e, k)}
            if values:
                plan.append((int(e.evidence_id), values))
        return plan

    def _plan_chunks(self) -> List[Tuple[str, int, Dict[str, Any]]]:
        """``(what, chunk_id, values)``: what is ``moved``, ``rebounded`` or ``deleted``."""
        cut, plan = self.cut, []
        speaker = {s["seq"]: s["speaker_id"] for s in self.segs}
        for k in self.conn.execute(
            text(
                "SELECT chunk_id, start_seq, start_offset, end_seq, end_offset FROM"
                " corpus.search_chunks WHERE item_id = :i AND document_id = :d ORDER BY chunk_id"
            ),
            {"i": self.item, "d": self.doc},
        ):
            span = range(k.start_seq, k.end_seq + 1)
            kept = [x for x in span if x not in cut.dropped]
            values: Dict[str, Any]
            if len(kept) == len(span):
                values = {
                    "start_seq": cut.new_seq[k.start_seq],
                    "end_seq": cut.new_seq[k.end_seq],
                    "start_offset": self._chunk_start(k.start_offset + cut.delta_of(k.start_seq)),
                    "end_offset": self._chunk_end(k, k.end_offset + cut.delta_of(k.end_seq)),
                }
                plan.append(("moved", int(k.chunk_id), values))
            elif not kept:
                plan.append(("deleted", int(k.chunk_id), {}))
            else:
                first, last = kept[0], kept[-1]
                start = 0 if k.start_seq in cut.dropped else k.start_offset + cut.delta_of(first)
                end = (
                    len(cut.text_of(last))
                    if k.end_seq in cut.dropped
                    else k.end_offset + cut.delta_of(last)
                )
                values = {
                    "start_seq": cut.new_seq[first],
                    "end_seq": cut.new_seq[last],
                    "start_offset": self._chunk_start(start),
                    "end_offset": self._chunk_end(k, end),
                    "speakers": sorted({speaker[x] for x in kept if speaker[x] is not None}),
                }
                plan.append(("rebounded", int(k.chunk_id), values))
        return plan

    def _chunk_start(self, offset: int) -> int:
        # A chunk has no text to slice: one that began inside a prefix the cut removed now starts
        # where its segment starts. Counted, so the measure shows how many (record §4).
        if offset < 0:
            self.counts["chunks_start_in_removed_prefix"] += 1
            return 0
        return offset

    def _chunk_end(self, k: Any, offset: int) -> int:
        if offset < 0:
            raise self._refuse(f"chunk {k.chunk_id} ends inside a removed prefix")
        return offset

    def _plan_kg(self) -> List[Tuple[str, int, str, List[str]]]:
        """``(entity natural id, entity id, label, item_entities roles)`` per listed pair."""
        plan = []
        for natural in self.removed:
            row = self.conn.execute(
                select(entities.c.entity_id, entities.c.label).where(
                    entities.c.natural_id == natural
                )
            ).one_or_none()
            if row is None:
                raise self._refuse(f"{natural} names no entity row")
            if self.rows.get("item_nodes", item_id=self.item, entity_id=row.entity_id) is None:
                raise self._refuse(f"{natural} has no item_nodes row")
            roles = [
                str(r)
                for r in self.conn.execute(
                    select(item_entities.c.role)
                    .where(
                        item_entities.c.item_id == self.item,
                        item_entities.c.entity_id == row.entity_id,
                    )
                    .order_by(item_entities.c.role)
                ).scalars()
            ]
            plan.append((natural, int(row.entity_id), str(row.label), roles))
        return plan

    # -- writes

    def _write_segments(self) -> None:
        cut, rows, key = self.cut, self.rows, {"item_id": self.item, "document_id": self.doc}
        for seq in sorted(cut.dropped):
            rows.delete("segments", {**key, "seq": seq})
            self.counts["segments_deleted"] += 1
        # Ascending: a kept segment's new seq is its rank among the kept, never above its old seq,
        # so the key it moves to is free (a lower one was a cut segment or moved already).
        for old in (s["seq"] for s in self.segs if s["seq"] not in cut.dropped):
            row, new_text = self.segs[old], cut.text_of(old)
            if cut.new_seq[old] != old:
                rows.delete("segments", {**key, "seq": old})
                rows.insert("segments", {**row, "seq": cut.new_seq[old], "text": new_text})
                self.counts["segments_reinserted"] += 1
            elif new_text != row["text"]:
                rows.update("segments", {**key, "seq": old}, {"text": new_text})
                self.counts["segments_text_updated"] += 1

    def _write_document(self) -> None:
        version = self.conn.execute(
            text("SELECT version FROM corpus.documents WHERE document_id = :d"), {"d": self.doc}
        ).scalar_one()
        self.rows.update(
            "documents",
            {"document_id": self.doc},
            {
                "version": version + 1,
                "change_kind": "corrected",
                "body_sha256": body_sha256(self.cut.new_text),
                "updated_at": func.now(),
            },
        )
        self.counts["documents_corrected"] += 1

    def _write_chunks(self, plan: List[Tuple[str, int, Dict[str, Any]]]) -> None:
        for what, chunk_id, values in plan:
            key = {"chunk_id": chunk_id}
            if what == "deleted":
                self.rows.delete("search_chunks", key)
                self.counts["chunks_deleted"] += 1
            elif self.rows.update("search_chunks", key, values):
                self.counts[f"chunks_{what}"] += 1

    def _write_ad_map(self, ad_map: Dict[str, Any]) -> None:
        key = {"item_id": self.item, "document_id": self.doc}
        if self.rows.get("podcast_ad_maps", **key) is None:
            self.rows.insert("podcast_ad_maps", {**key, "body": ad_map})
            self.counts["admaps"] += 1
        elif self.rows.update("podcast_ad_maps", key, {"body": ad_map}):
            self.counts["admaps"] += 1

    def _write_kg(self, plan: List[Tuple[str, int, str, List[str]]]) -> None:
        for _natural, entity_id, _label, roles in plan:
            self.rows.delete("item_nodes", {"item_id": self.item, "entity_id": entity_id})
            self.counts["item_nodes"] += 1
            for role in roles:
                key = {"item_id": self.item, "entity_id": entity_id, "role": role}
                self.rows.delete("item_entities", key)
                self.counts["item_entities"] += 1

    def _write_sidecars(self, plan: List[Tuple[str, int, str, List[str]]]) -> None:
        ids = {natural for natural, _e, _l, _r in plan}
        labels = {label.casefold() for _n, _e, label, _r in plan}
        for kind, edit, removed in (
            ("context", _context_without, labels),
            ("bridge", _bridge_without, ids),
        ):
            row = self.rows.get("item_sidecars", item_id=self.item, kind=kind)
            if row is None or not removed:
                continue
            body = edit(row["body"], removed)
            if body != row["body"] and self.rows.update(
                "item_sidecars",
                {"item_id": self.item, "kind": kind},
                {"body": body, "updated_at": func.now()},
            ):
                self.counts[kind] += 1
