"""0084 — the cleaned transcript of 36 items that still names an old speaker label is deleted
(batch 3, rows).

0072 and 0080 rewrote the cleaned transcript's ``<label>:`` turn prefixes only where stored
evidence decided which voice a prefix belongs to. Where the cleaned turns do not align with the raw
ones and another voice keeps the label, the prefixes stay, some right and some wrong, and stored
evidence cannot tell which. The database's ruling (2026-12-19) is to delete the item's current
``cleaned`` transcript document with its segments (the pipeline's own answer to a cleaned file
whose labels do not map), not to rewrite or rederive it. The selection is a measured list
(``upgrade/lists/0084_cleaned_documents_deleted.json``: item and the ``body_sha256`` of its cleaned
document), which the rows only check.

The rules, per entry, every one checked for every entry before the first write; any failure
refuses the whole run, naming the item and why:

1. the item exists and has exactly one cleaned transcript document (the documents key makes any
   row that supersedes it, or that it supersedes, a second cleaned transcript);
2. that document's ``body_sha256`` is the listed one and the sha256 of its segments joined in
   ``seq`` order, so an edited segment refuses;
3. no ``evidence``, ``insights``, ``search_chunks``, ``podcast_ad_maps`` or ``podcast_word_timings``
   row is on it, and none of its segments names a speaker (``speaker_id``, ``speaker_label`` and
   ``voice_id`` all NULL);
4. the item keeps a raw and an adfree transcript document;
5. the list file is the shipped list: its entries are exactly :data:`EXPECTED`.

The write, per entry: each segment of the document through ``ctx.rows.delete``, then the document
(``Rows.delete`` refuses a delete that would cascade to a row with no receipt, so the segments go
first). Every delete has a receipt, so undo restores the document before its segments. No stamp:
``content_items.updated_at`` is not written (database's ruling, 2026-12-19), so the search index's
staleness input does not move and a later restamp of an item cannot make the undo refuse. A sync
or import that writes a cleaned document of a listed item after this migration is reported by
``check-corpus`` (``cleaned_documents_stay_deleted``). Record:
``docs/wip/changes/0084_cleaned_documents_deleted.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ...db.schema import (
    content_items,
    corpus_migrations,
    documents,
    documents_retired,
    evidence,
    insights,
    migration_receipts,
    migration_runs,
    podcast_ad_maps,
    podcast_word_timings,
    search_chunks,
    segments,
)
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0084_cleaned_documents_deleted"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: The tables whose rows hang on a document and that the rule refuses to leave behind.
KEYED = (evidence, insights, search_chunks, podcast_ad_maps, podcast_word_timings)

#: ``{item natural id: body_sha256 of its cleaned transcript document}``.
Listed = Dict[str, str]


class Expected(NamedTuple):
    """What verify holds an item to: its cleaned document's sha and its segment count."""

    sha256: str
    segments: int


#: What verify checks the run against, written here and not read from the list file apply reads:
#: the 36 items of the record's §2, read on c_rc_walk. Items are named by their natural ids, never
#: the dump's integer ids.
EXPECTED: Dict[str, Expected] = {
    "08d037ad-6238-44db-b44e-3e0667902a9b": Expected(
        "f159ae2167f86449425517bdbd47768624f471dac7b700d8af0a4d5c6624c105", 76
    ),
    "0abbdc7e-4cb3-11f1-bb0f-9b67bad2c789": Expected(
        "ded07dab2054c59fa00744256b6bc5796c76cc359a65a009bc0b2951a341a775", 116
    ),
    "1_2721875": Expected("8ae8d82954f24fcd488f307f1650397911273182b616b84b5052c99868e8cd24", 71),
    "1294ea90-59b0-4b49-b54d-e93d748b53c5": Expected(
        "64f9b5c217ca514782638736aa356c331e84b5dc51dc4a89df188510a3662c61", 179
    ),
    "2db7a0b3-2dba-4ae5-b9a3-f7ca66dd90ff": Expected(
        "9796d23e88005f908a4a59a8d17c6b5e9c1ed213987e0df0206118f65d0616e4", 79
    ),
    "3657644a-8430-4141-a2a8-fea14b7ea956": Expected(
        "52a89d348a04678f7d5be922bfb9884a5cace88d4e225e0706cb9ab831b779e6", 107
    ),
    "3d7a255c-b75d-11f1-82d0-eb0132a6fe0b": Expected(
        "47b3d0c6d140b8e3a0f908f888c55e369fea1c38a501e024fe9ef17d1a1854d6", 180
    ),
    "3e537123-f463-4ed2-bbea-daf5665ea07f": Expected(
        "076326581df69acfd7587e8f488cf817f95d12405adeedce479fb0800c904061", 131
    ),
    "4f95e928-160b-11f0-aa3f-274526c9c1b6": Expected(
        "aa6667e68a865f00def1a9b5d8fc7cf1685d10992a0f893b0f67fce834a3bb17", 98
    ),
    "5e9b28ec-515c-11f1-9c25-0f0b6a95800b": Expected(
        "899727ba5b8ad6117737402280aa13e1d306f3c68a660ec5b219457955b10a42", 128
    ),
    "6c7b60ec-d660-4c3f-8ad5-d5dd5619e159": Expected(
        "0003b8f2d698d3a997425b6c5fbedc55a5becf3aafdc6995b97ec30fee6d3cff", 139
    ),
    "6e09d5ae-4028-499d-9606-734aadb982d4": Expected(
        "c5f750bccb878438e3f20c5b460035aaffd3ca87a8c15c5ddf57384a01365954", 3
    ),
    "6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b": Expected(
        "ba7bbf94269cdf556e762540aa32f95c8e5ac765b15c8756317a5e42b93026fa", 63
    ),
    "7cada47a-7f40-497a-ae75-5ffcac63a634": Expected(
        "4e912dc7262dbc23bdd0d204907adc771a2839e305cab51b970a958eeeb60c75", 89
    ),
    "7ce140c9-7e6e-4311-93e3-0ada83baecc2": Expected(
        "685258f970d3dc9087cd1ba0d907bcdf968cd69bb64fdb3484a14de02af6bcce", 167
    ),
    "8476d0dc-a726-11f1-86e6-bbc25e1787ef": Expected(
        "5bbe519fefc5558642e45c377e4f9c4cfaf1d9e9411ea641e9a785824c2b8211", 91
    ),
    "893b7961-1ef9-48a1-9f99-060cfcf41a04": Expected(
        "316523d92d366c258d1f9146c9200ab1c70ab5a2dcee589104c9a1d777d714ca", 66
    ),
    "8b2dad70-e056-4c97-8148-bd268403a413": Expected(
        "bc175691abcc614cab45c0373237eeaf6ccc06c34c521bd053bdb0ee6b00bfd4", 29
    ),
    "994123ec-c395-11f1-b01e-fff03490a570": Expected(
        "d26b2f403ca49e46d911bb9a88145c6493f22f32e4fa3f042ecc1adc6d7f665b", 147
    ),
    "a17b5dc0-ec22-11f0-b110-bf9afc804d86": Expected(
        "b11b04f91bf9a80263235598182280a0295eaa13d06ce148e0ce1ec991d3972c", 34
    ),
    "aebd96be-c44a-11f1-80a0-ef65a15b8484": Expected(
        "b76b3030ccf1f68551cb51c8cdc807ca025d57d36dfc82d2d091ac0458b01df0", 183
    ),
    "b7fc46a8-85fc-11f1-93fb-87bf05fbd91c": Expected(
        "d2c391eadfa8b6ad97262a4a3bae8e21ab0d007067b17a1cb9baa35d4d8573a0", 131
    ),
    "c89d8533-9397-49b1-9849-0bc560b5a443": Expected(
        "227bbaa455a3777e335b8e75aed3ee3203e075c82a5141089de01fdbcccd8a78", 69
    ),
    "e43e3788-5d55-4e10-94a9-e5df4c166a68": Expected(
        "3dc081e2cb446b095c963d33f44b5a74dbd48c801916829d6693fb9dddc0da0d", 112
    ),
    "e5b7caa6-7e5e-44a1-a1a6-ff97ff75bd4f": Expected(
        "66b37e967c505e278af1bf44a80f96d3180dc8685fe79b7aba6be4952a6f192f", 26
    ),
    "e621b736-97e3-11f1-8a28-2368c4b59a1d": Expected(
        "3128acea5fdb0b02f965fa4b1a77885b3017008f0647f3b0c8aa033f404c8bb7", 107
    ),
    "e74f9244-8901-47fb-a189-dcaeb92c0547": Expected(
        "3f619feafb69f5f9504e618e5854bb82ce66c5f02c57cbcc2fb98681080a0c4e", 90
    ),
    "e8457907-7885-4f02-bcb4-f2a213d743cf": Expected(
        "5893c8e3d6e29ab3c63a7b50dbf415f76465fa598a932c4f4a9c09fcee787bc8", 116
    ),
    "e8c277d7-54d2-4aba-9ac6-e923037c4b61": Expected(
        "c028570846207878d741d590e1bea8ac4779ceef66f4a92fba018fd96ecc366d", 107
    ),
    "substack:post:167052986": Expected(
        "68b60dce8c9cf0ef78bf0cd8ede4ca508e89ceea1dbeec08d4b3eea4512d5fa8", 133
    ),
    "substack:post:212802973": Expected(
        "c61e76e462ecd34aa6bcf0b468b28482f1835d26614ac72bde521a8d6b6f755c", 161
    ),
    "tag:soundcloud,2010:tracks/2178767775": Expected(
        "6eb0d29ddf1a41ee0ea18bd477dd0201c5fcbbd002e9c42672058c5d7d330dd4", 89
    ),
    "urn:bbc:podcast:m002qth3": Expected(
        "542fea234dad2b518fc3d7f4d9c07381f7338269c64b0c4eaafce92769e324d8", 95
    ),
    "urn:bbc:podcast:m002v19c": Expected(
        "36b1dcb688cdc6661ce845c830c4ddbb2e65c6de31d13e8e18576a4978be8939", 147
    ),
    "urn:bbc:podcast:m002wkhq": Expected(
        "7e9dfd68a8a41a21a5dbee24dea3611c3d6823cb51194bf71b982e94184b0ee9", 73
    ),
    "urn:bbc:podcast:m002xgz1": Expected(
        "bbe404e23464a853764a9cd2c6bd7069f35b6a363175b41ba2f2f0f7b087486a", 99
    ),
}


def load_list(path: Path = LIST_FILE) -> Listed:
    """The measured list, ``{item: sha256}``."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Listed:
    """The measured list from the file's bytes, so a caller can hash exactly what it parsed."""
    data = json.loads(raw.decode("utf-8"))
    out: Listed = {}
    for entry in data["entries"]:
        item, sha = str(entry["item"]), str(entry["sha256"])
        if item in out:
            raise RowsRefused(f"{MIGRATION_ID}: {item} is listed twice")
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise RowsRefused(f"{MIGRATION_ID}: {item}: {sha!r} is not a sha256")
        out[item] = sha
    return out


_JOINED_SHA = text("""
    SELECT encode(
        sha256(convert_to(coalesce(string_agg(text, '' ORDER BY seq), ''), 'UTF8')), 'hex')
    FROM corpus.segments WHERE item_id = :item AND document_id = :doc
    """)

_NAMED_SEGMENTS = text("""
    SELECT count(*) FROM corpus.segments
    WHERE item_id = :item AND document_id = :doc
      AND (speaker_id IS NOT NULL OR speaker_label IS NOT NULL OR voice_id IS NOT NULL)
    """)


def _item_id(conn: Connection, natural_id: str) -> Any:
    return conn.execute(
        select(content_items.c.item_id).where(content_items.c.natural_id == natural_id)
    ).scalar_one_or_none()


def _cleaned(conn: Connection, item: int) -> List[Any]:
    """Every cleaned transcript document row of the item: id and sha."""
    return list(
        conn.execute(
            select(documents.c.document_id, documents.c.body_sha256).where(
                documents.c.item_id == item,
                documents.c.kind == "transcript",
                documents.c.variant == "cleaned",
            )
        ).all()
    )


def _has_variant(conn: Connection, item: int, variant: str) -> bool:
    return bool(
        conn.execute(
            select(func.count())
            .select_from(documents)
            .where(
                documents.c.item_id == item,
                documents.c.kind == "transcript",
                documents.c.variant == variant,
            )
        ).scalar_one()
    )


def _why_not(conn: Connection, natural_id: str, sha: str) -> List[str]:
    """Why the entry fails rules 1 to 4 (``[]`` when it holds)."""
    item = _item_id(conn, natural_id)
    if item is None:
        return ["no such item"]
    cleaned = _cleaned(conn, int(item))
    if len(cleaned) != 1:
        return [f"{len(cleaned)} cleaned transcript documents, not exactly one"]
    # No supersession check: documents_supersedes_fkey keys supersedes_id on (item_id, kind,
    # variant), so a row that supersedes, or is superseded by, this one is a second cleaned
    # transcript and the count above has refused it already.
    doc, stored = int(cleaned[0][0]), cleaned[0][1]
    why: List[str] = []
    if stored != sha:
        why.append(f"its cleaned document's body_sha256 is {stored}, not the listed {sha}")
    joined = conn.execute(_JOINED_SHA, {"item": item, "doc": doc}).scalar_one()
    if joined != stored:
        why.append("its cleaned segments joined in seq order do not hash to the document's sha")
    for table in KEYED:
        found = conn.execute(
            select(func.count())
            .select_from(table)
            .where(table.c.item_id == item, table.c.document_id == doc)
        ).scalar_one()
        if found:
            why.append(f"{found} {table.name} row(s) are on its cleaned document")
    named = conn.execute(_NAMED_SEGMENTS, {"item": item, "doc": doc}).scalar_one()
    if named:
        why.append(f"{named} segment(s) of its cleaned document name a speaker")
    for variant in ("raw", "adfree"):
        if not _has_variant(conn, int(item), variant):
            why.append(f"no {variant} transcript document would be left")
    return why


def _differences(selected: Listed, expected: Listed) -> str:
    missing = sorted(set(expected) - set(selected))
    extra = sorted(set(selected) - set(expected))
    other = sorted(i for i in set(selected) & set(expected) if selected[i] != expected[i])
    parts = [
        f"{name} {len(ids)} (e.g. {ids[:3]})"
        for name, ids in (
            ("expected, not in the file", missing),
            ("in the file, not expected", extra),
            ("sha256 not the expected one", other),
        )
        if ids
    ]
    return "; ".join(parts)


class CleanedDocumentsDeletedMigration(RowMigration):
    """0084: the listed items' cleaned transcript documents and their segments are deleted."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0083.
    to_version = "2.8.34"
    description = "Delete the cleaned transcript documents of 36 listed items"

    list_file: Path = LIST_FILE
    expected: Dict[str, Expected] = EXPECTED

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Delete the listed documents; refused, with nothing written, unless every entry holds
        rules 1 to 4 and the list file is the expected list (rule 5)."""
        raw = self.list_file.read_bytes()
        listed = parse_list(raw)
        differ = _differences(listed, {k: v.sha256 for k, v in self.expected.items()})
        if differ:
            raise RowsRefused(
                f"{self.id}: the entries are not the shipped list "
                f"({len(listed)} in the file, {len(self.expected)} expected): {differ}"
            )
        refusals = [
            f"{natural_id}: {why}"
            for natural_id, sha in sorted(listed.items())
            for why in _why_not(ctx.conn, natural_id, sha)
        ]
        if refusals:
            raise RowsRefused(
                f"{self.id}: {len(refusals)} refusal(s), nothing written: " + "; ".join(refusals)
            )
        migration_id = int(
            ctx.conn.execute(
                select(corpus_migrations.c.migration_id).where(
                    corpus_migrations.c.natural_id == MIGRATION_ID
                )
            ).scalar_one()
        )
        counts = {"entries": 0, "documents": 0, "segments": 0, "retired": 0, "refused": 0}
        items: Set[int] = set()
        for natural_id in sorted(listed):
            item = int(_item_id(ctx.conn, natural_id))
            doc = int(_cleaned(ctx.conn, item)[0][0])
            seqs = ctx.conn.execute(
                select(segments.c.seq)
                .where(segments.c.item_id == item, segments.c.document_id == doc)
                .order_by(segments.c.seq)
            ).scalars()
            for seq in list(seqs):
                if ctx.rows.delete("segments", {"item_id": item, "document_id": doc, "seq": seq}):
                    counts["segments"] += 1
            if ctx.rows.delete("documents", {"document_id": doc}):
                counts["documents"] += 1
            ctx.rows.insert(
                "documents_retired",
                {
                    "item_id": item,
                    "kind": "transcript",
                    "variant": "cleaned",
                    "migration_id": migration_id,
                },
            )
            counts["retired"] += 1
            counts["entries"] += 1
            items.add(item)
        return RowResult(
            item_ids=items,
            message=(
                f"{counts['documents']} cleaned transcript document(s) and {counts['segments']} "
                f"segment(s) of {counts['entries']} listed item(s) deleted and "
                f"{counts['retired']} series retired, as listed in "
                f"{self.list_file.name} sha256 {hashlib.sha256(raw).hexdigest()}"
            ),
            counts=counts,
        )

    def classify_returned(self, conn: Connection) -> Dict[str, List[str]]:
        """Read-only, after the apply: the expected items that have a cleaned transcript document
        again, by natural id. ``recreated`` is a known re-sync: the document is not one this run
        deleted, was created after the run finished, holds the listed body, is version 1 and
        ``created`` (the stale file's body written back). ``regression`` is any other cleaned
        document of an expected item. Nothing is reported while 0084 is not applied (the
        documents are then expected) and ``verify_rows``, which only runs inside the apply's
        transaction, still fails on any of them."""
        found: Dict[str, List[str]] = {"recreated": [], "regression": []}
        ledger = conn.execute(
            select(corpus_migrations.c.status, corpus_migrations.c.last_run_id).where(
                corpus_migrations.c.natural_id == MIGRATION_ID
            )
        ).first()
        if ledger is None or ledger.status != "applied":
            return found
        finished = conn.execute(
            select(migration_runs.c.finished_at).where(
                migration_runs.c.run_id == ledger.last_run_id
            )
        ).scalar_one_or_none()
        deleted = {
            int(before["document_id"]) for table, before in _this_run(conn) if table == "documents"
        }
        for natural_id, exp in sorted(self.expected.items()):
            item = _item_id(conn, natural_id)
            if item is None:
                continue
            rows = conn.execute(
                select(
                    documents.c.document_id,
                    documents.c.body_sha256,
                    documents.c.version,
                    documents.c.change_kind,
                    documents.c.created_at,
                ).where(
                    documents.c.item_id == item,
                    documents.c.kind == "transcript",
                    documents.c.variant == "cleaned",
                )
            ).all()
            for row in rows:
                known = (
                    row.document_id not in deleted
                    and finished is not None
                    and row.created_at > finished
                    and row.body_sha256 == exp.sha256
                    and row.version == 1
                    and row.change_kind == "created"
                )
                found["recreated" if known else "regression"].append(natural_id)
        return found

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from this run's receipts, the rows and :data:`EXPECTED` (not
        the list file apply reads): no expected item has a cleaned transcript document or a
        segment of a document that is gone, each keeps its raw and adfree document, and the
        receipts are the expected items' segments and documents only, with the expected counts
        and each document's listed sha."""
        by_item: Dict[int, str] = {}
        for natural_id, exp in sorted(self.expected.items()):
            item = _item_id(conn, natural_id)
            if item is None:
                return False, f"{natural_id}: no such item"
            by_item[int(item)] = natural_id
            if _cleaned(conn, int(item)):
                return False, f"{natural_id}: a cleaned transcript document is still there"
            for variant in ("raw", "adfree"):
                if not _has_variant(conn, int(item), variant):
                    return False, f"{natural_id}: no {variant} transcript document is left"
            orphans = conn.execute(
                text(
                    "SELECT count(*) FROM corpus.segments s WHERE s.item_id = :item AND NOT EXISTS "
                    "(SELECT 1 FROM corpus.documents d "
                    "WHERE d.item_id = s.item_id AND d.document_id = s.document_id)"
                ),
                {"item": item},
            ).scalar_one()
            if orphans:
                return False, f"{natural_id}: {orphans} segment(s) of a document that is gone"
        receipts = _this_run(conn)
        tables = {r[0] for r in receipts}
        if not tables <= {"segments", "documents", "documents_retired"}:
            return False, f"receipts on other tables: {sorted(tables)}"
        doc_of: Dict[int, int] = {}
        for table, before in receipts:
            if table != "documents":
                continue
            named = by_item.get(int(before.get("item_id") or 0))
            if (
                named is None
                or before.get("kind") != "transcript"
                or before.get("variant") != "cleaned"
                or before.get("body_sha256") != self.expected[named].sha256
                or int(before["item_id"]) in doc_of
            ):
                return False, f"a document receipt that is not a listed cleaned document: {before}"
            doc_of[int(before["item_id"])] = int(before["document_id"])
        if set(doc_of) != set(by_item):
            return False, f"document receipts name {len(doc_of)} item(s), {len(by_item)} expected"
        per_item: Dict[int, int] = {}
        for table, before in receipts:
            if table != "segments":
                continue
            item = int(before.get("item_id") or 0)
            if doc_of.get(item) != before.get("document_id"):
                return False, f"a segment receipt not on a listed deleted document: {before}"
            per_item[item] = per_item.get(item, 0) + 1
        for item, natural_id in by_item.items():
            if per_item.get(item, 0) != self.expected[natural_id].segments:
                return False, (
                    f"{natural_id}: {per_item.get(item, 0)} segment receipt(s), "
                    f"{self.expected[natural_id].segments} expected"
                )
        retired = {
            tuple(r)
            for r in conn.execute(
                select(
                    documents_retired.c.item_id,
                    documents_retired.c.kind,
                    documents_retired.c.variant,
                ).where(
                    documents_retired.c.migration_id
                    == select(corpus_migrations.c.migration_id)
                    .where(corpus_migrations.c.natural_id == MIGRATION_ID)
                    .scalar_subquery()
                )
            ).all()
        }
        wanted = {(item, "transcript", "cleaned") for item in by_item}
        if retired != wanted:
            missing = sorted(by_item[i] for i, _k, _v in wanted - retired)
            return False, (
                f"the retired marker rows are not the {len(by_item)} expected "
                f"(found {len(retired)}; no marker for {missing[:3]})"
            )
        marks = sum(1 for table, _before in receipts if table == "documents_retired")
        if marks != len(by_item):
            return False, f"{marks} retired marker receipt(s), {len(by_item)} expected"
        return True, (
            f"{len(by_item)} listed item(s) have no cleaned transcript document, keep their raw "
            f"and adfree ones, {len(doc_of)} document and {sum(per_item.values())} segment "
            f"receipt(s), {marks} series retired"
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
