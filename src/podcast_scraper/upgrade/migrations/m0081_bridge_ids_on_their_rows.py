"""0081 — a bridge identity whose id names no row takes the alias that is its row (batch 3, rows).

The bridge builder keys a fuzzy-merged identity by its GI node's id and keeps the KG node's id as an
alias. Two prod bridges merged a GI topic minted before the slug transliterated non-ASCII letters
(``topic:k-rt-sorunu``) with today's KG mint (``topic:kurt-sorunu``), so the identity's ``id`` names
no ``entities`` row while its alias does, and ``check-corpus``' ``json_entity_ids`` fails on them.

The rule, per ``identities[]`` entry of a ``bridge`` sidecar whose ``id`` names no row: it is taken
when its id is a ``topic:`` id, exactly one of its aliases names a row and that alias is a
``topic:`` id, the row's ``normalized_label`` is the entry's ``display_name``'s, the row is its own
canonical, and no other entry of the body holds that alias as its id or alias. A taken entry's
``id`` becomes the alias; its other aliases keep their order and the old id is appended. The
identities are re-sorted by id, as the builder writes them; ``fuzzy_merges`` and every other key
stay, so the merge record keeps the GI id it merged (database's ruling, record §4: rewriting it
would empty it). Each touched item is stamped. Any entry with no row the rule does not take
refuses the whole run, naming the item, the id and why; so does a selection that is not the
shipped list (``upgrade/lists/0081_bridge_ids_on_their_rows.json``). Undo restores the receipts.
Record: ``docs/wip/changes/0081_bridge_ids_on_their_rows.md``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ...db.corpus_checks import run_check, select_checks
from ...db.corpus_entities import normalized_label
from ...db.schema import content_items, corpus_migrations, entities, migration_receipts
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0081_bridge_ids_on_their_rows"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"
TOPIC = "topic:"

#: ``{item natural id: (old id, new id)}``.
Listed = Dict[str, Tuple[str, str]]

#: What verify checks the run against, written here and not read from the list file apply reads
#: (step 8, condition 1): prod's two entries, read on c_mv_b (record §2). Items are named by their
#: natural ids; their ``item_id`` is the dump's (2559 and 2565 on c_mv_b).
EXPECTED: Listed = {
    "tag:blogger.com,1999:blog-1793063735579568706.post-7556576044575364143": (
        "topic:k-rt-sorunu",
        "topic:kurt-sorunu",
    ),
    "tag:blogger.com,1999:blog-1793063735579568706.post-1515154927178009499": (
        "topic:merasimi-rifat-te",
        "topic:merasimi-tesrifat",
    ),
}


def load_list(path: Path = LIST_FILE) -> Listed:
    """The measured list, ``{item: (old, new)}``."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Listed:
    """The measured list from the file's bytes, so a caller can hash exactly what it parsed."""
    data = json.loads(raw.decode("utf-8"))
    out: Listed = {}
    for entry in data["entries"]:
        item = str(entry["item"])
        if item in out:
            raise RowsRefused(f"{MIGRATION_ID}: {item} is listed twice")
        out[item] = (str(entry["old"]), str(entry["new"]))
    return out


_ORPHANED = text("""
    SELECT x.item_id, i.natural_id, x.body
    FROM corpus.item_sidecars x
    JOIN corpus.content_items i ON i.item_id = x.item_id
    WHERE x.kind = 'bridge'
      AND jsonb_typeof(x.body -> 'identities') = 'array'
      AND EXISTS (
        SELECT 1 FROM jsonb_array_elements(x.body -> 'identities') e
        WHERE NOT EXISTS (SELECT 1 FROM corpus.entities r WHERE r.natural_id = e ->> 'id'))
    ORDER BY i.natural_id
    """)


def _rows(conn: Connection, names: Set[str]) -> Dict[str, Tuple[int, int, str]]:
    if not names:
        return {}
    found = conn.execute(
        select(
            entities.c.natural_id,
            entities.c.entity_id,
            entities.c.canonical_id,
            entities.c.normalized_label,
        ).where(entities.c.natural_id.in_(sorted(names)))
    ).all()
    return {r[0]: (int(r[1]), int(r[2]), str(r[3])) for r in found}


def _strings(values: Any) -> List[str]:
    return [v for v in values if isinstance(v, str)] if isinstance(values, list) else []


def _claims(idents: Sequence[Any], skip: int) -> Set[str]:
    """Every id and alias of the body's entries but one."""
    out: Set[str] = set()
    for n, ident in enumerate(idents):
        if n != skip and isinstance(ident, dict):
            if isinstance(ident.get("id"), str):
                out.add(ident["id"])
            out.update(_strings(ident.get("aliases")))
    return out


def decide(
    body: Mapping[str, Any], rows: Mapping[str, Tuple[int, int, str]]
) -> Tuple[Dict[str, str], List[str]]:
    """``({old: new} taken, [why each other entry with no row is refused])`` for one body."""
    idents = list(body.get("identities") or [])
    taken: Dict[str, str] = {}
    refused: List[str] = []
    for n, ident in enumerate(idents):
        iid = ident.get("id") if isinstance(ident, dict) else None
        if isinstance(iid, str) and iid in rows:
            continue
        if not isinstance(ident, dict) or not isinstance(iid, str):
            refused.append(f"entry {n} has no string id")
            continue
        if not iid.startswith(TOPIC):
            refused.append(f"{iid}: not a topic id")
            continue
        named = [a for a in dict.fromkeys(_strings(ident.get("aliases"))) if a in rows]
        if len(named) != 1:
            refused.append(f"{iid}: {len(named)} alias(es) name a row, not exactly one")
            continue
        alias = named[0]
        entity_id, canonical_id, label = rows[alias]
        if not alias.startswith(TOPIC):
            refused.append(f"{iid}: its alias row {alias} is not a topic id")
        elif label != normalized_label(str(ident.get("display_name") or "")):
            refused.append(
                f"{iid}: its alias row {alias}'s label {label!r} is not its display name's"
            )
        elif canonical_id != entity_id:
            refused.append(f"{iid}: its alias row {alias} is not its own canonical")
        elif alias in _claims(idents, n):
            refused.append(f"{iid}: collision, another entry holds {alias}")
        else:
            taken[iid] = alias
    return taken, refused


def rewritten(body: Mapping[str, Any], old: str, new: str) -> Dict[str, Any]:
    """The body with the entry ``old`` on ``new``: ``new`` leaves its aliases, ``old`` is
    appended, the identities re-sorted by id; every other key as it was."""
    out = copy.deepcopy(dict(body))
    for ident in out["identities"]:
        if isinstance(ident, dict) and ident.get("id") == old:
            ident["id"] = new
            ident["aliases"] = [a for a in ident.get("aliases") or [] if a != new] + [old]
    out["identities"] = sorted(out["identities"], key=lambda r: str(r["id"]))
    return out


def _differences(selected: Listed, listed: Listed) -> str:
    missing = sorted(set(listed) - set(selected))
    extra = sorted(set(selected) - set(listed))
    other = sorted(i for i in set(selected) & set(listed) if selected[i] != listed[i])
    parts = [
        f"{name} {len(ids)} (e.g. {ids[:3]})"
        for name, ids in (
            ("listed, not selected", missing),
            ("selected, not listed", extra),
            ("old or new id not the listed one", other),
        )
        if ids
    ]
    return "; ".join(parts)


class BridgeIdsOnTheirRowsMigration(RowMigration):
    """0081: a bridge identity whose id names no row takes the alias that is its row."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0080.
    to_version = "2.8.31"
    description = "Put each bridge identity whose id names no row on the alias that is its row"

    list_file: Path = LIST_FILE
    expected: Listed = EXPECTED

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Rewrite every selected bridge; refused unless every entry with no row is taken and the
        selection is the list."""
        raw = self.list_file.read_bytes()
        listed = parse_list(raw)
        found = ctx.conn.execute(_ORPHANED).all()
        plans: List[Tuple[int, str, Dict[str, Any], Dict[str, str]]] = []
        refusals: List[str] = []
        for item_id, natural_id, body in found:
            idents = [i for i in body.get("identities") or [] if isinstance(i, dict)]
            names = {s for i in idents for s in [i.get("id"), *_strings(i.get("aliases"))]}
            taken, refused = decide(body, _rows(ctx.conn, {n for n in names if isinstance(n, str)}))
            refusals.extend(f"{natural_id}: {why}" for why in refused)
            plans.append((int(item_id), str(natural_id), body, taken))
        if refusals:
            raise RowsRefused(
                f"{self.id}: {len(refusals)} bridge entr(ies) with no row the rule does not take: "
                + "; ".join(refusals)
            )
        selected: Listed = {}
        for _item, natural_id, _body, taken in plans:
            if len(taken) != 1:
                raise RowsRefused(
                    f"{self.id}: {natural_id} has {len(taken)} entries to take; the list holds one "
                    "per item"
                )
            selected[natural_id] = next(iter(taken.items()))
        differ = _differences(selected, listed)
        if differ:
            raise RowsRefused(
                f"{self.id}: the entries the rule selects are not the measured list "
                f"({len(selected)} selected, {len(listed)} listed): {differ}"
            )
        counts = {"bridges": 0, "entries": 0, "refused": 0}
        items: Set[int] = set()
        for item_id, natural_id, body, _taken in plans:
            old, new = selected[natural_id]
            if ctx.rows.update(
                "item_sidecars",
                {"item_id": item_id, "kind": "bridge"},
                {"body": rewritten(body, old, new), "updated_at": func.now()},
            ):
                # The stamp ``corpus_writer.stamp_item`` writes, but through ``ctx.rows`` so it has
                # a receipt and undo restores it (stamp_item's own UPDATE has none), as 0072, 0073
                # and 0080 stamp.
                ctx.rows.update("content_items", {"item_id": item_id}, {"updated_at": func.now()})
                counts["bridges"] += 1
                counts["entries"] += 1
                items.add(item_id)
        return RowResult(
            item_ids=items,
            message=(
                f"{counts['entries']} bridge entr(ies) in {counts['bridges']} item(s) put on their "
                f"row, as listed in {self.list_file.name} "
                f"sha256 {hashlib.sha256(raw).hexdigest()}"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from this run's receipts and :data:`EXPECTED` (not the list
        file apply reads), sharing no code with the apply's selection or rewrite: the receipts are
        exactly the expected items' bridges and stamps; each bridge is its before-image with the
        expected entry moved; the old id is left only in that entry's aliases (once) and fuzzy
        merges' ``gi_id``; ``json_entity_ids`` passes."""
        listed = self.expected
        receipts = _this_run(conn)
        tables = {r[0] for r in receipts}
        if not tables <= {"item_sidecars", "content_items"}:
            return False, f"receipts on other tables: {sorted(tables)}"
        names = dict(
            conn.execute(select(content_items.c.item_id, content_items.c.natural_id)).all()
        )
        bodies = {
            int(r[1]["item_id"]): r[1]["body"]
            for r in receipts
            if r[0] == "item_sidecars" and r[1].get("kind") == "bridge"
        }
        if len(bodies) != sum(1 for r in receipts if r[0] == "item_sidecars"):
            return False, "an item_sidecars receipt is not a bridge"
        stamped = {int(r[1]["item_id"]) for r in receipts if r[0] == "content_items"}
        written = {names.get(i) for i in bodies}
        if written != set(listed) or {names.get(i) for i in stamped} != set(listed):
            return False, (
                f"receipts name {sorted(map(str, written))}, the constants {sorted(listed)}"
            )
        held: Dict[int, Any] = dict(
            conn.execute(
                text(
                    "SELECT item_id, body FROM corpus.item_sidecars "
                    "WHERE kind = 'bridge' AND item_id = ANY(:ids)"
                ),
                {"ids": sorted(bodies)},
            ).all()
        )
        for item_id, before in sorted(bodies.items()):
            old, new = listed[names[item_id]]
            bad = _off(before, held.get(item_id), old, new)
            if bad:
                return False, f"{names[item_id]}: {bad}"
        check = run_check(conn, select_checks(["json_entity_ids"])[0])
        if not check.passed:
            return False, f"json_entity_ids: {check.count} (e.g. {list(check.examples)})"
        return True, (
            f"{len(bodies)} bridge(s) as listed, each its before-image with one entry moved; "
            f"{len(stamped)} item(s) stamped; json_entity_ids passes"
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


def _paths(value: Any, path: Tuple[Any, ...] = ()) -> Iterator[Tuple[Tuple[Any, ...], Any]]:
    yield path, value
    if isinstance(value, dict):
        for k, v in value.items():
            yield path + (("key", k),), k
            yield from _paths(v, path + (k,))
    elif isinstance(value, list):
        for n, v in enumerate(value):
            yield from _paths(v, path + (n,))


def _off(before: Any, after: Optional[Any], old: str, new: str) -> str:
    """Why ``after`` is not ``before`` with the entry ``old`` moved onto ``new``; ``""`` when it
    is."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return "no bridge body"
    if {k: v for k, v in before.items() if k != "identities"} != {
        k: v for k, v in after.items() if k != "identities"
    }:
        return "a key other than identities changed"
    was = [i for i in before["identities"] if i.get("id") == old]
    now = [i for i in after["identities"] if i.get("id") == new]
    if len(was) != 1 or len(now) != 1:
        return f"{len(was)} entr(ies) on {old} before, {len(now)} on {new} after"
    want = dict(was[0])
    want["id"] = new
    want["aliases"] = [a for a in was[0].get("aliases") or [] if a != new]
    want["aliases"].append(old)
    if now[0] != want:
        return f"the entry is {now[0]!r}, not {want!r}"
    rest_before = [i for i in before["identities"] if i is not was[0]]
    rest_after = [i for i in after["identities"] if i is not now[0]]
    if rest_before != rest_after:
        return "another entry changed or moved"
    ids = [str(i.get("id")) for i in after["identities"]]
    if ids != sorted(ids):
        return "the identities are not in id order"
    at = after["identities"].index(now[0])
    where = [p for p, v in _paths(after) if v == old]
    in_aliases = [p for p in where if p[:3] == ("identities", at, "aliases") and len(p) == 4]
    in_merges = [p for p in where if len(p) == 3 and p[0] == "fuzzy_merges" and p[2] == "gi_id"]
    if len(in_aliases) != 1 or len(where) != 1 + len(in_merges):
        return f"{old} is at {where}, not once in the entry's aliases and in fuzzy merges' gi_id"
    return ""
