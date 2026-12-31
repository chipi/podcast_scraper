"""The asset inventory in a plane's tables: read, add, remove, match, answer, and read a file.

Every function takes the caller's connection. Nothing here asks the corpus, and nothing is sent
anywhere: an inventory is the most private thing an installation holds.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from typing import Any, Mapping, Optional, Sequence

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Connection

from podcast_scraper import cpe_names
from podcast_scraper.assets.tables import assets, BY_IDENTIFIER, PICKED, statuses, STATUSES

#: The most assets one file may bring, and the most one inventory holds.
MAX_FILE_ROWS = 5000
MAX_TEXT = 300
#: How deep components held by components are read in a CycloneDX document.
_MAX_NESTING = 20
#: The entity types an asset of software can mean.
MATCHED_TYPES = ("product",)


class Refused(ValueError):
    """Something asked of the inventory that it cannot take as given."""


def product_identifier(cpe: str) -> str:
    """The product a CPE names, without its version: ``cpe:2.3:a:apache:activemq``. Empty for
    text that is not a CPE 2.3 name of a product."""
    parts = cpe_names.fields(cpe.lower())
    if parts[:2] != ["cpe", "2.3"] or parts[cpe_names.PART] not in ("a", "o", "h"):
        return ""
    if any(parts[i] in cpe_names.NO_VALUE for i in (cpe_names.VENDOR, cpe_names.PRODUCT)):
        return ""
    return ":".join(parts[:5])


def _version(typed: str, cpe: str) -> str:
    """The version an asset is held by: what the person gave, else what the identifier carries,
    with the update the identifier names (a release candidate, a service pack) where it speaks
    of the same version. An update is part of what is run, and a version without it would be
    compared as the plain release."""
    parts = cpe_names.fields(cpe)
    carried, update = parts[cpe_names.VERSION], parts[cpe_names.UPDATE]
    carried = "" if carried in cpe_names.NO_VALUE else carried.replace("\\", "")
    version = typed or carried
    if update in cpe_names.NO_VALUE or version != carried:
        return version
    update = cpe_names.words(update)
    return version if update.lower() in version.lower() else f"{version} {update}".strip()


def _clean(row: Mapping[str, Any]) -> dict[str, str]:
    """One asset as it is stored: a name, and what there is of a version and an identifier. A
    version that only the identifier carries is taken from it."""
    name = " ".join(str(row.get("name") or "").split())[:MAX_TEXT]
    cpe = str(row.get("cpe") or "").strip()[:MAX_TEXT]
    if not name:
        raise Refused("an asset has a name")
    if cpe and not product_identifier(cpe):
        raise Refused(f"{cpe!r} is not a product identifier (cpe:2.3:a:vendor:product)")
    version = _version(str(row.get("version") or "").strip(), cpe)[:MAX_TEXT]
    note = " ".join(str(row.get("note") or "").split())[:MAX_TEXT]
    return {"name": name, "version": version, "cpe": cpe, "note": note}


def listed(conn: Connection) -> list[dict[str, Any]]:
    """Every asset, by name, each with its answers by what they are about."""
    said: dict[int, dict[str, dict[str, Any]]] = {}
    for row in conn.execute(select(statuses)):
        said.setdefault(int(row.asset_id), {})[row.subject_id] = {
            "status": row.status,
            "justification": row.justification,
            "by": row.decided_by,
            "at": row.decided_at.isoformat(),
        }
    rows = conn.execute(select(assets).order_by(assets.c.name, assets.c.version, assets.c.asset_id))
    return [
        {
            "id": int(r.asset_id),
            "kind": r.kind,
            "name": r.name,
            "version": r.version,
            "cpe": r.cpe,
            "note": r.note,
            "matched_id": r.matched_id,
            "matched_how": r.matched_how,
            "matched_by": r.matched_by,
            "created_by": r.created_by,
            "created_at": r.created_at.isoformat(),
            "statuses": said.get(int(r.asset_id), {}),
        }
        for r in rows
    ]


def _alone(conn: Connection) -> None:
    """Wait until no other change to the inventory is open, and hold it to the transaction's
    end. One inventory and few writers: one lock for all of them keeps "read, then write" true
    (what is there already, the answer there was) when two people act at once."""
    conn.execute(select(func.pg_advisory_xact_lock(func.hashtext("assets.inventory"))))


def _key(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """What makes two assets the same one: name, version, identifier and note. The note tells
    two of the same software apart (two hosts, two groups of a file)."""
    return (
        str(row["name"]).lower(),
        str(row["version"]),
        str(row["cpe"]).lower(),
        str(row["note"]),
    )


def _held(conn: Connection) -> set[tuple[str, str, str, str]]:
    rows = conn.execute(select(assets.c.name, assets.c.version, assets.c.cpe, assets.c.note))
    return {
        _key({"name": r.name, "version": r.version, "cpe": r.cpe, "note": r.note}) for r in rows
    }


def add(conn: Connection, row: Mapping[str, Any], *, by: str) -> int:
    """Add one asset and return its id. One with the same name, version and identifier is
    there already, and is not added again."""
    clean = _clean(row)
    _alone(conn)
    if _key(clean) in _held(conn):
        raise Refused("this asset is there already")
    made = insert(assets).values(**clean, created_by=by).returning(assets.c.asset_id)
    return int(conn.execute(made).scalar_one())


def add_all(conn: Connection, rows: Sequence[Mapping[str, Any]], *, by: str) -> dict[str, int]:
    """Add the assets of a file that the inventory does not hold yet: one with the same name,
    version and identifier is there already and is left as it is."""
    if len(rows) > MAX_FILE_ROWS:
        raise Refused(f"{len(rows)} assets are more than {MAX_FILE_ROWS} in one file")
    cleaned = [_clean(row) for row in rows]
    _alone(conn)
    held = _held(conn)
    added = 0
    for clean in cleaned:
        key = _key(clean)
        if key in held:
            continue
        held.add(key)
        conn.execute(insert(assets).values(**clean, created_by=by))
        added += 1
    return {"read": len(rows), "added": added, "there_already": len(rows) - added}


def remove(conn: Connection, asset_id: int) -> bool:
    """Take an asset out, with its answers; whether it was there."""
    _alone(conn)
    return bool(conn.execute(delete(assets).where(assets.c.asset_id == asset_id)).rowcount)


def match(
    conn: Connection, asset_id: int, entity_id: Optional[str], *, how: str = PICKED, by: str
) -> bool:
    """Say which catalogue entry an asset means, or with ``entity_id`` None that it means none;
    whether the asset is there."""
    if how not in (BY_IDENTIFIER, PICKED):
        raise Refused(f"a match is by {BY_IDENTIFIER!r} or {PICKED!r}")
    values = (
        {"matched_id": None, "matched_how": None, "matched_by": None}
        if entity_id is None
        else {"matched_id": entity_id, "matched_how": how, "matched_by": by}
    )
    _alone(conn)
    done = conn.execute(update(assets).where(assets.c.asset_id == asset_id).values(**values))
    return bool(done.rowcount)


def answer(
    conn: Connection,
    asset_id: int,
    subject_id: str,
    status: Optional[str],
    *,
    justification: str = "",
    by: str,
) -> bool:
    """Record a person's answer to a finding, in place of the one there was; with ``status``
    None, take it back. Whether the asset is there."""
    _alone(conn)
    there = conn.execute(select(assets.c.asset_id).where(assets.c.asset_id == asset_id)).first()
    if there is None:
        return False
    conn.execute(
        delete(statuses).where(statuses.c.asset_id == asset_id, statuses.c.subject_id == subject_id)
    )
    if status is None:
        return True
    if status not in STATUSES:
        raise Refused(f"a status is one of {', '.join(STATUSES)}")
    why = " ".join(justification.split())[:MAX_TEXT]
    if status == "not_affected" and not why:
        raise Refused("'not affected' says why")
    conn.execute(
        insert(statuses).values(
            asset_id=asset_id,
            subject_id=subject_id,
            status=status,
            justification=why,
            decided_by=by,
        )
    )
    return True


def read_file(text: str) -> list[dict[str, str]]:
    """The assets of a file: a CycloneDX document (its components: name, version, cpe), or a
    table with a header row that names at least ``name`` (and ``version``, ``cpe``, ``note``)."""
    body = text.lstrip("\ufeff").strip()
    if not body:
        raise Refused("the file is empty")
    if body.startswith("{"):
        try:
            doc = json.loads(body)
        except ValueError as exc:
            raise Refused(f"the file is not JSON: {exc}") from exc
        parts = doc.get("components") if isinstance(doc, dict) else None
        if doc.get("bomFormat") != "CycloneDX" or not isinstance(parts, list):
            raise Refused("the JSON file is not a CycloneDX document with components")
        return list(_components(parts))
    try:
        table = csv.DictReader(io.StringIO(body))
        names = [str(n or "").strip().lower() for n in table.fieldnames or []]
        if "name" not in names:
            raise Refused("the table's first row names its columns, and one of them is 'name'")
        out = []
        for row in table:
            one = {str(k or "").strip().lower(): str(v or "").strip() for k, v in row.items()}
            if one.get("name"):
                out.append({k: one.get(k, "") for k in ("name", "version", "cpe", "note")})
    except csv.Error as exc:
        raise Refused(f"the table cannot be read: {exc}") from exc
    return out


def _components(parts: list[Any], depth: int = 0) -> Iterator[dict[str, str]]:
    """The components of a CycloneDX document, with those that a component holds in turn."""
    for c in parts:
        if not isinstance(c, dict):
            continue
        if c.get("name"):
            yield {
                "name": str(c.get("name") or ""),
                "version": str(c.get("version") or ""),
                "cpe": str(c.get("cpe") or ""),
                "note": str(c.get("group") or ""),
            }
        held = c.get("components")
        if isinstance(held, list) and depth < _MAX_NESTING:
            yield from _components(held, depth + 1)
