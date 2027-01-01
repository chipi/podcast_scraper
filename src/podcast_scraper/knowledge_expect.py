"""Ask a loaded platform what a vertical is expected to answer, and say which answers hold.

The expectations are a list of real entities with the answers their publishers give, written
before a run and brought by a module (the security module's ``expected.yaml``). This is the
check on real data beside the
competency tests, which prove the same questions on a fixture: it needs the sources loaded, so it
is run by hand and not by the test suite. A row that fails is a finding about a source or a
mapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from sqlalchemy.engine import Connection

from podcast_scraper import version_ranges
from podcast_scraper.db import exposure, knowledge
from podcast_scraper.db.viewer import Viewer


class BadExpectation(ValueError):
    """A row of the file that asks nothing this module can answer."""


def rows(path: Optional[Path] = None) -> list[dict[str, Any]]:
    """The expectations of ``path``, or those the platform holds: the reference lists of the
    form ``expected`` (``knowledge_reference``), one for each module that brings one."""
    if path is None:
        from podcast_scraper import knowledge_reference as kr

        found: list[dict[str, Any]] = []
        for name in kr.of_form("expected"):
            found += list(kr.current(name).document["expected"])
        return found
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise BadExpectation(f"the file cannot be read as text: {exc}") from exc
    try:
        read = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise BadExpectation(f"the file is not YAML: {exc}") from exc
    given = read.get("expected") if isinstance(read, dict) else None
    if not isinstance(given, list) or not all(isinstance(r, dict) for r in given):
        raise BadExpectation("the file has no list `expected` of rows")
    return given


def _event(conn: Connection, row: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The event or condition a row names, by its number or its exact name."""
    asked = str(row.get("number") or row.get("name") or "")
    for found in knowledge.find(conn, asked, limit=10):
        # By its own number or its whole name: one that only holds the words is another event.
        own = (str(found["number"] or ""), found["id"].rsplit(":", 1)[-1])
        named = asked.lower() in ([n.lower() for n in own] if row.get("number") else ())
        if named or (not row.get("number") and asked.lower() == found["label"].lower()):
            try:
                return exposure.attack(conn, found["id"], viewer=Viewer.ADMIN)
            except exposure.NoSuchAttack:
                continue
    return None


def _holds_all(words: list[str], labels: list[str]) -> bool:
    return any(all(w.lower() in label.lower() for w in words) for label in labels)


def _bears_on(conn: Connection, row: dict[str, Any]) -> tuple[bool, Any]:
    event = _event(conn, row)
    labels = [s["label"] for s in event["struck"]] if event else []
    return _holds_all(list(row["expect"]), labels), labels[:6]


def _behind(conn: Connection, row: dict[str, Any]) -> tuple[bool, Any]:
    event = _event(conn, row)
    labels = [b["label"] for b in event["behind"]] if event else []
    return set(row["expect"]) <= set(labels), labels


def _used(conn: Connection, row: dict[str, Any]) -> tuple[bool, Any]:
    event = _event(conn, row)
    names = [n for group in event["used"] for n in group["names"]] if event else []
    return set(row["expect"]) <= set(names), f"{len(names)} named"


def _countered(conn: Connection, row: dict[str, Any]) -> tuple[bool, Any]:
    event = _event(conn, row)
    found = len(event["measures"]) if event else 0
    return found >= int(row["at_least"]), found


def _one(conn: Connection, row: dict[str, Any]) -> tuple[bool, Any]:
    found = knowledge.find(conn, str(row["name"]), entity_type=row.get("entity_type"), limit=5)
    exact = [f for f in found if f["label"].lower() == str(row["name"]).lower()]
    seen = [(f["label"], f["datasets"]) for f in exact]
    return len(exact) == 1 and set(row["datasets"]) <= set(exact[0]["datasets"]), seen


def _stands(conn: Connection, row: dict[str, Any]) -> tuple[bool, Any]:
    """Where a version of a product stands against what a catalogue states of a vulnerability:
    ``product`` is the part, vendor and product of its identifier (``a:apache:activemq``)."""
    number, version, expect = str(row["number"]), str(row["version"]), str(row["expect"])
    product = f"object:cpe:{row['product']}"
    hits = exposure.bearing_on(conn, [product]).get(product, [])
    hit = next((h for h in hits if h["number"] == number), None)
    if hit is None:
        return False, "no shown catalogue states it of this product"
    where, _ = version_ranges.stand(
        version, hit["versions"], truncated=hit["truncated"], listed=hit["listed"]
    )
    return where == expect, where


ASKS: dict[str, Callable[[Connection, dict[str, Any]], tuple[bool, Any]]] = {
    "bears_on": _bears_on,
    "behind": _behind,
    "used": _used,
    "countered": _countered,
    "one": _one,
    "stands": _stands,
}


def check(conn: Connection, expected: list[dict[str, Any]]) -> dict[str, Any]:
    """Each expectation with whether it holds and what was found instead."""
    out = []
    for row in expected:
        ask = ASKS.get(str(row.get("ask")))
        if ask is None:
            raise BadExpectation(f"a row asks {row.get('ask')!r}: one of {', '.join(ASKS)}")
        try:
            holds, found = ask(conn, row)
        except KeyError as exc:
            raise BadExpectation(f"a row that asks {row['ask']!r} has no {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise BadExpectation(f"a row that asks {row['ask']!r} cannot be read: {exc}") from exc
        out.append({**row, "holds": holds, "found": found})
    return {"asked": len(out), "hold": sum(r["holds"] for r in out), "rows": out}
