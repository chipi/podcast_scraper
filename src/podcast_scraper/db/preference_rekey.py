"""CADR-003 decision 5: the topic ids ``user_preferences`` holds, rewritten through 0066's
old-to-new map (``.podcast_scraper/upgrade-outcomes/0066_topic_ids_one_per_label.topic_map.json``,
``{"topic:old": "topic:new"}``, read as plain one to one).

Three keys hold topic ids:

- ``ui.recentSubjects`` (Workbench) and ``lp.recent.viewed`` (Player): lists of
  ``{kind, id, label?}``; a ``kind`` topic entry's ``id`` is mapped, and the list is deduped by
  ``(kind, id)``.
- ``ui.recentHandoffs`` (Workbench): a list of ``{trail, target, label?, ts?}``; ``target`` is a
  free string, mapped only when it equals a map key, and the list is deduped by
  ``(trail, target)``.

A later entry that repeats an earlier one is dropped and the first is kept with its label, as each
store's own push does. A key in which no entry maps is left exactly as stored, repeats included.

``user_preferences`` is a plane table, so 0066 cannot write it with receipts; this module keeps
its own: :func:`apply` writes every changed row's payload before and after to a receipts file,
and :func:`undo` restores ``before`` only where the row still holds ``after``. Each plane's
database is rewritten by its own run (``scripts/ops/rekey_user_preferences.py``).

Nothing the corpus migrations import reaches this module: it is outside their code digest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from sqlalchemy import func, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db.engines import rw_engine
from podcast_scraper.db.schema import user_preferences

_SUBJECT_KEYS = ("ui.recentSubjects", "lp.recent.viewed")
_HANDOFF_KEY = "ui.recentHandoffs"


@dataclass(frozen=True)
class Change:
    """One user's payload as stored and as the map rewrites it."""

    user_id: str
    before: Dict[str, Any]
    after: Dict[str, Any]


def read_topic_map(path: Path) -> Dict[str, str]:
    """0066's map file; anything but an object of strings to strings is refused."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
    ):
        raise ValueError(f"{path}: not an object of topic id to topic id")
    return dict(raw)


def _rekey_list(
    items: Any,
    mapped: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
    identity: Callable[[Dict[str, Any]], Tuple[Any, ...]],
) -> Optional[List[Any]]:
    if not isinstance(items, list):
        return None
    out: List[Any] = []
    moved = False
    for item in items:
        if isinstance(item, dict):
            new = mapped(item)
            if new is not None:
                item, moved = new, True
        out.append(item)
    if not moved:
        return None
    seen = set()
    kept: List[Any] = []
    for item in out:
        if isinstance(item, dict):
            key = identity(item)
            if key in seen:
                continue
            seen.add(key)
        kept.append(item)
    return kept


def rekey_payload(payload: Mapping[str, Any], topic_map: Mapping[str, str]) -> Optional[dict]:
    """``payload`` with its topic ids mapped (the module docstring), or ``None`` when no id in it
    is a map key. Pure."""

    def subject(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        old = item.get("id")
        new = topic_map.get(old) if item.get("kind") == "topic" and isinstance(old, str) else None
        return {**item, "id": new} if new is not None else None

    def handoff(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        old = item.get("target")
        new = topic_map.get(old) if isinstance(old, str) else None
        return {**item, "target": new} if new is not None else None

    out = dict(payload)
    changed = False
    for key in _SUBJECT_KEYS:
        new_list = _rekey_list(
            payload.get(key), subject, lambda i: (_hashable(i.get("kind")), _hashable(i.get("id")))
        )
        if new_list is not None:
            out[key], changed = new_list, True
    new_handoffs = _rekey_list(
        payload.get(_HANDOFF_KEY),
        handoff,
        lambda i: (_hashable(i.get("trail")), _hashable(i.get("target"))),
    )
    if new_handoffs is not None:
        out[_HANDOFF_KEY], changed = new_handoffs, True
    return out if changed else None


def _hashable(value: Any) -> Any:
    return json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value


def plan(conn: Connection, topic_map: Mapping[str, str], *, lock: bool = False) -> List[Change]:
    """Every user whose payload the map changes, by user id; ``lock`` takes the row locks the
    rewrite needs. One statement."""
    statement = select(user_preferences.c.user_id, user_preferences.c.payload).order_by(
        user_preferences.c.user_id
    )
    if lock:
        statement = statement.with_for_update()
    changes = []
    for user_id, payload in conn.execute(statement).all():
        if not isinstance(payload, dict):
            continue
        after = rekey_payload(payload, topic_map)
        if after is not None:
            changes.append(Change(str(user_id), payload, after))
    return changes


def apply(topic_map: Mapping[str, str], receipts_path: Path) -> int:
    """Rewrite every changed payload in one transaction, after writing the receipts file (each
    user's ``before`` and ``after``). Returns how many rows changed. A receipts file left by a
    transaction that then failed undoes nothing: no row holds its ``after``."""
    with rw_engine().begin() as conn:
        changes = plan(conn, topic_map, lock=True)
        Path(receipts_path).write_text(
            json.dumps(
                [{"user_id": c.user_id, "before": c.before, "after": c.after} for c in changes],
                indent=1,
            ),
            encoding="utf-8",
        )
        for c in changes:
            conn.execute(
                update(user_preferences)
                .where(user_preferences.c.user_id == c.user_id)
                .values(payload=c.after, updated_at=func.now())
            )
    return len(changes)


def undo(receipts_path: Path) -> Tuple[List[str], List[str]]:
    """Restore each receipt's ``before`` where the row still holds its ``after``; a row written
    since is refused, not overwritten. Returns ``(restored, refused)`` user ids. One
    transaction."""
    receipts = json.loads(Path(receipts_path).read_text(encoding="utf-8"))
    restored: List[str] = []
    refused: List[str] = []
    with rw_engine().begin() as conn:
        for r in receipts:
            current = conn.execute(
                select(user_preferences.c.payload)
                .where(user_preferences.c.user_id == r["user_id"])
                .with_for_update()
            ).scalar()
            if current != r["after"]:
                refused.append(r["user_id"])
                continue
            conn.execute(
                update(user_preferences)
                .where(user_preferences.c.user_id == r["user_id"])
                .values(payload=r["before"], updated_at=func.now())
            )
            restored.append(r["user_id"])
    return restored, refused
