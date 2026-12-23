"""USERPREFS-1 — per-user preferences persistence, on Postgres (ADR-169).

Cross-device sync for the UI's opinion-state that has lived in ``localStorage`` until now (graph
lens flags, theme choice, panel collapse state, corpus path, etc.):

- One ``user_preferences`` row per user in the process's plane schema; it goes with the account.
- Concurrent tab writes stay safe: a plain patch is one upsert, merged in the database; a patch
  with ops writes only if the row is still what it read, and takes the row lock after repeated
  misses.
- Payload is a single free-form JSON object — the client owns the shape, so new preference keys
  don't require a server release. The server never interprets the payload; it just round-trips it.

Kept intentionally naive: no schema validation, no migrations, no versioning. The client-side
store (``useUserPreferencesStore``) treats absent keys as "use the local default" so payload shape
drift is a no-op. ``data_dir`` stays the first argument of every function (the signatures the file
store had); the database comes from the engine registry.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import case, func, literal, select, Text, update
from sqlalchemy.dialects.postgresql import ARRAY, insert as pg_insert, JSONB

from podcast_scraper.db import read_connection, read_with_retry, rw_engine
from podcast_scraper.db.schema import user_preferences
from podcast_scraper.server import app_roles
from podcast_scraper.server.app_user_store import User

#: An admin's "Show items in review" (batch 4): ``true`` reads them as the admin, anything else
#: as the public. The one key the server reads; it means nothing for any other role.
SHOW_ITEMS_IN_REVIEW = "show_items_in_review"

#: The file the store kept before the database; the importer reads it.
_FILE_NAME = "preferences.json"


def with_review_choice(data_dir: Path, user: Optional[User]) -> Optional[User]:
    """``user`` carrying their "Show items in review" (an admin's alone; one read of their row), for
    ``viewer_of``. A stored user has it off; a request's user gets it from ``get_current_user``."""
    if user is None or not app_roles.is_admin(user.role):
        return user
    shows = get_preferences(data_dir, user.user_id).get(SHOW_ITEMS_IN_REVIEW) is True
    return replace(user, shows_review=shows)


def get_preferences(data_dir: Path, user_id: str) -> dict[str, Any]:
    """Return the user's preferences payload, or ``{}`` when unset."""

    def read(engine: Any) -> dict[str, Any]:
        with read_connection(engine) as conn:
            payload = conn.execute(
                select(user_preferences.c.payload).where(user_preferences.c.user_id == user_id)
            ).scalar()
        return payload if isinstance(payload, dict) else {}

    return read_with_retry(read)


def _store(conn: Any, user_id: str, payload: dict[str, Any]) -> None:
    conn.execute(
        pg_insert(user_preferences)
        .values(user_id=user_id, payload=payload)
        .on_conflict_do_update(
            index_elements=[user_preferences.c.user_id],
            set_={"payload": payload, "updated_at": func.now()},
        )
    )


def replace_preferences(data_dir: Path, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Replace the user's preferences with ``payload``. Returns the stored value."""
    if not isinstance(payload, dict):
        raise ValueError("preferences payload must be an object")
    with rw_engine().begin() as conn:
        _store(conn, user_id, payload)
    return payload


def _identity(item: Any, match: list[str] | None, fold_case: bool) -> Any:
    def norm(v: Any) -> Any:
        # Typed: JSON's true is not 1, and Python's == says it is.
        return (type(v).__name__, v.strip().casefold() if fold_case and isinstance(v, str) else v)

    if not match:
        return norm(item)
    if not isinstance(item, dict) or any(f not in item for f in match):
        return _NO_IDENTITY
    return tuple(norm(item[f]) for f in match)


#: An item without every matched field: equal to nothing, so it is never dropped by mistake. Two
#: items both lacking a field were equal before, and a value lacking it dropped them all (review,
#: 2026-11-19).
_NO_IDENTITY = object()


def apply_ops(payload: dict[str, Any], ops: list[Any]) -> dict[str, Any]:
    """Pure: ``payload`` with each item-level op applied in order (see ``PreferenceOp``).

    A key holding the wrong type for its op (a list op on a string, say) starts over empty: the
    client owns the shape, and an unreadable value is what it would have replaced anyway.
    """
    out = dict(payload)
    for op in ops:
        kind, key = op.op, op.key
        if kind in ("push_front", "remove"):
            if op.value is None:
                raise ValueError(f"{kind} needs a value")
            current = out.get(key)
            items = list(current) if isinstance(current, list) else []
            ident = _identity(op.value, op.match, op.fold_case)
            if ident is _NO_IDENTITY:
                raise ValueError(f"{kind} with match needs an object value with every match field")
            if kind == "remove" and key not in out:
                continue
            items = [x for x in items if _identity(x, op.match, op.fold_case) != ident]
            if kind == "push_front":
                items.insert(0, op.value)
                if op.max is not None:
                    items = items[: op.max]
            out[key] = items
        elif kind == "clear":
            out[key] = []
        elif kind == "set_field":
            if op.field is None:
                raise ValueError("set_field needs a field")
            current = out.get(key)
            obj = dict(current) if isinstance(current, dict) else {}
            if op.value is None:
                obj.pop(op.field, None)
            else:
                obj[op.field] = op.value
            out[key] = obj
        elif kind == "increment":
            current = out.get(key)
            base = (
                current
                if isinstance(current, (int, float)) and not isinstance(current, bool)
                else 0
            )
            out[key] = base + op.by
    return out


def patch_preferences(
    data_dir: Path, user_id: str, updates: dict[str, Any], ops: list[Any] | None = None
) -> dict[str, Any]:
    """Shallow-merge ``updates`` into the user's preferences, apply ``ops``, return the new state.

    Keys whose value is ``None`` are DELETED from the stored payload — the client uses
    that to reset a specific preference to its local default without touching others.
    Any other value type (bool, string, number, nested object, array) is stored as-is.
    ``ops`` (item-level edits, ``apply_ops``) run after the merge on the payload as read, and the
    result is written only if the row is still that payload, so two devices editing one list keep
    both changes.

    The row lock lasts one statement. Held across Python between statements, every waiting patch
    queued behind a thread waiting for the GIL: 40 concurrent first patches under CPU load took up
    to 3.9 s (database's review, 2026-12-18)."""
    if not isinstance(updates, dict):
        raise ValueError("preferences patch must be an object")
    if not ops:
        with rw_engine().begin() as conn:
            return _merge_in_one_statement(conn, user_id, updates)
    for _ in range(_SWAP_TRIES):
        with rw_engine().begin() as conn:
            current = conn.execute(
                select(user_preferences.c.payload).where(user_preferences.c.user_id == user_id)
            ).scalar()
            merged = apply_ops(_merged(current, updates), ops)
            if _swap(conn, user_id, current, merged):
                return merged
    # Contended past the tries: the row lock guarantees progress.
    with rw_engine().begin() as conn:
        conn.execute(
            pg_insert(user_preferences)
            .values(user_id=user_id, payload={})
            .on_conflict_do_nothing(index_elements=[user_preferences.c.user_id])
        )
        current = conn.execute(
            select(user_preferences.c.payload)
            .where(user_preferences.c.user_id == user_id)
            .with_for_update()
        ).scalar()
        merged = apply_ops(_merged(current, updates), ops)
        _store(conn, user_id, merged)
    return merged


#: Compare-and-swap attempts for a patch with ops before it takes the row lock.
_SWAP_TRIES = 3


def _merged(current: Any, updates: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(current) if isinstance(current, dict) else {}
    for key, value in updates.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def _merge_in_one_statement(conn: Any, user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    """The shallow merge as one upsert: ``||`` sets the keys, ``- text[]`` deletes the ``None``
    ones; a stored payload that is not an object starts over empty, as :func:`_merged` does."""
    sets = {k: v for k, v in updates.items() if v is not None}
    removed = [k for k, v in updates.items() if v is None]
    payload = user_preferences.c.payload
    base = case((func.jsonb_typeof(payload) == "object", payload), else_=literal({}, JSONB))
    new = base.op("||", return_type=JSONB)(literal(sets, JSONB)).op("-", return_type=JSONB)(
        literal(removed, ARRAY(Text))
    )
    stored = conn.execute(
        pg_insert(user_preferences)
        .values(user_id=user_id, payload=sets)
        .on_conflict_do_update(
            index_elements=[user_preferences.c.user_id],
            set_={"payload": new, "updated_at": func.now()},
        )
        .returning(user_preferences.c.payload)
    ).scalar()
    return stored if isinstance(stored, dict) else {}


def _swap(conn: Any, user_id: str, current: Any, merged: dict[str, Any]) -> bool:
    """Write ``merged`` only if the row is still ``current`` (no row: only if none appeared)."""
    if current is None:
        written = conn.execute(
            pg_insert(user_preferences)
            .values(user_id=user_id, payload=merged)
            .on_conflict_do_nothing(index_elements=[user_preferences.c.user_id])
            .returning(user_preferences.c.user_id)
        ).scalar()
    else:
        written = conn.execute(
            update(user_preferences)
            .where(
                user_preferences.c.user_id == user_id,
                user_preferences.c.payload == literal(current, JSONB),
            )
            .values(payload=merged, updated_at=func.now())
            .returning(user_preferences.c.user_id)
        ).scalar()
    return written is not None
