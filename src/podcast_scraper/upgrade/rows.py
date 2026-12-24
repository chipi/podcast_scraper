"""Corpus migrations on rows (RFC-135).

A :class:`RowMigration` changes rows in the ``corpus`` schema only through :class:`Rows`, which
reads each row's whole state (``to_jsonb``) before and after the write and appends a receipt.
:func:`run_migration` applies one in a single transaction: its rows, receipts, ledger row in
``corpus_migrations``, the ``corpus_revision`` bump and its ``migration_runs`` row commit together
or not at all. A dry run is the same apply rolled back, then recorded as a ``dry_run`` run.
:func:`undo_migration` restores the last apply's receipts, all or nothing: a row that no longer
holds its receipt's ``after`` refuses the whole undo. Both hold the ``corpus`` lease exclusively
and refuse, never wait, while anyone else holds it.

A table in :data:`PROJECTED_RECEIPTS` keeps only the named columns in its receipts, where a whole
row would make the receipts larger than the table (an ``embeddings`` row is its vector; database,
2026-11-29). A migration may only insert into such a table, so its undo only deletes; a row that
no longer holds its receipt's projection was rewritten since by its own writer and is kept. Its
inserts under one plan row, in a row, share one receipt whose ``after`` is the list of their
projections (database's review R6, 2026-12-03: 0055 wrote 702,992 receipts, one per vector, where
one per item does); the undo judges each member as it would a receipt of its own.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Set, Tuple, Union

from sqlalchemy import (
    and_,
    delete,
    ForeignKeyConstraint,
    func,
    insert,
    or_,
    select,
    Table,
    text,
    UniqueConstraint,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql import column as sql_column, functions as sql_functions, table as sql_table

from podcast_scraper.db import leases
from podcast_scraper.db.engines import migrator_engine  # noqa: F401 - re-exported for the CLI
from podcast_scraper.db.schema import (
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    CORPUS_SCHEMA,
    migration_receipts,
    migration_runs,
    projection_builds,
)
from podcast_scraper.obs.events import emit_event

from . import outcome_hook
from .migration import Migration, MigrationContext, MigrationResult

logger = logging.getLogger(__name__)

#: Per-item surfaces in Postgres refreshed inside the migration's transaction (RFC-135 §6): each
#: gets the open connection and the changed item ids. Their writers register here.
IN_TRANSACTION_SURFACES: list[Tuple[str, Callable[[Connection, frozenset[int]], None]]] = []
#: Surfaces refreshed after the commit (LanceDB, the corpus-wide builds): each gets the engine and
#: the changed item ids. A failure leaves the migration applied and is recorded per surface.
AFTER_COMMIT_SURFACES: list[Tuple[str, Callable[[Engine, frozenset[int]], None]]] = []


@dataclass
class RowScoreboard:
    """The outcome hook's scoreboard on rows (RFC-135 §5): ``score_items`` gives each served
    item's counts keyed by its natural id, with the metric names of the file scoreboard;
    ``gating_metrics`` the ones a migration's outcome is held to."""

    score_items: Callable[[Connection], dict[str, dict[str, int]]]
    gating_metrics: Callable[[], list[str]]


#: The registered row scoreboard (the database session's loaders over Common's scoring); while it
#: is ``None`` a migration on rows is gated on its plan only and the measure is recorded skipped.
SCOREBOARD: Optional[RowScoreboard] = None


class RowsRefused(RuntimeError):
    """The run was refused before it wrote anything (applied already, not applied, lease held)."""


class VerifyFailed(RuntimeError):
    """``verify_rows`` said the change is not present; the apply was rolled back."""


class UndoRefused(RuntimeError):
    """A row changed since the apply; the undo restored nothing."""

    def __init__(self, refused: list[str]) -> None:
        super().__init__(f"{len(refused)} row(s) changed since the apply: {refused[:5]}")
        self.refused = refused


class PlanStopped(outcome_hook.HookStopped):
    """The plan differs from the clone's and no accept file names the difference (exit 4)."""

    def __init__(
        self,
        message: str,
        diff: list[dict[str, Any]],
        inputs: Optional[dict[str, dict[str, str]]] = None,
    ) -> None:
        super().__init__(message)
        self.diff = diff
        # The per-key map this run computed for each differing row; the shipped plan holds a hash.
        self.inputs = inputs or {}


@dataclass
class RowResult:
    """What ``apply_rows`` changed: the item ids drive the derived surfaces."""

    item_ids: Set[int] = field(default_factory=set)
    message: str = ""
    counts: dict[str, int] = field(default_factory=dict)


@dataclass
class RunOutcome:
    """One recorded run: its ``migration_runs`` row and what it wrote (or would have)."""

    run_id: int
    kind: str
    status: str
    receipts: int
    item_ids: frozenset[int]
    result: dict[str, Any]
    #: After-commit surfaces that failed: the migration stays applied (exit 6).
    after_commit_failed: list[str] = field(default_factory=list)
    #: The measure's failures against the outcome: the migration stays applied (exit 5).
    outcome_failed: list[str] = field(default_factory=list)


def _table(name: str) -> Table:
    return corpus_metadata.tables[f"{CORPUS_SCHEMA}.{name}"]


def _pk(table: Table) -> list[str]:
    # Without a primary key the key {} matched (set() == set()) and _where built no condition,
    # so one update or delete reached every row (cluster_members, ingestion 2026-11-30).
    names = [c.name for c in table.primary_key.columns]
    if not names:
        raise RowsRefused(f"rows migrations need a primary key; {table.name} has none")
    return names


def _key_values(table: Table, key: Mapping[str, Any]) -> list[Any]:
    names = _pk(table)
    if set(key) != set(names):
        raise KeyError(f"{table.name}: key {sorted(key)} is not its primary key {names}")
    return [key[n] for n in names]


def _where(table: Table, key: Mapping[str, Any]) -> Any:
    return and_(*(table.c[n] == v for n, v in key.items()))


def _row_name(table: Table, key: Mapping[str, Any]) -> str:
    return f"{table.name}:" + json.dumps(
        _key_values(table, key), separators=(",", ":"), default=str
    )


_NATURAL = "natural_id"
_HAS_NATURAL: dict[str, bool] = {}


def _has_natural_key(table: Table) -> bool:
    """Whether the table has a one-column unique constraint on ``natural_id``."""
    found = _HAS_NATURAL.get(table.fullname)
    if found is None:
        found = _HAS_NATURAL[table.fullname] = any(
            isinstance(c, UniqueConstraint) and [col.name for col in c.columns] == [_NATURAL]
            for c in table.constraints
        )
    return found


#: Server-side functions whose value is the moment of the write, not anything the corpus holds.
CLOCKS = (
    "now",
    "current_timestamp",
    "clock_timestamp",
    "statement_timestamp",
    "transaction_timestamp",
    "localtimestamp",
)
#: Server-side functions whose value is drawn at random on write (``identity_changes.decision_id``).
RANDOM = ("gen_random_uuid", "uuid_generate_v4")
#: Columns an importer stamps from its own clock as it publishes a build (``func.now()`` in its
#: statement, not a default the schema shows): two imports of one corpus differ in them alone.
IMPORT_STAMPED: dict[str, Tuple[str, ...]] = {
    "cluster_builds": ("published_at",),
    "enrichment_builds": ("published_at",),
    "identity_builds": ("published_at",),
    "projection_builds": ("published_at",),
}
_WRITE_SETS: dict[str, frozenset[str]] = {}


def _stamped_on_write(column: Any) -> bool:
    if column.onupdate is not None or column.server_onupdate is not None:
        return True
    arg = getattr(column.server_default, "arg", None)
    stamps = CLOCKS + RANDOM
    if isinstance(arg, sql_functions.FunctionElement):
        return str(arg.name).lower() in stamps
    return arg is not None and any(stamp in str(arg).lower() for stamp in stamps)


def write_set(table: Table) -> frozenset[str]:
    """The columns stamped on write (a clock or random server default, an ``onupdate``, read from
    the schema; :data:`IMPORT_STAMPED`): a plan's input hash leaves them out, as two imports of one
    corpus differ in them and in nothing the corpus holds (dry0066, 2026-12-02). Receipts keep
    them: undo restores the whole row."""
    found = _WRITE_SETS.get(table.fullname)
    if found is None:
        found = _WRITE_SETS[table.fullname] = frozenset(
            c.name for c in table.columns if _stamped_on_write(c)
        ) | frozenset(IMPORT_STAMPED.get(table.name, ()))
    return found


#: Integer columns that name a row with no foreign key to say so: the table they name, or the
#: column whose value names it (``assets``' owner, by ``owner_kind``).
REFERENCES: dict[Tuple[str, str], Union[str, Tuple[str, Mapping[str, str]]]] = {
    ("assets", "owner_id"): (
        "owner_kind",
        {"item": "content_items", "source": "sources", "entity": "entities"},
    ),
    ("identity_clusters", "cluster_id"): "entities",
}


@dataclass(frozen=True)
class _Link:
    """A reference out of a row: its columns, and the table and columns they name. ``via`` is a
    :data:`REFERENCES` entry whose table another column of the row names."""

    columns: Tuple[str, ...]
    table: Optional[str]
    referred: Tuple[str, ...] = ()
    via: Optional[Tuple[str, Tuple[Tuple[str, str], ...]]] = None

    @property
    def label(self) -> str:
        to = self.table or "|".join(sorted(t for _k, t in (self.via or ("", ()))[1]))
        return ",".join(self.columns) + "->" + to

    def target(self, state: Mapping[str, Any]) -> Optional[Tuple[Table, dict[str, Any]]]:
        values = [state.get(c) for c in self.columns]
        if any(v is None for v in values):
            return None
        name = self.table
        if self.via is not None:
            name = dict(self.via[1]).get(str(state.get(self.via[0])))
            if name is None:
                raise RowsRefused(
                    f"{self.label}: no table for {self.via[0]} {state.get(self.via[0])}"
                )
        t = _table(name or "")
        referred = self.referred or tuple(c.name for c in t.primary_key.columns)
        return t, dict(zip(referred, values))


@dataclass(frozen=True)
class _Shape:
    """What naming a table's rows needs, read from the schema once."""

    surrogate: frozenset[str]  # its serial id and its write set
    links: Tuple[_Link, ...]
    linked: frozenset[str]
    natural: bool
    uniques: Tuple[Tuple[str, ...], ...]
    pk: Tuple[str, ...]


_SHAPES: dict[str, _Shape] = {}


def _shape(t: Table) -> _Shape:
    found = _SHAPES.get(t.fullname)
    if found is not None:
        return found
    links = [
        _Link(
            tuple(e.parent.name for e in fk.elements),
            fk.referred_table.name,
            tuple(e.column.name for e in fk.elements),
        )
        for fk in t.constraints
        if isinstance(fk, ForeignKeyConstraint)
    ]
    for (table, column), to in REFERENCES.items():
        if table == t.name:
            if isinstance(to, str):
                links.append(_Link((column,), to))
            else:
                links.append(_Link((column,), None, (), (to[0], tuple(sorted(to[1].items())))))
    links.sort(key=lambda link: (link.columns, link.label))
    serial = {t.autoincrement_column.name} if t.autoincrement_column is not None else set()
    surrogate = frozenset(serial) | write_set(t)
    # Only a column that points at another row of the table (documents.supersedes_id); the columns
    # a self-reference shares with the row's own key (item_id, kind, variant) still name it.
    own = {
        c
        for link in links
        if link.table == t.name
        for c, r in zip(link.columns, link.referred)
        if c != r
    }
    uniques = sorted(
        tuple(c.name for c in u.columns)
        for u in t.constraints
        if isinstance(u, UniqueConstraint) and not ({c.name for c in u.columns} & (surrogate | own))
    )
    found = _SHAPES[t.fullname] = _Shape(
        surrogate=surrogate,
        links=tuple(links),
        linked=frozenset(c for link in links for c in link.columns),
        natural=_has_natural_key(t),
        uniques=tuple(uniques),
        pk=tuple(c.name for c in t.primary_key.columns),
    )
    return found


def _cache_key(t: Table, key: Mapping[str, Any]) -> Tuple[str, str]:
    return t.name, json.dumps(sorted(key.items()), separators=(",", ":"), default=str)


class _Names:
    """Rows named by what the corpus holds, not by the surrogate ids an import drew, so a plan is
    the same on two imports of one corpus whatever their sequences stood at: a row by its
    ``natural_id``; else by its first unique key whose values are all set, else by its primary key
    when no column of it is a serial id or stamped on write, each with a reference in it given as
    the referenced row's name; else by the sha256 of its :meth:`content`. Cached for the run; a
    table with a natural key is loaded whole the first time a reference names one of its rows."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        self._refs: dict[Tuple[str, str], Any] = {}
        self._loaded: Set[str] = set()
        self._naming: Set[Tuple[str, str]] = set()

    def plan_name(
        self, t: Table, key: Mapping[str, Any], state: Optional[Mapping[str, Any]]
    ) -> str:
        """``<table>:<the row's name, a JSON list>``; :func:`_row_name` with no state."""
        if state is None:
            return _row_name(t, key)
        ref = self.ref(t, state)
        return f"{t.name}:" + json.dumps(
            ref if isinstance(ref, list) else [ref], separators=(",", ":"), default=str
        )

    def content(self, t: Table, state: Mapping[str, Any]) -> dict[str, Any]:
        """The row as an input hashes it: less its serial id, its write set and every column a
        reference holds, with each reference's target named instead."""
        shape = _shape(t)
        out = {k: v for k, v in state.items() if k not in shape.surrogate and k not in shape.linked}
        for link in shape.links:
            out[link.label] = self._target(link, state)
        return out

    def ref(self, t: Table, state: Mapping[str, Any]) -> Any:
        shape = _shape(t)
        if shape.natural and state.get(_NATURAL) is not None:
            return state[_NATURAL]
        for cols in shape.uniques:
            if all(state.get(c) is not None for c in cols):
                return self._key(t, shape, cols, state)
        if not set(shape.pk) & shape.surrogate:
            return self._key(t, shape, shape.pk, state)
        return _sha(self.content(t, state))

    def _key(
        self, t: Table, shape: _Shape, cols: Sequence[str], state: Mapping[str, Any]
    ) -> list[Any]:
        """The values of ``cols`` in order; a reference among them given once, as its target's
        name, where its first column stands."""
        out: list[Any] = []
        done: Set[_Link] = set()
        for c in cols:
            links = [k for k in shape.links if c in k.columns and k.table != t.name]
            if not links:
                out.append(state.get(c))
                continue
            for link in links:
                if link not in done:
                    done.add(link)
                    out.append(self._target(link, state))
        return out

    def _target(self, link: _Link, state: Mapping[str, Any]) -> Any:
        got = link.target(state)
        if got is None:
            return None
        t, key = got
        at = _cache_key(t, key)
        if at in self._refs:
            return self._refs[at]
        shape = _shape(t)
        if shape.natural and t.name not in self._loaded and set(key) == set(shape.pk):
            self._load(t, shape)
            if at in self._refs:
                return self._refs[at]
        if at in self._naming:
            raise RowsRefused(f"{t.name} {key}: its name refers back to itself")
        self._naming.add(at)
        try:
            row = self.conn.execute(
                select(func.to_jsonb(t.table_valued())).select_from(t).where(_where(t, key))
            ).scalar_one_or_none()
            ref = None if row is None else self.ref(t, row)
        finally:
            self._naming.discard(at)
        self._refs[at] = ref
        return ref

    def _load(self, t: Table, shape: _Shape) -> None:
        self._loaded.add(t.name)
        for row in self.conn.execute(select(*(t.c[n] for n in shape.pk), t.c[_NATURAL])):
            self._refs[_cache_key(t, dict(zip(shape.pk, row[:-1])))] = row[-1]


#: Prefix of an item's plan key until :meth:`Rows.plan` names it by its natural id; an item deleted
#: by the run keeps it (``item_id:<id>``).
_ITEM = "item_id:"


def _meta(
    names: _Names,
    table: Table,
    key: Mapping[str, Any],
    state: Mapping[str, Any],
    item: Optional[int] = None,
) -> str:
    """The plan row a row belongs to: the item the migration named for it (a table with no
    ``item_id`` column, ``corpus.embeddings``), else the row's own item, else the row itself by
    its :meth:`_Names.plan_name`."""
    if item is None:
        item = state.get("item_id")
    return f"{_ITEM}{item}" if isinstance(item, int) else names.plan_name(table, key, state)


def _keyed(scored: Mapping[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """A scoreboard's per-item counts under the plan's keys (the natural id's sha256)."""
    return {outcome_hook.plan_key(k): v for k, v in scored.items()}


def _sha(state: Mapping[str, Any]) -> str:
    raw = json.dumps(state, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


#: Tables whose receipts hold these columns only (insert-only for a migration; see the docstring).
PROJECTED_RECEIPTS: dict[str, Tuple[str, ...]] = {
    "embeddings": ("kind", "object_id", "model", "text_hash", "dims"),
}


def _receipt_state(table: Table, state: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """``state`` as a receipt keeps it: whole, or the table's projection."""
    columns = PROJECTED_RECEIPTS.get(table.name)
    if state is None or columns is None:
        return state
    return {c: state.get(c) for c in columns}


def _refuse_projected(table: Table, what: str) -> None:
    if table.name in PROJECTED_RECEIPTS:
        raise RowsRefused(
            f"{table.name}: a migration only inserts into it (its receipts keep "
            f"{', '.join(PROJECTED_RECEIPTS[table.name])}, which cannot restore a {what})"
        )


def _state(conn: Connection, table: Table, key: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The row's whole state, locked for the rest of the transaction; ``None`` when absent."""
    _key_values(table, key)  # refuses a key that is not the table's primary key
    state: Optional[dict[str, Any]] = conn.execute(
        select(func.to_jsonb(table.table_valued()))
        .select_from(table)
        .where(_where(table, key))
        .with_for_update()
    ).scalar_one_or_none()
    return state


#: Inserts into one table after which :meth:`Rows.insert` runs ``ANALYZE`` on it, then every
#: ``_ANALYZE_EVERY``.
_ANALYZE_AT = frozenset({1_000, 16_000, 128_000})
_ANALYZE_EVERY = 128_000


class Rows:
    """The only way a row migration writes: every change leaves a receipt (RFC-135 §1).

    ``receipts`` counts changed rows, ``receipt_rows`` the receipts written: one per row, except a
    run of inserts into a :data:`PROJECTED_RECEIPTS` table under one plan row, which share one
    whose ``after`` is the list of their projections. That receipt is held until another receipt
    is written or :meth:`flush` runs, so ``seq`` follows the order of the writes."""

    def __init__(self, conn: Connection, migration_id: int, run_id: int) -> None:
        self.conn = conn
        self._migration_id = migration_id
        self._run_id = run_id
        self.receipts = 0
        self.receipt_rows = 0
        self.by_table: dict[str, int] = {}
        self._held: Optional[Tuple[Table, str, list[dict[str, Any]]]] = None
        # The plan's evidence (RFC-135 §5): the sha256 of every row read before its write, and
        # what was written, each under the item it belongs to.
        self.reads: dict[str, dict[str, str]] = {}
        self.writes: dict[str, dict[str, int]] = {}
        self.written: dict[str, list[str]] = {}
        self._seen: Set[str] = set()
        self._dependents: dict[str, list[Tuple[str, str, list[str], list[str]]]] = {}
        self._inserted: dict[str, int] = {}
        self._names = _Names(conn)

    def _analyze_as_it_grows(self, t: Table) -> None:
        """``ANALYZE`` a table this run fills, at growing counts. Its statistics are the ones from
        before the transaction: for a table that was empty, the planner looks a receipt's row up
        by a one-column index and filters the rest, so each insert walks every row inserted so far
        (0055's gate, 2026-11-29: 5 to 25 ms a row, quadratic). ``ANALYZE`` in the transaction
        sees its own rows (as Common's GI import does)."""
        n = self._inserted[t.name] = self._inserted.get(t.name, 0) + 1
        if n not in _ANALYZE_AT and n % _ANALYZE_EVERY:
            return
        name = f"{t.schema}.{t.name}"
        if not self.conn.execute(
            text("SELECT has_table_privilege(:t, 'MAINTAIN')"), {"t": name}
        ).scalar_one():
            # Without the privilege ANALYZE skips the table with a warning only.
            raise RowsRefused(f"{t.name}: this role cannot ANALYZE {name} (GRANT MAINTAIN)")
        self.conn.execute(text(f'ANALYZE "{t.schema}"."{t.name}"'))

    def _read(
        self, t: Table, key: Mapping[str, Any], item: Optional[int] = None
    ) -> Optional[dict[str, Any]]:
        state = _state(self.conn, t, key)
        name = _row_name(t, key)
        # The first read is the input; later reads of the same row see this run's own writes.
        if state is not None and name not in self._seen:
            self._seen.add(name)
            names = self._names
            self.reads.setdefault(_meta(names, t, key, state, item), {})[
                names.plan_name(t, key, state)
            ] = _sha(names.content(t, state))
        return state

    def get(self, table: str, **key: Any) -> Optional[dict[str, Any]]:
        """The row's state (locked), or ``None``."""
        return self._read(_table(table), key)

    def update(
        self,
        table: str,
        key: Mapping[str, Any],
        values: Mapping[str, Any],
        *,
        item: Optional[int] = None,
    ) -> bool:
        """Update one row; ``False``, and no receipt, when nothing changed. ``item`` (a
        ``content_items.item_id``) is the plan item of a row whose table has no ``item_id``."""
        t = _table(table)
        _refuse_projected(t, "row it updated")
        before = self._read(t, key, item)
        if before is None:
            raise LookupError(f"{table} {dict(key)}: no such row")
        changed = sorted(n for n in _pk(t) if n in values and values[n] != before[n])
        if changed:
            raise RowsRefused(f"{table} {dict(key)}: update changes its primary key {changed}")
        self.conn.execute(update(t).where(_where(t, key)).values(**values))
        after = _state(self.conn, t, key)
        if after == before:
            return False
        self._receipt(t, key, before, after, item)
        return True

    def insert(
        self, table: str, values: Mapping[str, Any], *, item: Optional[int] = None
    ) -> dict[str, Any]:
        """Insert one row; returns its primary key. ``item`` as for :meth:`update`."""
        t = _table(table)
        # Through _pk, so a table without a key is refused before the INSERT (R2's review).
        pk = [t.c[n] for n in _pk(t)]
        got = self.conn.execute(insert(t).values(**values).returning(*pk)).one()
        key = {c.name: getattr(got, c.name) for c in pk}
        # A row this run made is not an input: a later read of it must not enter the plan.
        self._seen.add(_row_name(t, key))
        self._analyze_as_it_grows(t)
        self._receipt(t, key, None, _state(self.conn, t, key), item)
        return key

    def delete(self, table: str, key: Mapping[str, Any], *, item: Optional[int] = None) -> bool:
        """Delete one row; ``False`` when it was absent. ``item`` as for :meth:`update`."""
        t = _table(table)
        _refuse_projected(t, "row it deleted")
        before = self._read(t, key, item)
        if before is None:
            return False
        self._refuse_dependents(t, key, before)
        self.conn.execute(delete(t).where(_where(t, key)))
        self._receipt(t, key, before, None, item)
        return True

    def _refuse_dependents(
        self, t: Table, key: Mapping[str, Any], before: Mapping[str, Any]
    ) -> None:
        """Refuse a delete the database would carry to other rows (ON DELETE CASCADE, SET NULL or
        SET DEFAULT): those rows would change with no receipt, and the undo would miss them."""
        name = f"{t.schema}.{t.name}"
        if name not in self._dependents:
            self._dependents[name] = [
                (r.child, r.action, list(r.child_cols), list(r.parent_cols))
                for r in self.conn.execute(_DEPENDENTS, {"parent": name})
            ]
        for child, action, child_cols, parent_cols in self._dependents[name]:
            schema, rel = child.split(".", 1)
            dep = sql_table(rel, *(sql_column(c) for c in child_cols), schema=schema)
            where = and_(*(dep.c[c] == before[p] for c, p in zip(child_cols, parent_cols)))
            n = self.conn.execute(select(func.count()).select_from(dep).where(where)).scalar_one()
            if n:
                raise RowsRefused(
                    f"{t.name} {dict(key)}: {rel} has {n} row(s) the delete would {action}; "
                    "change them through ctx.rows first"
                )

    def plan(self) -> list[dict[str, Any]]:
        """The run's plan in the outcome hook's shape: one row per item it read or wrote, keyed by
        the item's natural id (the row scoreboard's key), with the receipts per table (``counts``),
        the sha256 of its :meth:`plan_inputs` map (``inputs_sha256``), and the sha256 of the
        sorted plan names of the rows written (``written_sha256``): two plans that write the same
        number of rows for an item but not the same rows differ in ``written_sha256`` alone. The
        map itself is the gate report's, not the outcome's (0066's is 40 MB). (Not ``keys``: a
        field named for a key holding 64 hex characters is gitleaks' generic-api-key, in every
        report and outcome.)"""
        metas = self._plan_metas()
        rows = [
            {
                "meta": meta,
                "counts": dict(sorted(self.writes.get(k, {}).items())),
                "inputs_sha256": _sha(dict(sorted(self.reads.get(k, {}).items()))),
                "written_sha256": hashlib.sha256(
                    "\n".join(sorted(self.written.get(k, []))).encode("utf-8")
                ).hexdigest(),
            }
            for k, meta in metas.items()
        ]
        return sorted(rows, key=lambda r: str(r["meta"]))

    def plan_inputs(self) -> dict[str, dict[str, str]]:
        """Per plan row (by its ``meta``), the sha256 of each row read less its write set, its
        serial id and its references' surrogate ids (:meth:`_Names.content`), under the row's
        :meth:`_Names.plan_name`."""
        return {
            meta: dict(sorted(self.reads.get(k, {}).items()))
            for k, meta in sorted(self._plan_metas().items(), key=lambda kv: kv[1])
        }

    def _plan_metas(self) -> dict[str, str]:
        """:meth:`_metas` under :func:`outcome_hook.plan_key`: a shipped plan holds no GUID."""
        return {k: outcome_hook.plan_key(m) for k, m in self._metas().items()}

    def _metas(self) -> dict[str, str]:
        """Each plan key with its ``meta``: an item's natural id for ``item_id:<id>``."""
        keys = set(self.reads) | set(self.writes)
        ids = [int(k[len(_ITEM) :]) for k in keys if k.startswith(_ITEM)]
        items = _table("content_items")
        natural = dict(
            self.conn.execute(
                select(items.c.item_id, items.c.natural_id).where(items.c.item_id.in_(ids))
            ).all()
        )
        return {
            k: str(natural.get(int(k[len(_ITEM) :]), k)) if k.startswith(_ITEM) else k for k in keys
        }

    def _receipt(
        self,
        table: Table,
        key: Mapping[str, Any],
        before: Optional[dict[str, Any]],
        after: Optional[dict[str, Any]],
        item: Optional[int] = None,
    ) -> None:
        self.receipts += 1
        self.by_table[table.name] = self.by_table.get(table.name, 0) + 1
        meta = _meta(self._names, table, key, before or after or {}, item)
        counts = self.writes.setdefault(meta, {})
        counts[table.name] = counts.get(table.name, 0) + 1
        self.written.setdefault(meta, []).append(self._names.plan_name(table, key, before or after))
        projected = _receipt_state(table, after)
        if table.name in PROJECTED_RECEIPTS and before is None and projected is not None:
            if self._held is not None and (self._held[0].name, self._held[1]) != (table.name, meta):
                self.flush()
            if self._held is None:
                self._held = (table, meta, [])
            self._held[2].append(projected)
            return
        self.flush()
        self._write_receipt(
            table,
            json.dumps(_key_values(table, key), separators=(",", ":"), default=str),
            _receipt_state(table, before),
            projected,
        )

    def flush(self) -> None:
        """Write the held receipt, if any. The runner calls it when ``apply_rows`` returns."""
        if self._held is None:
            return
        table, meta, states = self._held
        self._held = None
        self._write_receipt(table, json.dumps({"plan": meta}, separators=(",", ":")), None, states)

    def _write_receipt(self, table: Table, target_key: str, before: Any, after: Any) -> None:
        self.receipt_rows += 1
        self.conn.execute(
            insert(migration_receipts).values(
                migration_id=self._migration_id,
                run_id=self._run_id,
                seq=self.receipt_rows,
                target_table=table.name,
                target_key=target_key,
                before=before,
                after=after,
            )
        )


_DEPENDENTS = text("""
    SELECT n.nspname || '.' || cr.relname AS child,
           CASE c.confdeltype WHEN 'c' THEN 'cascade to' WHEN 'n' THEN 'set to NULL'
                ELSE 'set to its default' END AS action,
           array_agg(a.attname::text ORDER BY k.ord) AS child_cols,
           array_agg(af.attname::text ORDER BY k.ord) AS parent_cols
    FROM pg_constraint c
    JOIN pg_class cr ON cr.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = cr.relnamespace
    CROSS JOIN LATERAL unnest(c.conkey, c.confkey)
        WITH ORDINALITY AS k(child_att, parent_att, ord)
    JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.child_att
    JOIN pg_attribute af ON af.attrelid = c.confrelid AND af.attnum = k.parent_att
    WHERE c.contype = 'f' AND c.confrelid = to_regclass(:parent)
      AND c.confdeltype IN ('c', 'n', 'd')
    GROUP BY c.conname, n.nspname, cr.relname, c.confdeltype
    ORDER BY child, c.conname
    """)


@dataclass
class RowContext:
    """What ``apply_rows`` gets: the open transaction's connection and :class:`Rows`, and the
    run's ``options`` (``upgrade run --database``'s inputs, e.g. ``search_index``)."""

    conn: Connection
    rows: Rows
    dry_run: bool
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger("upgrade.rows"))
    options: Mapping[str, Any] = field(default_factory=dict)


class RowMigration(Migration):
    """A corpus migration over rows. Subclasses implement :meth:`apply_rows` and, for a checkable
    outcome, :meth:`verify_rows`; they write only through ``ctx.rows``."""

    kind = "rows"

    def apply(self, ctx: MigrationContext) -> MigrationResult:
        """Row migrations run through :func:`run_migration`, not the file runner."""
        raise TypeError(f"{self.id} is a migration on rows: run it with upgrade.rows.run_migration")

    @abstractmethod
    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Change rows through ``ctx.rows`` (idempotent: a second apply changes nothing)."""
        raise NotImplementedError

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """SQL assertions that the change is present; default: none defined."""
        return True, "no verification defined"


def bump_corpus_revision(conn: Connection) -> bool:
    """Advance the corpus revision counter; ``False`` on a database not yet at corpus_0007."""
    name = f"{CORPUS_SCHEMA}.corpus_revision"
    if conn.execute(select(func.to_regclass(name))).scalar() is None:
        return False
    rev = corpus_revision  # one row, id 1
    conn.execute(
        update(rev).where(rev.c.id == 1).values(revision=rev.c.revision + 1, updated_at=func.now())
    )
    return True


#: The tables that cascade from a projections build.
_PROJECTION_TABLES = frozenset(
    t.name
    for t in corpus_metadata.tables.values()
    if any(fk.column.table is projection_builds for fk in t.foreign_keys)
)


def _drop_projection_builds(conn: Connection, receipts: Sequence[Any]) -> list[int]:
    """Delete every projections build (each projection table cascades from its build); the ids.

    The projections are derived and hold no receipts, but they name the rows an undo deletes (an
    entity an apply inserted, counted by a build after it: 0073 on c_mv_b, 2026-12-18), so the
    undo drops them first and builds them again in its own transaction. Not when the run's own
    receipts are projection rows (0070's type rows): that undo restores the build as it was."""
    if any(r.target_table in _PROJECTION_TABLES for r in receipts):
        return []
    name = f"{CORPUS_SCHEMA}.projection_builds"
    if conn.execute(select(func.to_regclass(name))).scalar() is None:
        return []
    gone = conn.execute(delete(projection_builds).returning(projection_builds.c.build_id))
    return sorted(int(r[0]) for r in gone)


def _ledger_row(conn: Connection, natural_id: str) -> Optional[Any]:
    return conn.execute(
        select(corpus_migrations)
        .where(corpus_migrations.c.natural_id == natural_id)
        .with_for_update()
    ).one_or_none()


def _new_run(conn: Connection, natural_id: str, kind: str, **fields: Any) -> int:
    run_id: int = conn.execute(
        insert(migration_runs)
        .values(natural_id=natural_id, kind=kind, status="ok", **fields)
        .returning(migration_runs.c.run_id)
    ).scalar_one()
    return run_id


def _record(
    engine: Engine, natural_id: str, kind: str, status: str, result: dict[str, Any], **fields: Any
) -> int:
    """A run row in a transaction of its own: a dry run, a refusal or a failure."""
    with engine.begin() as conn:
        run_id: int = conn.execute(
            insert(migration_runs)
            .values(
                natural_id=natural_id,
                kind=kind,
                status=status,
                result=result,
                finished_at=func.now(),
                **fields,
            )
            .returning(migration_runs.c.run_id)
        ).scalar_one()
    return run_id


def _set_ledger(conn: Connection, natural_id: str, status: str, run_id: int, **fields: Any) -> int:
    stmt = pg_insert(corpus_migrations).values(
        natural_id=natural_id, status=status, last_run_id=run_id, finished_at=func.now(), **fields
    )
    migration_id: int = conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[corpus_migrations.c.natural_id],
            set_={"status": status, "last_run_id": run_id, "finished_at": func.now(), **fields},
        ).returning(corpus_migrations.c.migration_id)
    ).scalar_one()
    return migration_id


def _lease(engine: Engine, natural_id: str, kind: str) -> Tuple[str, int]:
    holder = f"upgrade:{uuid.uuid4().hex[:12]}"
    try:
        held = leases.acquire(
            engine, [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)], holder
        )
    except leases.LeaseRefused as exc:
        _record(engine, natural_id, kind, "refused", {"error": str(exc)})
        raise RowsRefused(str(exc)) from exc
    return holder, held


def _emit(outcome: RunOutcome, natural_id: str) -> None:
    emit_event(
        "corpus_migration.run",
        migration=natural_id,
        run_id=outcome.run_id,
        kind=outcome.kind,
        status=outcome.status,
        receipts=outcome.receipts,
        items=len(outcome.item_ids),
        after_commit_failed=outcome.after_commit_failed or None,
        outcome_failed=len(outcome.outcome_failed) or None,
    )


def _after_commit(
    engine: Engine, run_id: int, result: dict[str, Any], items: frozenset[int]
) -> list[str]:
    """Run every after-commit surface; record each result on the run; return the failed names."""
    if not AFTER_COMMIT_SURFACES:
        return []
    done: dict[str, str] = {}
    for name, refresh in AFTER_COMMIT_SURFACES:
        try:
            refresh(engine, items)
            done[name] = "ok"
        except Exception as exc:  # noqa: BLE001 - recorded; the step is re-run on its own
            logger.exception("after-commit surface %s failed", name)
            done[name] = f"failed: {type(exc).__name__}: {exc}"
    result["after_commit"] = done
    with engine.begin() as conn:
        conn.execute(
            update(migration_runs).where(migration_runs.c.run_id == run_id).values(result=result)
        )
    return [n for n, r in done.items() if r != "ok"]


@dataclass
class Regime:
    """What the outcome hook's static checks established for one row migration (RFC-135 §5):
    the shipped outcome and, for a plan that differs from the clone's, the operator's accept."""

    outcome: dict[str, Any]
    outcome_sha: str
    code_digest: str
    accept: Optional[dict[str, Any]] = None


def prepare_regime(
    migration: RowMigration,
    applied: Set[str],
    pending_ids: list[str],
    *,
    outcome_file: Optional[Path] = None,
    accept_file: Optional[Path] = None,
) -> Regime:
    """The static checks of the file regime, for a row migration: a GO outcome measured on clean
    code, this migration first pending, prod's applied set the clone's, the installed code the
    measured code (``HookRefused``, exit 3). The plan is compared inside the run's transaction."""
    outcome, sha = outcome_hook.load_outcome(migration.id, outcome_file)
    if pending_ids and pending_ids[0] != migration.id:
        raise outcome_hook.HookRefused(f"{migration.id}: run {pending_ids[0]} first")
    if set(outcome["applied_before"]) != set(applied):
        missing = sorted(set(outcome["applied_before"]) - set(applied))
        extra = sorted(set(applied) - set(outcome["applied_before"]))
        raise outcome_hook.HookRefused(
            f"{migration.id}: prod's applied migrations differ from the clone's "
            f"(missing {missing}, extra {extra})"
        )
    digest = outcome_hook.migration_digest(migration)
    if digest != outcome["code_digest"]:
        raise outcome_hook.HookRefused(
            f"{migration.id}: the installed code is not the code that was measured"
        )
    accept = None
    if accept_file is not None:
        try:
            accept = json.loads(Path(accept_file).read_bytes())
        except (OSError, ValueError) as exc:
            raise outcome_hook.HookStopped(
                f"{migration.id}: the accept file {accept_file} is unreadable ({exc})"
            ) from exc
        if not isinstance(accept, dict):
            raise outcome_hook.HookStopped(f"{migration.id}: the accept file is not an object")
    return Regime(outcome, sha, digest, accept)


def _check_plan(
    migration: RowMigration,
    regime: Regime,
    plan: list[dict[str, Any]],
    inputs: Mapping[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """The plan's difference from the clone's, accepted; ``HookStopped`` (exit 4) when it differs
    and no accept file names the difference."""
    diff = outcome_hook.plan_diff(regime.outcome["plan"], plan)
    if not diff:
        return diff
    if regime.accept is None:
        # The outcome holds each row's inputs as one hash: the keys this run read are printed, to
        # set beside the gate's .gate.inputs.json.
        differing = {
            e["meta"]: inputs.get(e["meta"], {}) for e in diff if e["kind"] != "clone_only"
        }
        lines = []
        for e in diff:
            lines.append(f"  {e['kind']:10} {e['meta']} {e.get('fields', '')}")
            lines += [f"    {k} {v}" for k, v in differing.get(e["meta"], {}).items()]
        raise PlanStopped(
            f"{migration.id}: prod's plan differs from the clone's in {len(diff)} item(s); "
            f"each needs a cause (--accept-plan-diff):\n" + "\n".join(lines),
            diff,
            differing,
        )
    outcome_hook.check_accept(regime.accept, migration.id, regime.outcome_sha, diff)
    return diff


def _measure(
    before: dict[str, dict[str, int]],
    after: dict[str, dict[str, int]],
    metrics: list[str],
    regime: Optional[Regime],
    diff: list[dict[str, Any]],
) -> dict[str, Any]:
    """The file regime's comparison (``outcome_hook.measure``) on the row scoreboard: this run's
    deltas against the clone's, an accepted row that differs only in its inputs held to the
    clone's exactly, a differing one only to no rise, and no inconsistency left after."""
    prod = outcome_hook.deltas(before, after, metrics)
    totals_after = {m: sum(e.get(m, 0) for e in after.values()) for m in metrics}
    measured: dict[str, Any] = {
        "prod_deltas": prod,
        "totals_before": {m: sum(e.get(m, 0) for e in before.values()) for m in metrics},
        "totals_after": totals_after,
        "failures": [],
    }
    if regime is None:
        return measured
    inputs_only = {e["meta"] for e in diff if outcome_hook._inputs_only(e)}
    differing = {e["meta"] for e in diff} - inputs_only
    fails = outcome_hook.compare(prod, regime.outcome["episode_deltas"], differing, metrics)
    if totals_after.get("S1c_inconsistent", 0):
        fails.append(f"S1c is {totals_after['S1c_inconsistent']} after, not 0")
    measured["failures"] = fails
    measured["clone_deltas"] = regime.outcome["episode_deltas"]
    return measured


def _apply_in(
    conn: Connection,
    migration: RowMigration,
    kind: str,
    dry_run: bool,
    regime: Optional[Regime],
    plan: list[dict[str, Any]],
    options: Optional[Mapping[str, Any]] = None,
    inputs: Optional[dict[str, dict[str, str]]] = None,
) -> Tuple[int, dict[str, Any], frozenset[int]]:
    """The apply inside the caller's transaction: ledger and run rows, the rows and receipts, the
    plan (into ``plan``, kept for a refusal's record; its per-key inputs into ``inputs``), the
    in-transaction surfaces, the measure,
    ``verify_rows`` (:class:`VerifyFailed` when it fails) and the revision bump, which only a run
    with receipts makes. Returns the run id, its result and the changed items."""
    stamps = {
        "code_digest": regime.code_digest if regime else None,
        "outcome_sha256": regime.outcome_sha if regime else None,
    }
    row = _ledger_row(conn, migration.id)
    if row is not None and row.status == "applied":
        raise RowsRefused(f"{migration.id} is applied already")
    run_id = _new_run(conn, migration.id, kind, **stamps)
    migration_id = _set_ledger(
        conn, migration.id, "applied", run_id, to_version=migration.to_version or None
    )
    board = SCOREBOARD
    # Scored in the transaction, before and after: a scoreboard that fails rolls the apply back,
    # so a migration on rows is never left applied and unmeasured.
    scored = _keyed(board.score_items(conn)) if board is not None else {}
    rows = Rows(conn, migration_id, run_id)
    res = migration.apply_rows(
        RowContext(conn=conn, rows=rows, dry_run=dry_run, options=dict(options or {}))
    )
    rows.flush()
    plan[:] = rows.plan()
    per_key = rows.plan_inputs()
    if inputs is not None:
        inputs.update(per_key)
    diff = _check_plan(migration, regime, plan, per_key) if regime is not None else []
    items = frozenset(res.item_ids)
    for _name, refresh in IN_TRANSACTION_SURFACES:
        refresh(conn, items)
    if board is not None:
        measured = _measure(
            scored, _keyed(board.score_items(conn)), board.gating_metrics(), regime, diff
        )
    else:
        measured = {"skipped": "no row scoreboard registered: gated on the plan only"}
    result: dict[str, Any] = {
        "measure": measured,
        "message": res.message,
        "counts": res.counts,
        "receipts": rows.receipts,
        "receipts_by_table": rows.by_table,
        "receipt_rows": rows.receipt_rows,
        "items": len(items),
        "item_ids": sorted(items),
    }
    ok, msg = migration.verify_rows(conn)
    if not ok:
        raise VerifyFailed(f"{migration.id}: verify_rows failed: {msg}")
    result["verify"] = {"ok": ok, "message": msg}
    result["corpus_revision_bumped"] = bump_corpus_revision(conn) if rows.receipts else False
    return run_id, result, items


def run_migration(
    engine: Engine,
    migration: RowMigration,
    *,
    dry_run: bool = False,
    regime: Optional[Regime] = None,
    options: Optional[Mapping[str, Any]] = None,
) -> RunOutcome:
    """Apply ``migration``, or dry-run it, under the exclusive ``corpus`` lease (RFC-135 §3).
    ``options`` reach ``apply_rows`` as ``ctx.options``.

    Raises :class:`RowsRefused` when it is applied already, the lease is held or a write is one
    ``Rows`` cannot undo, :class:`VerifyFailed` when ``verify_rows`` fails, and the outcome
    hook's ``HookStopped`` when ``regime``'s plan differs; any of them, or any error inside the
    transaction, rolls everything back, is recorded as a run and re-raised. An after-commit
    surface that fails leaves the migration applied and is named in ``after_commit_failed``.
    """
    kind = "dry_run" if dry_run else "apply"
    stamps = {
        "code_digest": regime.code_digest if regime else None,
        "outcome_sha256": regime.outcome_sha if regime else None,
    }
    holder, held = _lease(engine, migration.id, kind)
    plan: list[dict[str, Any]] = []
    try:
        # The except clauses run after the connection is back in the pool: a migrator engine has
        # one connection, and recording the refusal or failure needs it.
        try:
            # The beats commit on their own connection, so the lease is seen alive however long
            # the one transaction runs; inside it the lease is checked only before the commit,
            # since a heartbeat there holds the lease row until then.
            with (
                leases.kept_alive(engine, holder, held),
                engine.connect() as conn,
                conn.begin() as tx,
            ):
                run_id, result, items = _apply_in(
                    conn, migration, kind, dry_run, regime, plan, options
                )
                # A long apply must still hold the lease when it commits.
                leases.heartbeat(conn, holder, held)
                if dry_run:
                    tx.rollback()
                else:
                    conn.execute(
                        update(migration_runs)
                        .where(migration_runs.c.run_id == run_id)
                        .values(plan=plan, result=result, finished_at=func.now())
                    )
        except RowsRefused as exc:
            _record(engine, migration.id, kind, "refused", {"error": str(exc)})
            raise
        except outcome_hook.HookStopped as exc:
            refused = {
                "error": str(exc),
                "plan_diff": exc.diff if isinstance(exc, PlanStopped) else None,
            }
            _record(engine, migration.id, kind, "refused", refused, plan=plan, **stamps)
            raise
        except Exception as exc:
            _record(engine, migration.id, kind, "failed", {"error": f"{type(exc).__name__}: {exc}"})
            raise
        if dry_run:
            run_id = _record(engine, migration.id, "dry_run", "ok", result, plan=plan, **stamps)
            outcome = RunOutcome(run_id, "dry_run", "ok", result["receipts"], items, result)
        else:
            failed = _after_commit(engine, run_id, result, items)
            outcome = RunOutcome(run_id, "apply", "ok", result["receipts"], items, result, failed)
        outcome.outcome_failed = list(result["measure"].get("failures") or [])
        _emit(outcome, migration.id)
        return outcome
    finally:
        leases.release(engine, holder)


@dataclass
class DryRun:
    """What :func:`apply_dry_run` measured: the run's result, the items it changed, its plan and
    the per-key map each plan row's ``inputs_sha256`` hashes."""

    run_id: int
    result: dict[str, Any]
    items: frozenset[int]
    plan: list[dict[str, Any]]
    plan_inputs: dict[str, dict[str, str]]


def apply_dry_run(
    conn: Connection, migration: RowMigration, options: Optional[Mapping[str, Any]] = None
) -> DryRun:
    """The apply as a dry run inside the caller's transaction, with no regime: the gate's
    measure. The caller rolls the transaction back (:func:`gate_report`; Common's checks after
    an identity build)."""
    plan: list[dict[str, Any]] = []
    inputs: dict[str, dict[str, str]] = {}
    run_id, result, items = _apply_in(conn, migration, "dry_run", True, None, plan, options, inputs)
    return DryRun(run_id, result, items, plan, inputs)


def gate_report(
    engine: Engine,
    migration: RowMigration,
    *,
    snapshot: str,
    options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The change gate on rows (``scripts/measure/corpus_change_gate.py --database-url``): the
    apply on a restored copy of prod's dump, measured and then rolled back, so the copy is never
    written. The report carries the keys ``build_outcome.py`` copies into the shipped outcome, and
    ``plan_inputs``, which the gate script writes beside the report and git does not keep."""
    applied = DbStateStore(engine).applied_migration_ids()
    with engine.connect() as conn, conn.begin() as tx:
        dry = apply_dry_run(conn, migration, options)
        tx.rollback()
    result, plan = dry.result, dry.plan
    measured = result["measure"]
    before = measured.get("totals_before", {})
    after = measured.get("totals_after", {})
    moves = {m: after[m] - before.get(m, 0) for m in after if after[m] != before.get(m, 0)}
    receipts = result["receipts"]
    why = [f"{n} row(s) of {t} written" for t, n in sorted(result["receipts_by_table"].items())]
    why += [f"gating number moved: {k} {v:+d}" for k, v in moves.items()]
    if "skipped" in measured:
        why.append(measured["skipped"])
    return {
        "migration": migration.id,
        "kind": "rows",
        "computed_class": "full" if receipts or moves else "light",
        "why": why or ["no row written, no gating number moved"],
        "gating_moves": moves,
        "scoreboard_before": before,
        "scoreboard_after": after,
        "rows_changed": receipts,
        "rows_changed_by_table": result["receipts_by_table"],
        "apply_message": result["message"],
        "apply_counts": result.get("counts", {}),
        "verify": result["verify"],
        "snapshot": snapshot,
        "applied_before": sorted(applied),
        "code_digest": outcome_hook.migration_digest(migration),
        "verdicts_sha256": None,
        "gating_metrics": SCOREBOARD.gating_metrics() if SCOREBOARD is not None else [],
        "episode_deltas": measured.get("prod_deltas", {}),
        "plan": plan,
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "plan_inputs": dry.plan_inputs,
    }


def rerun_after_commit(engine: Engine, natural_id: str) -> RunOutcome:
    """Run the after-commit surfaces again for the items the last apply or undo of ``natural_id``
    changed (each step is idempotent), under the exclusive ``corpus`` lease; a ``rerun`` run."""
    holder, _held = _lease(engine, natural_id, "rerun")
    try:
        try:
            with engine.begin() as conn:
                row = _ledger_row(conn, natural_id)
                if row is None or row.last_run_id is None:
                    raise RowsRefused(f"{natural_id} has no run to complete")
                last = conn.execute(
                    select(migration_runs.c.result).where(
                        migration_runs.c.run_id == row.last_run_id
                    )
                ).scalar_one()
        except RowsRefused as exc:
            _record(engine, natural_id, "rerun", "refused", {"error": str(exc)})
            raise
        items = frozenset((last or {}).get("item_ids") or [])
        result: dict[str, Any] = {"of": "after_commit", "for_run": row.last_run_id}
        run_id = _record(engine, natural_id, "rerun", "ok", result)
        failed = _after_commit(engine, run_id, result, items)
        outcome = RunOutcome(run_id, "rerun", "ok", 0, items, result, failed)
        _emit(outcome, natural_id)
        return outcome
    finally:
        leases.release(engine, holder)


def _restore(
    conn: Connection,
    table: Table,
    key: dict[str, Any],
    state: Optional[dict[str, Any]],
    exists: bool,
) -> None:
    """Put ``state`` back on the row ``key`` names: delete it for ``None``, else update it in
    place (a delete and insert would cascade to its children) or insert it when it is absent."""
    if state is None:
        conn.execute(delete(table).where(_where(table, key)))
        return
    # jsonb_populate_record needs the table's row type by name, which no bound parameter can
    # carry. Every name below comes from ``corpus_metadata`` (a receipt's ``target_table`` is
    # resolved through ``_table``, which refuses any other), and every value is bound.
    name = f"{CORPUS_SCHEMA}.{table.name}"
    record = f"jsonb_populate_record(NULL::{name}, CAST(:s AS jsonb))"
    if not exists:
        insert_sql = f"INSERT INTO {name} SELECT * FROM {record}"  # nosec B608 - names above
        conn.execute(text(insert_sql), {"s": json.dumps(state)})
        return
    cols = ", ".join(f'"{c.name}"' for c in table.columns)
    picked = ", ".join(f'r."{c.name}"' for c in table.columns)
    cond = " AND ".join(f'"{n}" = :k{i}' for i, n in enumerate(_pk(table)))
    update_sql = (
        f"UPDATE {name} SET ({cols}) = (SELECT {picked} FROM {record} AS r) "  # nosec B608
        f"WHERE {cond}"
    )
    conn.execute(
        text(update_sql),
        {"s": json.dumps(state), **{f"k{i}": v for i, v in enumerate(_key_values(table, key))}},
    )


def _restore_collision(conn: Connection, table: Table, before: dict[str, Any]) -> Optional[str]:
    """What stops a deleted ``documents`` row from being inserted again, or ``None``: another row
    of the same item, kind and variant that holds the unique key its restore needs
    (``documents_item_kind_variant_version_key``: the same version; ``documents_series_root_key``:
    both are series roots). A writer made that row after the apply (a sync of the item's files);
    the insert would raise a database error mid-undo, so the undo names it and refuses first."""
    if table.name != "documents":
        return None
    d, items = table.alias("d"), _table("content_items")
    same_series = (
        d.c.item_id == before["item_id"],
        d.c.kind == before["kind"],
        d.c.variant == before["variant"],
        d.c.document_id != before["document_id"],
    )
    held_key = d.c.version == before["version"]
    if before.get("supersedes_id") is None:
        held_key = or_(held_key, d.c.supersedes_id.is_(None))
    found = conn.execute(
        select(d.c.document_id, d.c.version, d.c.supersedes_id, items.c.natural_id)
        .join(items, items.c.item_id == d.c.item_id)
        .where(*same_series, held_key)
        .limit(1)
    ).first()
    if found is None:
        return None
    key = (
        "documents_item_kind_variant_version_key"
        if found.version == before["version"]
        else "documents_series_root_key"
    )
    return (
        f"item {found.natural_id}: {before['variant']} {before['kind']} document "
        f"{before['document_id']} cannot be restored, document {found.document_id} (version "
        f"{found.version}) holds {key}"
    )


def undo_migration(engine: Engine, natural_id: str, *, dry_run: bool = False) -> RunOutcome:
    """Restore the last apply of ``natural_id`` from its receipts, all or nothing (RFC-135 §4).

    Raises :class:`RowsRefused` when it is not applied or the lease is held, and
    :class:`UndoRefused`, with nothing restored, when any row changed since the apply.
    """
    kind = "dry_run" if dry_run else "undo"
    holder, held = _lease(engine, natural_id, kind)
    try:
        try:
            # As the apply: beats on their own connection, the lease checked before the commit.
            with (
                leases.kept_alive(engine, holder, held),
                engine.connect() as conn,
                conn.begin() as tx,
            ):
                row = _ledger_row(conn, natural_id)
                if row is None or row.status != "applied":
                    raise RowsRefused(f"{natural_id} is not applied")
                receipts = conn.execute(
                    select(migration_receipts)
                    .where(migration_receipts.c.run_id == row.last_run_id)
                    .order_by(migration_receipts.c.seq.desc())
                ).all()
                # Before any write: a deleted row whose insert would collide on a unique key.
                collisions: list[str] = []
                for r in receipts:
                    if not isinstance(r.before, dict) or r.after is not None:
                        continue
                    table = _table(r.target_table)
                    key = dict(zip(_pk(table), json.loads(r.target_key)))
                    if _state(conn, table, key) is None:
                        found = _restore_collision(conn, table, r.before)
                        if found is not None:
                            collisions.append(found)
                if collisions:
                    raise UndoRefused(collisions)
                dropped = _drop_projection_builds(conn, receipts)
                refused: list[str] = []
                restored = 0
                kept: list[str] = []
                items: set[int] = set()
                for r in receipts:
                    table = _table(r.target_table)
                    if isinstance(r.after, list):
                        # One receipt for a run of projected inserts: each member as its own.
                        members = [
                            ({n: m[n] for n in _pk(table)}, None, m) for m in reversed(r.after)
                        ]
                    else:
                        members = [
                            (dict(zip(_pk(table), json.loads(r.target_key))), r.before, r.after)
                        ]
                    for key, before, after in members:
                        name = f"{r.target_table} " + json.dumps(
                            _key_values(table, key), separators=(",", ":"), default=str
                        )
                        now = _receipt_state(table, _state(conn, table, key))
                        if now == before:
                            restored += 1
                            continue
                        if now != after:
                            if table.name in PROJECTED_RECEIPTS:
                                # Rewritten since by its own writer (another text): not this run's.
                                kept.append(name)
                                continue
                            refused.append(name)
                            continue
                        _restore(conn, table, key, before, exists=now is not None)
                        restored += 1
                        item = (before or after or {}).get("item_id")
                        if isinstance(item, int):
                            items.add(item)
                if refused:
                    raise UndoRefused(refused)
                run_id = _new_run(conn, natural_id, "undo")
                _set_ledger(conn, natural_id, "undone", run_id)
                frozen = frozenset(items)
                for _name, refresh in IN_TRANSACTION_SURFACES:
                    refresh(conn, frozen)
                result: dict[str, Any] = {
                    "of": "undo",
                    "receipts": len(receipts),
                    "restored": restored,
                    "kept": len(kept),
                    "kept_keys": kept,
                    "items": len(frozen),
                    "item_ids": sorted(frozen),
                    "undid_run": row.last_run_id,
                    "corpus_revision_bumped": bump_corpus_revision(conn) if restored else False,
                }
                if dropped:
                    from podcast_scraper.db import projections

                    # After the revision bump: the build records it among its inputs.
                    built = projections.build_in(conn)
                    result["projections"] = {"dropped": dropped, "built": built.build_id}
                leases.heartbeat(conn, holder, held)
                if dry_run:
                    tx.rollback()
                else:
                    conn.execute(
                        update(migration_runs)
                        .where(migration_runs.c.run_id == run_id)
                        .values(result=result, finished_at=func.now())
                    )
        except UndoRefused as exc:
            _record(engine, natural_id, kind, "refused", {"of": "undo", "refused": exc.refused})
            raise
        except RowsRefused as exc:
            _record(engine, natural_id, kind, "refused", {"of": "undo", "error": str(exc)})
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _record(engine, natural_id, kind, "failed", {"of": "undo", "error": error})
            raise
        if dry_run:
            run_id = _record(engine, natural_id, "dry_run", "ok", result)
            outcome = RunOutcome(run_id, "dry_run", "ok", result["receipts"], frozen, result)
        else:
            failed = _after_commit(engine, run_id, result, frozen)
            outcome = RunOutcome(run_id, "undo", "ok", result["receipts"], frozen, result, failed)
        _emit(outcome, natural_id)
        return outcome
    finally:
        leases.release(engine, holder)


class DbStateStore:
    """The upgrade ledger in ``corpus_migrations`` (the ``StateStore`` protocol, ADR-169)."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def applied_migration_ids(self) -> Set[str]:
        """Ids whose ledger row is ``applied``."""
        with self._engine.connect() as conn:
            return set(
                conn.execute(
                    select(corpus_migrations.c.natural_id).where(
                        corpus_migrations.c.status == "applied"
                    )
                ).scalars()
            )

    def current_version(self) -> Optional[str]:
        """The ``to_version`` of the highest applied id, or ``None``."""
        with self._engine.connect() as conn:
            version: Optional[str] = conn.execute(
                select(corpus_migrations.c.to_version)
                .where(corpus_migrations.c.status == "applied")
                .order_by(corpus_migrations.c.natural_id.desc())
                .limit(1)
            ).scalar_one_or_none()
        return version

    def record_applied(self, migration_id: str, *, to_version: str, at: str) -> None:
        """Not used: :func:`run_migration` writes the ledger in the migration's own transaction."""
        raise NotImplementedError("the ledger row is written by run_migration, in its transaction")

    def record_reverted(self, migration_id: str) -> bool:
        """Not used: :func:`undo_migration` writes the ledger in the undo's own transaction."""
        raise NotImplementedError("the ledger row is written by undo_migration, in its transaction")
