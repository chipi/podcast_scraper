"""Store a dataset's releases: things, their public numbers and the links between them.

A release is compared with the current one by the dataset's own keys and by content. What is new is
opened at this release's ordinal, what is gone or changed is closed at it, and nothing is deleted,
so an earlier state can still be read. The same bytes twice write nothing.

One transaction, the caller's. A load and an undo take one lock first, whatever the dataset: two may
state one thing or one link, and locks taken row by row in two orders would deadlock. A person runs
them, a few a day, so they lose nothing by waiting for each other. :func:`set_show` writes one row
and does not take it: a dataset must be hidden at once, even while another one loads.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence, TypeVar

from sqlalchemy import (
    and_,
    bindparam,
    delete,
    exists,
    func,
    insert,
    select,
    Text,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, insert as pg_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import DBAPIError

from podcast_scraper.db import leases
from podcast_scraper.db.analyze import analyze, require_maintain
from podcast_scraper.db.corpus_checks import CHECKS, run_check
from podcast_scraper.db.corpus_entities import reference_entity_row
from podcast_scraper.db.fk_free import fk_free
from podcast_scraper.db.graph import of_no_dataset
from podcast_scraper.db.schema import (
    assertions,
    claims,
    content_items,
    corpus_metadata,
    dataset_entities,
    dataset_identifiers,
    dataset_releases,
    datasets,
    entities,
    entity_same,
    insight_mentions,
    item_entities,
    item_nodes,
)
from podcast_scraper.knowledge_data import DatasetSpec, Release
from podcast_scraper.knowledge_types import fits, REFERENCE, Registry

MAX_ENTITIES = 100_000
MAX_RELATIONSHIPS = 500_000
MAX_PROPS_BYTES = 16_384
#: A release that would close more than this share of the current things or links needs a yes.
LOSS_LIMIT = 1 / 3
_CHUNK = 2_000
_DISPLAY = ("show", "show_basis", "licence", "licence_url", "credit_text")
SHOW_VALUES = ("yes", "conditional", "no", "to_verify")

#: The advisory lock of a load and an undo. Two integers: no key of one integer, a hash or a
#: constant, can meet it.
WRITE_LOCK = (0x6B6E6F77, 1)  # "know"
#: How long :func:`set_show` waits for a load or an undo of the same dataset.
SHOW_WAIT = "30s"
_LOCK_NOT_AVAILABLE = "55P03"
#: What a load and an undo change much of. Every reader of an entity asks these tables: planned on
#: what they held before, some are sixty times slower until autovacuum comes by.
_ANALYZED = ("entities", "dataset_entities", "dataset_identifiers", "claims", "assertions")

T = TypeVar("T")


class ReleaseRefused(ValueError):
    """The release is not stored, and why. Nothing was written."""


@dataclass(frozen=True)
class Fetched:
    """The bytes of a release and where they came from."""

    raw: bytes
    source_url: str
    retrieved_at: datetime
    #: The version of the mapping that read them (``Reader.version``).
    mapping_version: str = ""

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()


@dataclass
class LoadReport:
    """What one load did."""

    dataset: str
    ordinal: int
    version: str
    unchanged: bool = False
    entities: dict[str, int] = field(default_factory=dict)
    relationships: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    #: Properties the release states and no type declares, as ``type.name``, with how often.
    #: They are kept, and no surface shows them until a module declares them.
    undeclared: dict[str, int] = field(default_factory=dict)
    #: Values that are not of the kind their property declares (a text where a day is meant), as
    #: ``type.name``, with how often. They are kept as the source gives them.
    unfit: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """The report as plain values, for printing as JSON."""
        return asdict(self)


def undeclared_properties(
    release: Release, registry: Registry
) -> tuple[dict[str, int], dict[str, int]]:
    """What ``release`` states beside what its types declare, each as ``type.name`` with how many
    entities or relationships state it: the properties no type declares, and the values that are
    not of the kind their property declares. A publisher adds a field overnight, or writes a
    word where a day stood: it is kept and counted, and a load is not refused over it."""
    return beside_the_declared(
        [
            *((e.entity_type, e.props) for e in release.entities),
            *((r.type, r.props) for r in release.relationships),
        ],
        registry,
    )


def beside_the_declared(
    stated: Iterable[tuple[str, Mapping[str, Any]]], registry: Registry
) -> tuple[dict[str, int], dict[str, int]]:
    """Of what is stated of entities and relationships, each by its type and its properties: the
    properties that no type declares, and the values that are not of their declared kind."""
    undeclared: Counter[str] = Counter()
    unfit: Counter[str] = Counter()
    known: dict[str, dict[str, str]] = {}
    for kind, props in stated:
        if kind not in known:
            known[kind] = {p.name: p.kind for p in registry.properties_of(kind)}
        for name, value in props.items():
            declared = known[kind].get(name)
            if declared is None:
                undeclared[f"{kind}.{name}"] += 1
            elif not fits(declared, value):
                unfit[f"{kind}.{name}"] += 1
    return dict(sorted(undeclared.items())), dict(sorted(unfit.items()))


def _chunks(rows: Sequence[T], size: int = _CHUNK) -> Iterator[Sequence[T]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _lock(conn: Connection) -> None:
    conn.execute(select(func.pg_advisory_xact_lock(*WRITE_LOCK)))


@contextmanager
def writing(engine: Engine, what: str) -> Iterator[None]:
    """Hold the corpus, shared, while reference knowledge is written. A migration takes the
    corpus alone: it is refused while this is held, and this is refused
    (:class:`leases.LeaseRefused`) while a migration runs. Kept alive for as long as the block
    takes, and given back when it ends, however it ends."""
    holder = f"knowledge:{what}:{uuid.uuid4().hex[:12]}"
    held = leases.acquire(engine, [leases.LeaseRequest(leases.CORPUS, leases.SHARED)], holder)
    try:
        with leases.kept_alive(engine, holder, held):
            yield
    finally:
        leases.release(engine, holder)


def lock_writes(conn: Connection) -> None:
    """Wait for whoever writes reference knowledge and hold the others off until this transaction
    ends: for a writer outside this module that reads what the loads write."""
    _lock(conn)


def _validate(release: Release, registry: Registry) -> None:
    if not release.version.strip():
        raise ReleaseRefused("the release names no version")
    if len(release.entities) > MAX_ENTITIES or len(release.relationships) > MAX_RELATIONSHIPS:
        raise ReleaseRefused(
            f"{len(release.entities)} things and {len(release.relationships)} links are more than "
            f"{MAX_ENTITIES} and {MAX_RELATIONSHIPS}"
        )
    kinds: dict[str, str] = {}
    for thing in release.entities:
        if thing.entity_type not in registry.entity_types:
            raise ReleaseRefused(f"no module declares the kind {thing.entity_type!r}")
        if REFERENCE not in registry.entity_types[thing.entity_type].origins:
            raise ReleaseRefused(f"a dataset may not state the kind {thing.entity_type!r}")
        if thing.key in kinds:
            raise ReleaseRefused(f"the key {thing.key!r} is in the release twice")
        if not thing.label.strip():
            raise ReleaseRefused(f"{thing.key!r} has no label")
        kinds[thing.key] = thing.entity_type
    seen: set[str] = set()
    for link in release.relationships:
        if link.type not in registry.relationship_types:
            raise ReleaseRefused(f"no module declares the link type {link.type!r}")
        if REFERENCE not in registry.relationship_types[link.type].origins:
            raise ReleaseRefused(f"a dataset may not state the link type {link.type!r}")
        if link.key in seen:
            raise ReleaseRefused(f"the link key {link.key!r} is in the release twice")
        seen.add(link.key)
        ends = [e for e in (link.from_key, link.to_key) if not _elsewhere(e)]
        if not ends:
            raise ReleaseRefused(f"link {link.key!r} is between two things of other datasets")
        if any(e not in kinds for e in ends):
            raise ReleaseRefused(f"link {link.key!r} names a thing the release does not hold")
        if len(ends) == 2 and not registry.accepts(
            link.type, kinds[link.from_key], kinds[link.to_key]
        ):
            raise ReleaseRefused(
                f"link {link.key!r}: {link.type} does not run from {kinds[link.from_key]} to "
                f"{kinds[link.to_key]}"
            )


#: Why a relationship is left out when its other end is not stored yet
#: (:class:`~knowledge_data.Relationship`).
NOT_YET = "link to a thing that is not stored"


def _elsewhere(end: str) -> bool:
    return end.startswith(("id:", "number:"))


def _other_ends(conn: Connection, release: Release) -> dict[str, tuple[int, str]]:
    """The entity and kind of each thing of another dataset that a link of the release names. Of
    several that go by one number, the one of the dataset loaded first."""
    wanted = {e for k in release.relationships for e in (k.from_key, k.to_key) if _elsewhere(e)}
    if not wanted:
        return {}
    rt, ri = dataset_entities, dataset_identifiers
    kinds = {
        int(r.entity_id): str(r.entity_type)
        for r in conn.execute(
            select(rt.c.entity_id, rt.c.entity_type).where(rt.c.until_ordinal.is_(None)).distinct()
        )
    }
    out: dict[str, tuple[int, str]] = {}
    ids = _entity_ids(conn, (e.removeprefix("id:") for e in wanted if e.startswith("id:")))
    for natural_id, entity_id in ids.items():
        if entity_id in kinds:
            out[f"id:{natural_id}"] = (entity_id, kinds[entity_id])
    if any(e.startswith("number:") for e in wanted):
        for r in conn.execute(
            select(ri.c.scheme, ri.c.value, ri.c.entity_id)
            .where(ri.c.until_ordinal.is_(None))
            .order_by(ri.c.dataset_pk, ri.c.entity_id)
        ):
            end = f"number:{r.scheme}:{r.value}"
            if end in wanted and int(r.entity_id) in kinds:
                out.setdefault(end, (int(r.entity_id), kinds[int(r.entity_id)]))
    return out


NO_AUTHORITY = "relationship of a source that has no authority to assert"
NOT_ITS_TO_ASSERT = "relationship type the source may not assert"


def _authorised(release: Release, spec: DatasetSpec) -> tuple[Release, Counter[str]]:
    """The release with only the relationships its source may assert (the ontology design,
    "Authority"), and how many were left out. Entities need no authority: that something exists is
    no assertion about the world."""
    left = Counter[str]()
    kept = [k for k in release.relationships if _may_assert(spec, k.type)]
    if len(kept) != len(release.relationships):
        why = NOT_ITS_TO_ASSERT if spec.authority else NO_AUTHORITY
        left[why] = len(release.relationships) - len(kept)
    return replace(release, relationships=tuple(kept)), left


def _may_assert(spec: DatasetSpec, relationship_type: str) -> bool:
    """Whether the source may assert a relationship of this type: it has a ground of authority,
    and names the type or names none."""
    return bool(spec.authority) and (spec.asserts is None or relationship_type in spec.asserts)


def _unjoin(conn: Connection, entity_ids: Iterable[int]) -> None:
    """Forget every stored set of entities that are one (``entity_same``) which holds one of
    these: a join may rest on an entity that is no longer stated or shown, and what it rested on
    must not be told. The next rebuild (``knowledge_same.rebuild``) joins again what still holds."""
    ids = sorted(set(entity_ids))
    if not ids:
        return
    held = select(entity_same.c.shown).join(
        entities, entities.c.natural_id == entity_same.c.natural_id
    )
    conn.execute(
        delete(entity_same).where(
            entity_same.c.shown.in_(held.where(entities.c.entity_id.in_(ids)))
        )
    )


def _joined(
    release: Release, registry: Registry, others: Mapping[str, tuple[int, str]]
) -> tuple[Release, Counter[str]]:
    """The release with only the links whose ends are there and of a kind the link may run
    between, and why the others were left out."""
    kinds = {t.key: t.entity_type for t in release.entities} | {
        e: kind for e, (_i, kind) in others.items()
    }
    kept, left = [], Counter[str]()
    for link in release.relationships:
        a, b = kinds.get(link.from_key), kinds.get(link.to_key)
        if a is None or b is None:
            left[NOT_YET] += 1
        elif not registry.accepts(link.type, a, b):
            left[f"{link.type} from {a} to {b}"] += 1
        else:
            kept.append(link)
    return replace(release, relationships=tuple(kept)), left


def _out_of_time(
    held: Mapping[str, tuple[Any, ...]],
    dropped: Iterable[str],
    spec: DatasetSpec,
    now: datetime,
    registry: Registry,
) -> set[str]:
    """Of the events that dropped out of a file of the latest, those older than the source keeps.
    What an event struck, a country or a product, is no event and stays."""
    if spec.keep_days is None:
        return set()
    oldest = (now - timedelta(days=spec.keep_days)).date().isoformat()
    out = set()
    for key in dropped:
        kind, _label, _retired, props = held[key]
        last = str(props.get("seen_until") or props.get("known_on") or "")
        if (
            kind in registry.entity_types
            and registry.entity_types[kind].harmful
            and last
            and last < oldest
        ):
            out.add(key)
    return out


TOO_LARGE = f"carries more than {MAX_PROPS_BYTES} bytes"


def _plain(key: str, props: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """``props`` as the database gives them back, and their size: a tuple is a list there, and a
    reader that wrote one would otherwise state a change at every load."""
    try:
        text = json.dumps(dict(props), ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReleaseRefused(f"{key!r} carries a value that is not JSON: {exc}") from exc
    return json.loads(text), len(text.encode())


def _fitted(release: Release) -> tuple[Release, Counter[str]]:
    """The release with plain ``props`` and without what a row may not hold, each counted, so that
    the rest of the file is loaded: a thing loses its longest texts until it fits, a link that
    carries too much is left out, and so is a thing without a label with the links that name it."""
    left = Counter[str]()
    things, out = [], set()
    for thing in release.entities:
        props, size = _plain(thing.key, thing.props)
        if not thing.label.strip():
            out.add(thing.key)
            left["thing without a label"] += 1
            continue
        if size > MAX_PROPS_BYTES:
            # Its longest texts go first: a thing held before must not vanish because it grew.
            for name in sorted(props, key=lambda k: -len(json.dumps(props[k]))):
                props = {k: v for k, v in props.items() if k != name}
                left[f"longest text of a thing that {TOO_LARGE}"] += 1
                if _plain(thing.key, props)[1] <= MAX_PROPS_BYTES:
                    break
        things.append(replace(thing, props=props))
    links = []
    for link in release.relationships:
        props, size = _plain(link.key, link.props)
        if size > MAX_PROPS_BYTES:
            left[f"link that {TOO_LARGE}"] += 1
        elif link.from_key in out or link.to_key in out:
            left["link to a thing without a label"] += 1
        else:
            links.append(replace(link, props=props))
    return replace(release, entities=tuple(things), relationships=tuple(links)), left


def _dataset(conn: Connection, spec: DatasetSpec) -> int:
    """The dataset's row, made on its first load, and its lock. A load gives the credit line at
    most: the licence and what may be shown are an operator's to set (:func:`set_show`)."""
    conn.execute(
        pg_insert(datasets)
        .values(
            provider=spec.provider,
            dataset_id=spec.dataset_id,
            title=spec.title,
            landing_url=spec.landing_url,
            credit_text=spec.credit_text,
        )
        .on_conflict_do_nothing(constraint="datasets_provider_dataset_id_key")
    )
    return int(
        conn.execute(
            select(datasets.c.dataset_pk)
            .where(datasets.c.provider == spec.provider, datasets.c.dataset_id == spec.dataset_id)
            .with_for_update()
        ).scalar_one()
    )


def _entity_ids(conn: Connection, natural_ids: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for chunk in _chunks(sorted(set(natural_ids))):
        ids = bindparam("ids", list(chunk), type_=ARRAY(Text))
        rows = conn.execute(
            select(entities.c.natural_id, entities.c.entity_id).where(
                entities.c.natural_id == func.any(ids)
            )
        )
        out.update({str(n): int(i) for n, i in rows})
    return out


def _of_items(conn: Connection, entity_ids: Iterable[int]) -> dict[int, str]:
    """Those of these rows no dataset states, or ever stated, with their written ids."""
    out: dict[int, str] = {}
    for part in _chunks(sorted(entity_ids)):
        rows = conn.execute(
            select(entities.c.entity_id, entities.c.natural_id).where(
                entities.c.entity_id.in_(part), of_no_dataset(entities.c.entity_id)
            )
        )
        out.update({int(i): str(n) for i, n in rows})
    return out


def _items_naming(conn: Connection, entity_ids: Iterable[int]) -> list[str]:
    """The written ids of the items that name one of these entities."""
    found: set[str] = set()
    for part in _chunks(sorted(entity_ids)):
        for table in (item_nodes, item_entities, insight_mentions):
            rows = conn.execute(
                select(content_items.c.natural_id)
                .join(table, table.c.item_id == content_items.c.item_id)
                .where(table.c.entity_id.in_(part))
            )
            found.update(str(n) for n in rows.scalars())
    return sorted(found)


def _guard(what: str, now: int, gone: int, allow_loss: bool) -> None:
    if now and gone / now > LOSS_LIMIT and not allow_loss:
        raise ReleaseRefused(
            f"{gone} of {now} current {what} are not in this file: is it whole? "
            "Load it with allow_loss if it is"
        )


def held_by_others(conn: Connection, release: Release) -> dict[str, list[str]]:
    """What refuses a load of ``release``: each of its ids that a row no dataset states holds and
    an item names, with those items. Such a row is moved by a data migration, from what is
    stored."""
    taken = _of_items(conn, _entity_ids(conn, (t.natural_id for t in release.entities)).values())
    held = {name: _items_naming(conn, [i]) for i, name in sorted(taken.items(), key=lambda t: t[1])}
    return {name: items for name, items in held.items() if items}


def load_release(
    conn: Connection,
    spec: DatasetSpec,
    release: Release,
    fetched: Fetched,
    registry: Registry,
    *,
    allow_loss: bool = False,
    allow_older: bool = False,
) -> LoadReport:
    """Store ``release`` as the dataset's current state; :class:`ReleaseRefused` when it may not
    be. A row under one of its ids that no dataset states and an item names is someone else's:
    the load is refused until that row is moved. One that only another dataset's link holds, as
    after an undo, is taken up again."""
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    release, too_large = _fitted(release)
    _validate(release, registry)
    require_maintain(conn, _ANALYZED)
    _lock(conn)
    pk = _dataset(conn, spec)
    current = conn.execute(
        select(dataset_releases).where(
            dataset_releases.c.dataset_pk == pk, dataset_releases.c.state == "current"
        )
    ).one_or_none()
    name = f"{spec.provider}/{spec.dataset_id}"
    skipped = Counter(release.skipped) + too_large
    same = current is not None and current.sha256 == fetched.sha256
    if (
        current is not None
        and current.released_at
        and release.released_at
        and release.released_at < current.released_at
        and not allow_older
    ):
        raise ReleaseRefused(
            f"this release is of {release.released_at.date()}, older than the current one of "
            f"{current.released_at.date()}"
        )
    ordinal = current.ordinal + 1 if current is not None else 1
    others = _other_ends(conn, release)
    release, not_its = _authorised(release, spec)
    release, left_out = _joined(release, registry, others)
    skipped += not_its + left_out

    rt, lr, ri = dataset_entities, assertions, dataset_identifiers
    held_rows = conn.execute(
        select(
            rt.c.external_key,
            rt.c.entity_type,
            rt.c.label,
            rt.c.retired,
            rt.c.props,
            rt.c.entity_id,
        ).where(rt.c.dataset_pk == pk, rt.c.until_ordinal.is_(None))
    ).all()
    held_things = {r.external_key: (r.entity_type, r.label, r.retired, r.props) for r in held_rows}
    held_ids = {r.external_key: int(r.entity_id) for r in held_rows}
    held_links = {
        r.external_key: (r.type, r.a, r.b, r.valid_from, r.valid_until, r.props)
        for r in conn.execute(
            select(
                lr.c.external_key,
                claims.c.type,
                claims.c.from_id.label("a"),
                claims.c.to_id.label("b"),
                lr.c.valid_from,
                lr.c.valid_until,
                lr.c.props,
            )
            .join(claims, claims.c.claim_id == lr.c.claim_id)
            .where(lr.c.dataset_pk == pk, lr.c.until_ordinal.is_(None))
        )
    }
    held_numbers = {
        (r.scheme, r.value): r.entity_id
        for r in conn.execute(
            select(ri.c.scheme, ri.c.value, ri.c.entity_id).where(
                ri.c.dataset_pk == pk, ri.c.until_ordinal.is_(None)
            )
        )
    }
    new_things = {t.key: t for t in release.entities}
    new_links = {k.key: k for k in release.relationships}
    # A file that holds only the latest says nothing of what is no longer in it.
    gone_things = held_things.keys() - new_things.keys()
    gone_links = held_links.keys() - new_links.keys()
    # What the source may no longer assert goes, whatever its file holds or keeps: the right to
    # assert is the source's declaration, and losing it is no sign of a damaged file.
    barred = {k for k, held in held_links.items() if not _may_assert(spec, held[0])}
    if spec.keeps:
        gone_things = _out_of_time(held_things, gone_things, spec, fetched.retrieved_at, registry)
        dropped = _entity_ids_of(conn, pk, gone_things)
        gone_links = {k for k in gone_links if dropped & {held_links[k][1], held_links[k][2]}}
        # The numbers of what dropped out go with it; the others are kept, as their things are.
        stated = {number for thing in release.entities for number in thing.identifiers}
        again = set(_entity_ids(conn, (t.natural_id for t in release.entities)).values())
        # Of a thing that is stated again, the numbers are what it states now.
        held_numbers = {
            n: who for n, who in held_numbers.items() if who in dropped | again or n in stated
        }
    if not spec.keeps:
        _guard("entities", len(held_things), len(gone_things), allow_loss)
        _guard("relationships", len(held_links) - len(barred), len(gone_links - barred), allow_loss)
    gone_links |= barred

    taken = _of_items(conn, _entity_ids(conn, (t.natural_id for t in release.entities)).values())
    named = _items_naming(conn, taken) if taken else []
    if named:
        raise ReleaseRefused(
            f"{len(taken)} of these ids are held by rows no dataset stated, such as "
            f"{', '.join(sorted(taken.values())[:3])}; {len(named)} items name them, such as "
            f"{', '.join(named[:3])}. `knowledge held` lists them all; a data migration moves the "
            "rows"
        )
    rows = [reference_entity_row(t.natural_id, t.label) for t in release.entities]
    # The table's trigger lets a dataset's ids in only while this is set.
    conn.execute(select(func.set_config("podcast.reference_load", "on", True)))
    for part in _chunks(rows):
        conn.execute(
            pg_insert(entities)
            .values(list(part))
            .on_conflict_do_nothing(index_elements=["natural_id"])
        )
    conn.execute(select(func.set_config("podcast.reference_load", "", True)))
    # A row taken up again, as after an undo, was left under its written id: it gets its name back.
    for row in rows:
        if row["natural_id"] in set(taken.values()):
            conn.execute(
                update(entities)
                .where(entities.c.natural_id == row["natural_id"])
                .values(label=row["label"], normalized_label=row["normalized_label"])
            )
    ids = _entity_ids(conn, (t.natural_id for t in release.entities))
    id_of = {t.key: ids[t.natural_id] for t in release.entities}
    id_of |= {end: entity_id for end, (entity_id, _kind) in others.items()}

    changed_things = {
        k
        for k in held_things.keys() & new_things.keys()
        if held_things[k]
        != (
            new_things[k].entity_type,
            new_things[k].label,
            new_things[k].retired,
            dict(new_things[k].props),
        )
        # The same key under another id (its scheme changed): another entity is stated.
        or held_ids[k] != id_of[k]
    }
    added_things = new_things.keys() - held_things.keys()

    def state(key: str) -> tuple[Any, ...]:
        k = new_links[key]
        ends = (k.type, id_of[k.from_key], id_of[k.to_key])
        return (*ends, k.valid_from, k.valid_until, dict(k.props))

    changed_links = {k for k in held_links.keys() & new_links.keys() if held_links[k] != state(k)}
    added_links = new_links.keys() - held_links.keys()
    # Asked of what the file says and not of its bytes: a better reader makes other things of the
    # same file, and a feed of the latest gives other bytes for the same things.
    touched = gone_things | changed_things | added_things | gone_links | changed_links | added_links
    given = _claims(release, id_of)[0]
    renumbered = any(given.get(n) != who for n, who in held_numbers.items()) or bool(
        given.keys() - held_numbers.keys()
    )
    if current is not None and (same or spec.keeps) and not (touched or renumbered):
        return LoadReport(name, current.ordinal, current.version, unchanged=True)

    conn.execute(
        update(dataset_releases)
        .where(dataset_releases.c.dataset_pk == pk, dataset_releases.c.state == "current")
        .values(state="superseded")
    )
    conn.execute(
        insert(dataset_releases).values(
            dataset_pk=pk,
            ordinal=ordinal,
            version=release.version,
            released_at=release.released_at,
            retrieved_at=fetched.retrieved_at,
            source_url=fetched.source_url,
            sha256=fetched.sha256,
            size_bytes=len(fetched.raw),
            state="current",
            mapping_version=fetched.mapping_version,
            ontology_version=registry.version,
        )
    )

    _close(conn, rt, pk, ordinal, gone_things | changed_things)
    _insert(
        conn,
        rt,
        [
            {
                "dataset_pk": pk,
                "external_key": k,
                "first_ordinal": ordinal,
                "entity_id": id_of[k],
                "entity_type": new_things[k].entity_type,
                "label": new_things[k].label,
                "retired": new_things[k].retired,
                "props": dict(new_things[k].props),
            }
            for k in sorted(added_things | changed_things)
        ],
    )
    closed = _entity_ids_of(conn, pk, gone_things)
    _unjoin(conn, closed)
    _set_kinds(conn, sorted({*id_of.values(), *closed}))
    _numbers(conn, pk, ordinal, release, id_of, held_numbers, skipped)

    link_ids = _upsert_links(
        conn, sorted({(id_of[k.from_key], k.type, id_of[k.to_key]) for k in release.relationships})
    )

    _close(conn, lr, pk, ordinal, gone_links | changed_links)
    statements = []
    for key in sorted(added_links | changed_links):
        k = new_links[key]
        statements.append(
            {
                "dataset_pk": pk,
                "external_key": key,
                "first_ordinal": ordinal,
                "claim_id": link_ids[(id_of[k.from_key], k.type, id_of[k.to_key])],
                "valid_from": k.valid_from,
                "valid_until": k.valid_until,
                "props": dict(k.props),
            }
        )
    _insert(conn, lr, statements)

    undeclared, unfit = undeclared_properties(release, registry)
    report = LoadReport(
        name,
        ordinal,
        release.version,
        entities=_tally(new_things, added_things, changed_things, gone_things),
        relationships=_tally(new_links, added_links, changed_links, gone_links),
        skipped=dict(skipped),
        undeclared=undeclared,
        unfit=unfit,
    )
    conn.execute(
        update(dataset_releases)
        .where(dataset_releases.c.dataset_pk == pk, dataset_releases.c.ordinal == ordinal)
        .values(
            counts={
                "entities": report.entities,
                "relationships": report.relationships,
                "skipped": report.skipped,
                "undeclared": report.undeclared,
                "unfit": report.unfit,
            }
        )
    )
    analyze(conn, _ANALYZED)
    _stand_alone(conn)
    bump_corpus_revision(conn)
    return report


def _stand_alone(conn: Connection) -> None:
    """Refuse the load when a row outside the reference tables points at a thing a dataset states:
    the corpus check ``dataset_things_stand_alone``, run here so that no load goes without it."""
    (check,) = (c for c in CHECKS if c.name == "dataset_things_stand_alone")
    found = run_check(conn, check)
    if not found.passed:
        raise ReleaseRefused(
            f"{found.count} rows outside the reference tables point at a dataset's thing, such as "
            f"{', '.join(found.examples)}"
        )


def _tally(now: Any, added: Any, changed: Any, gone: Any) -> dict[str, int]:
    return {"held": len(now), "added": len(added), "changed": len(changed), "gone": len(gone)}


def _close(conn: Connection, table: Any, pk: int, ordinal: int, keys: set[str]) -> None:
    for part in _chunks(sorted(keys)):
        conn.execute(
            update(table)
            .where(
                table.c.dataset_pk == pk,
                table.c.until_ordinal.is_(None),
                table.c.external_key == func.any(bindparam("ks", list(part), type_=ARRAY(Text))),
            )
            .values(until_ordinal=ordinal)
        )


def _insert(conn: Connection, table: Any, rows: Sequence[dict[str, Any]]) -> None:
    for part in _chunks(rows):
        conn.execute(insert(table), list(part))


def _set_kinds(conn: Connection, entity_ids: Sequence[int]) -> None:
    """``entities.entity_type`` from the assertions that hold now, NULL when none does. Datasets
    that give one entity two types are settled by the one loaded first, so the order of later loads
    does not decide it; the ``kinds_disagree`` check reports the entity."""
    rt = dataset_entities
    said = (
        select(rt.c.entity_type)
        .where(rt.c.entity_id == entities.c.entity_id, rt.c.until_ordinal.is_(None))
        .order_by(rt.c.dataset_pk)
        .limit(1)
        .scalar_subquery()
    )
    for part in _chunks(entity_ids):
        conn.execute(
            update(entities)
            .where(entities.c.entity_id.in_(part), entities.c.entity_type.is_distinct_from(said))
            .values(entity_type=said, updated_at=func.now())
        )


def _entity_ids_of(conn: Connection, pk: int, keys: set[str]) -> set[int]:
    """The things the dataset ever stated under ``keys``."""
    out: set[int] = set()
    for part in _chunks(sorted(keys)):
        wanted = bindparam("ks", list(part), type_=ARRAY(Text))
        out.update(
            conn.execute(
                select(dataset_entities.c.entity_id).where(
                    dataset_entities.c.dataset_pk == pk,
                    dataset_entities.c.external_key == func.any(wanted),
                )
            ).scalars()
        )
    return out


def _claims(release: Release, id_of: Mapping[str, int]) -> tuple[dict[tuple[str, str], int], int]:
    """Which thing goes by each public number of the release, and how many numbers two of its things
    claim: such a one is given to neither."""
    claims: dict[tuple[str, str], set[int]] = {}
    for thing in release.entities:
        for number in thing.identifiers:
            claims.setdefault(number, set()).add(id_of[thing.key])
    clear = {number: next(iter(who)) for number, who in claims.items() if len(who) == 1}
    return clear, len(claims) - len(clear)


def _numbers(
    conn: Connection,
    pk: int,
    ordinal: int,
    release: Release,
    id_of: Mapping[str, int],
    held: Mapping[tuple[str, str], int],
    skipped: Counter,
) -> None:
    """The public numbers of the release, in place of those held."""
    wanted, disputed = _claims(release, id_of)
    if disputed:
        skipped["public number two things claim"] += disputed
    ri = dataset_identifiers
    for scheme, value in sorted(n for n, who in held.items() if wanted.get(n) != who):
        conn.execute(
            update(ri)
            .where(
                ri.c.dataset_pk == pk,
                ri.c.scheme == scheme,
                ri.c.value == value,
                ri.c.until_ordinal.is_(None),
            )
            .values(until_ordinal=ordinal)
        )
    _insert(
        conn,
        ri,
        [
            {
                "dataset_pk": pk,
                "scheme": scheme,
                "value": value,
                "first_ordinal": ordinal,
                "entity_id": who,
            }
            for (scheme, value), who in sorted(wanted.items())
            if held.get((scheme, value)) != who
        ],
    )


def _upsert_links(
    conn: Connection, ends: Sequence[tuple[int, str, int]]
) -> dict[tuple[int, str, int], int]:
    """The link row of each pair of ends, made when there is none. ``DO UPDATE`` and not ``DO
    NOTHING``: it locks a row that exists, so nothing can take it before its statement is in. So
    each release rewrites every link row it states, some 25,000 for the largest known; the table's
    autovacuum is set for it."""
    out: dict[tuple[int, str, int], int] = {}
    for part in _chunks(ends):
        statement = pg_insert(claims).values(
            [{"from_id": a, "type": t, "to_id": b} for a, t, b in part]
        )
        rows = conn.execute(
            statement.on_conflict_do_update(
                constraint="claims_from_type_to_key", set_={"type": statement.excluded.type}
            ).returning(claims.c.claim_id, claims.c.from_id, claims.c.type, claims.c.to_id)
        )
        out.update({(r.from_id, r.type, r.to_id): int(r.claim_id) for r in rows})
    return out


def undo_release(conn: Connection, provider: str, dataset_id: str) -> int:
    """Take back the newest release and make the one before it current; returns its ordinal. What
    only that release introduced goes with it: its links that nothing else states, and its things
    that nothing else refers to. A thing that stays because an item names it gets the item's label
    back. Undoing the first release leaves the dataset with none: 0 is returned, nothing of it is
    read, and a load starts it again."""
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    require_maintain(conn, _ANALYZED)
    _lock(conn)
    pk = _known(conn, provider, dataset_id)
    # What was joined on the release that is taken back is worked out again by the next rebuild.
    _unjoin(conn, _stated_now(conn, pk))
    ordinal = conn.execute(
        select(dataset_releases.c.ordinal).where(
            dataset_releases.c.dataset_pk == pk, dataset_releases.c.state == "current"
        )
    ).scalar_one_or_none()
    if ordinal is None:
        raise ReleaseRefused(f"{provider}/{dataset_id} has no release to take back")

    def opened(table: Any, column: Any) -> list[int]:
        rows = select(column).where(table.c.dataset_pk == pk, table.c.first_ordinal == ordinal)
        return sorted(set(conn.execute(rows).scalars()))

    its_things = opened(dataset_entities, dataset_entities.c.entity_id)
    its_links = opened(assertions, assertions.c.claim_id)
    reopened = conn.execute(
        select(dataset_entities.c.entity_id).where(
            dataset_entities.c.dataset_pk == pk, dataset_entities.c.until_ordinal == ordinal
        )
    ).scalars()
    touched = sorted({*its_things, *reopened})
    for table in (assertions, dataset_identifiers, dataset_entities):
        conn.execute(
            delete(table).where(table.c.dataset_pk == pk, table.c.first_ordinal == ordinal)
        )
        conn.execute(
            update(table)
            .where(table.c.dataset_pk == pk, table.c.until_ordinal == ordinal)
            .values(until_ordinal=None)
        )
    conn.execute(
        delete(dataset_releases).where(
            dataset_releases.c.dataset_pk == pk, dataset_releases.c.ordinal == ordinal
        )
    )
    conn.execute(
        update(dataset_releases)
        .where(dataset_releases.c.dataset_pk == pk, dataset_releases.c.ordinal == ordinal - 1)
        .values(state="current")
    )
    for part in _chunks(its_links):
        _delete_unreferenced(conn, claims, claims.c.claim_id, part)
    for part in _chunks(its_things):
        _delete_unreferenced(conn, entities, entities.c.entity_id, part)
        _give_back(conn, part)
    _set_kinds(conn, touched)
    analyze(conn, _ANALYZED)
    bump_corpus_revision(conn)
    return int(ordinal) - 1


def _give_back(conn: Connection, entity_ids: Sequence[int]) -> None:
    """The label of each thing no dataset states any more becomes the one an item wrote, the oldest
    item's, else its written id: a dataset's words are not shown once its rule no longer holds."""
    nodes = item_nodes.c
    written = (
        select(func.coalesce(nodes.props["label"].astext, nodes.props["name"].astext))
        .where(nodes.entity_id == entities.c.entity_id)
        .order_by(nodes.item_id)
        .limit(1)
        .scalar_subquery()
    )
    left = conn.execute(
        select(entities.c.entity_id, entities.c.natural_id, written.label("written")).where(
            entities.c.entity_id.in_(entity_ids), of_no_dataset(entities.c.entity_id)
        )
    ).all()
    for entity_id, natural_id, label in left:
        row = reference_entity_row(natural_id, (label or "").strip() or natural_id)
        conn.execute(
            update(entities)
            .where(entities.c.entity_id == entity_id)
            .values(
                label=row["label"],
                normalized_label=row["normalized_label"],
                updated_at=func.now(),
            )
        )


def _delete_unreferenced(conn: Connection, table: Any, key: Any, ids: Sequence[int]) -> None:
    """Delete the rows ``ids`` of ``table`` that no foreign key of the corpus refers to. They are
    locked first, so a writer that has just taken one is waited for, and the delete, a statement of
    its own, sees what it wrote."""
    conn.execute(select(key).where(key.in_(ids)).with_for_update())
    conditions = [key.in_(ids)]
    for other in corpus_metadata.sorted_tables:
        for fk in other.foreign_keys:
            if fk.column is not key:
                continue
            row = fk_free(other).alias()
            refers = row.c[fk.parent.name] == key
            if other is table:
                # An entity is its own canonical: only another row's reference keeps it.
                refers = and_(refers, row.c[key.name] != key)
            conditions.append(~exists().where(refers))
    conn.execute(delete(table).where(*conditions))


def _known(conn: Connection, provider: str, dataset_id: str) -> int:
    pk = conn.execute(
        select(datasets.c.dataset_pk)
        .where(and_(datasets.c.provider == provider, datasets.c.dataset_id == dataset_id))
        .with_for_update()
    ).scalar_one_or_none()
    if pk is None:
        raise ReleaseRefused(f"no dataset {provider}/{dataset_id} is loaded")
    return int(pk)


def set_show(
    conn: Connection,
    provider: str,
    dataset_id: str,
    *,
    by: str,
    show: str,
    basis: Optional[str] = None,
    **display: str,
) -> dict[str, Any]:
    """Set what may be shown of a dataset, and its ``licence``, ``licence_url`` or ``credit_text``
    when given; returns the display fields after it. ``basis`` None keeps the one there is, an empty
    one clears it. The table's trigger logs the write under ``by``: the caller's word for who
    decided, not a checked identity."""
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    if show not in SHOW_VALUES:
        raise ReleaseRefused(f"show {show!r} is not one of {list(SHOW_VALUES)}")
    if not by.strip():
        raise ReleaseRefused("a change of what is shown names who made it")
    unknown = sorted(set(display) - {"licence", "licence_url", "credit_text"})
    if unknown:
        raise ReleaseRefused(f"{unknown} is not a display field")
    waits = conn.execute(select(func.current_setting("lock_timeout"))).scalar_one()
    conn.execute(select(func.set_config("lock_timeout", SHOW_WAIT, True)))
    try:
        pk = _known(conn, provider, dataset_id)
    except DBAPIError as exc:
        if getattr(exc.orig, "sqlstate", None) != _LOCK_NOT_AVAILABLE:
            raise
        raise ReleaseRefused(
            f"{provider}/{dataset_id} is being loaded or undone: try again when that ends"
        ) from exc
    conn.execute(select(func.set_config("lock_timeout", waits, True)))
    columns = [datasets.c[c] for c in _DISPLAY]
    before = dict(conn.execute(select(*columns).where(datasets.c.dataset_pk == pk)).one()._mapping)
    after = {**before, **display, "show": show}
    if basis is not None:
        after["show_basis"] = basis.strip() or None
    if show in ("yes", "conditional") and not after["credit_text"]:
        raise ReleaseRefused("a dataset that is shown needs a credit line")
    conn.execute(select(func.set_config("podcast.changed_by", by.strip(), True)))
    conn.execute(update(datasets).where(datasets.c.dataset_pk == pk).values(**after))
    if show not in ("yes", "conditional"):
        # No join may rest on what is no longer shown.
        _unjoin(conn, _stated_now(conn, pk))
    bump_corpus_revision(conn)
    return after


def _stated_now(conn: Connection, pk: int) -> list[int]:
    """The entities the dataset states in its current release."""
    t = dataset_entities
    rows = select(t.c.entity_id).where(t.c.dataset_pk == pk, t.c.until_ordinal.is_(None))
    return [int(i) for i in conn.execute(rows).scalars()]
