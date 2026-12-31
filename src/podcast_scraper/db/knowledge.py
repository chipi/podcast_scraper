"""Read what datasets state: the datasets, their things, and the links around one thing.

The one reader of a thing a dataset states. A statement is served only when its dataset's ``show``
is ``yes``, or ``conditional`` with the condition passed on, so a dataset nobody has cleared is not
there, for any viewer. Only the current release is read.
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Callable, Iterable, Optional, Sequence

from sqlalchemy import and_, case, distinct, exists, func, literal, or_, Select, select, union_all
from sqlalchemy.engine import Connection
from sqlalchemy.sql import ColumnElement

from podcast_scraper.db.fk_free import fk_free
from podcast_scraper.db.schema import (
    assertions,
    claims,
    dataset_entities,
    dataset_identifiers,
    dataset_releases,
    datasets,
    entities,
    entity_same,
)
from podcast_scraper.knowledge_types import registry

SHOWN = ("yes", "conditional")
#: The most neighbours of one link type, direction and kind a neighbourhood draws. By kind, so
#: that a campaign's 50 techniques do not crowd out its 9 pieces of malware.
PER_GROUP = 12
MAX_PER_GROUP = 200
#: The most things of other datasets with the same number.
MAX_SAME = 25
MAX_FOUND = 50
#: The core types an entity found in a text may be, by the type the text gives it. A topic is what
#: a text is about, and is no entity.
TEXT_MAY_BE = {
    "person": ("agent",),
    "org": ("agent",),
    "object": ("offering", "material", "site", "condition", "event", "procedure"),
}
MAX_POSSIBLY = 5
#: The derived link between two things that go by one public number. Never stored.
SAME_NUMBER = "same_number"
#: The derived link between two things of different datasets that go by one name: a hint, and no
#: word on whether they are one. Never stored.
SAME_NAME = "same_name"


def _shown(d: Any) -> ColumnElement[bool]:
    shown: ColumnElement[bool] = d.c.show.in_(SHOWN)
    return shown


def release_on(dataset_pk: Any, day: date) -> Any:
    """The ordinal of the release that was the dataset's on ``day``: the newest one that its
    publisher dates, or that was fetched when the publisher gives no date, on that day or before.
    NULL when the dataset had none yet."""
    r = fk_free(dataset_releases).alias("on_day")
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=timezone.utc)
    return (
        select(func.max(r.c.ordinal))
        .where(r.c.dataset_pk == dataset_pk, func.coalesce(r.c.released_at, r.c.retrieved_at) < end)
        .scalar_subquery()
    )


def held_on(table: Any, day: Optional[date]) -> ColumnElement[bool]:
    """Whether a row of ``table``, which a dataset states from one release until another, is
    stated: now, or in the release that was its dataset's on ``day``. Whether the dataset may be
    shown is asked as of now either way: that is a permission, not a part of what was stated."""
    now: ColumnElement[bool] = table.c.until_ordinal.is_(None)
    if day is None:
        return now
    at = release_on(table.c.dataset_pk, day)
    then: ColumnElement[bool] = and_(
        table.c.first_ordinal <= at, or_(now, table.c.until_ordinal > at)
    )
    return then


def dataset_list(conn: Connection) -> list[dict[str, Any]]:
    """Every dataset, shown or not, with its current release and its things by kind: the
    operator's inventory. It carries no thing of a dataset that is not shown."""
    d, r, t = datasets, dataset_releases, dataset_entities
    kinds: dict[int, dict[str, int]] = {}
    for pk, kind, n in conn.execute(
        select(t.c.dataset_pk, t.c.entity_type, func.count())
        .where(t.c.until_ordinal.is_(None))
        .group_by(t.c.dataset_pk, t.c.entity_type)
    ):
        kinds.setdefault(int(pk), {})[str(kind)] = int(n)
    out = []
    for row in conn.execute(
        select(
            d,
            r.c.ordinal,
            r.c.version,
            r.c.released_at,
            r.c.retrieved_at,
            r.c.source_url,
            r.c.mapping_version,
            r.c.ontology_version,
            r.c.counts,
        )
        .select_from(d.join(r, and_(r.c.dataset_pk == d.c.dataset_pk, r.c.state == "current")))
        .order_by(d.c.provider, d.c.dataset_id)
    ):
        out.append(
            {
                "id": f"{row.provider}/{row.dataset_id}",
                "title": row.title,
                "landing_url": row.landing_url,
                "licence": row.licence,
                "licence_url": row.licence_url,
                "credit": row.credit_text,
                "show": row.show,
                "show_basis": row.show_basis,
                "release": {
                    "ordinal": row.ordinal,
                    "version": row.version,
                    "released_at": row.released_at.isoformat() if row.released_at else None,
                    "retrieved_at": row.retrieved_at.isoformat(),
                    "source_url": row.source_url,
                    "mapping_version": row.mapping_version,
                    "ontology_version": row.ontology_version,
                },
                "relationships": int((row.counts or {}).get("relationships", {}).get("held", 0)),
                "entity_types": kinds.get(int(row.dataset_pk), {}),
            }
        )
    return out


def name_key(name: str) -> str:
    """A name as two catalogues' names are compared: lower case, single spaces, no leading
    article."""
    plain = " ".join(name.replace("\u2019", "'").casefold().split()).strip(" .,;:\"'")
    return re.sub(r"^(?:the|an?) (?=\S)", "", plain) or plain


def _like(q: str) -> str:
    return "%" + re.sub(r"([%_\\])", r"\\\1", " ".join(q.lower().split())) + "%"


def _documents() -> list[str]:
    """The kinds that are pages about things (``EntityType.document``): the things themselves come
    before them in a search."""
    return sorted(n for n, t in registry().entity_types.items() if t.document)


#: How alike a name must be to a word that finds nothing, for a slip of the keys (``pg_trgm``).
_ALIKE = 0.4


def find(
    conn: Connection, q: str, *, entity_type: Optional[str] = None, limit: int = 20
) -> list[dict[str, Any]]:
    """The things of shown datasets that ``q`` may mean, the surest first: by number, by name, by
    another name, by a name that holds each of its words. With room left, things whose description,
    publisher or other names hold the words; and with nothing found at all, names spelled much like
    it. It reads every current name: no index serves a word inside one, and a dataset holds 100,000
    things at most."""
    text = " ".join(q.split()).lower()
    if not text:
        return []
    most = min(limit, MAX_FOUND)
    out: dict[int, dict[str, Any]] = {}
    wholes: dict[int, tuple[int, ...]] = {}
    for look in (_by_name, _by_words, _by_likeness):
        if look is _by_likeness and out:
            break
        matches, rank = look(text)
        rows = conn.execute(_found(matches, rank, entity_type).limit(most * 3)).all()
        wholes |= _wholes(conn, [int(row.entity_id) for row in rows])
        for row in rows:
            # What several datasets state of one entity is one result, under the entity shown.
            head = wholes.get(int(row.entity_id), (int(row.entity_id),))[0]
            found = out.setdefault(
                head,
                {
                    "id": row.natural_id,
                    "entity_type": row.entity_type,
                    "label": row.label,
                    "number": (row.props or {}).get("number"),
                    "retired": row.retired,
                    "datasets": [],
                    # Nothing holds the words: this is only spelled like them.
                    "guess": look is _by_likeness,
                },
            )
            if row.title not in found["datasets"]:
                found["datasets"].append(row.title)
        if len(out) >= most:
            break
    picked = dict(list(out.items())[:most])
    joined = _nodes(conn, [head for head in picked if head in wholes])
    for head, node in joined.items():
        every = list(dict.fromkeys(source["dataset"] for source in node["sources"]))
        if entity_type and node["entity_type"] != entity_type:
            # Asked for one type, and the entity shown first is of another (a tool that one
            # catalogue calls malware): the one that was found is shown, under the set's id.
            picked[head].update(id=node["id"], datasets=every)
            continue
        picked[head].update(
            id=node["id"],
            entity_type=node["entity_type"],
            label=node["label"],
            number=node["props"].get("number"),
            retired=node["retired"],
            datasets=every,
        )
    return list(picked.values())


def possibly(conn: Connection, natural_id: str) -> list[dict[str, Any]]:
    """The entities of shown datasets that the entity ``natural_id``, found in a text, may be: one
    that goes by exactly its name, or by it as another name, and whose type the text's type
    allows. A suggestion for a person to judge: nothing stores it, and no reader takes the two
    for one. Nothing for an entity that a dataset states, or that is not there."""
    stated = fk_free(dataset_entities).alias("stated")
    written = conn.execute(
        select(entities.c.label, entities.c.type).where(
            entities.c.natural_id == natural_id,
            ~exists().where(stated.c.entity_id == entities.c.entity_id),
        )
    ).first()
    if written is None:
        return []
    name, text_type = str(written.label), str(written.type)
    cores = TEXT_MAY_BE.get(text_type, ())
    types = sorted(t.name for t in registry().entity_types.values() if t.core in cores)
    text = " ".join(name.split()).lower()
    if not types or len(text) < 3:
        return []
    t, d, e = dataset_entities, datasets, entities
    named = or_(func.lower(t.c.label) == text, _called(lambda other: other == text))
    rows = conn.execute(
        select(e.c.entity_id)
        .select_from(
            t.join(d, d.c.dataset_pk == t.c.dataset_pk).join(e, e.c.entity_id == t.c.entity_id)
        )
        .where(_shown(d), t.c.until_ordinal.is_(None), ~t.c.retired, named)
        .where(t.c.entity_type.in_(types))
        .order_by(d.c.dataset_pk, t.c.label, e.c.entity_id)
        .limit(MAX_POSSIBLY * 4)
    ).scalars()
    found = [int(i) for i in rows]
    wholes = _wholes(conn, found)
    heads = list(dict.fromkeys(wholes.get(i, (i,))[0] for i in found))[:MAX_POSSIBLY]
    return [
        {
            "id": node["id"],
            "entity_type": node["entity_type"],
            "label": node["label"],
            "datasets": list(dict.fromkeys(source["dataset"] for source in node["sources"])),
        }
        for node in _nodes(conn, heads).values()
    ]


def named_in_texts(
    conn: Connection, heads: Sequence[int], day: Optional[date] = None
) -> dict[int, list[str]]:
    """For each of ``heads``, the entities found in texts that go by exactly a name of it, or of
    one it is one with, and whose type fits: :func:`possibly` the other way round. By the name
    alone: nothing joins the two, and whoever shows it says so. With ``day``, by the names its
    datasets gave it in their releases of that day."""
    wholes = _wholes(conn, heads)
    head_of = {m: head for head in heads for m in wholes.get(head, (head,))}
    if not head_of:
        return {}
    t, d = dataset_entities, datasets
    rows = conn.execute(
        select(t.c.entity_id, t.c.entity_type, t.c.label, t.c.props["aliases"].label("aliases"))
        .join(d, d.c.dataset_pk == t.c.dataset_pk)
        .where(held_on(t, day), _shown(d), t.c.entity_id.in_(sorted(head_of)))
    )
    types = registry().entity_types
    names: dict[str, set[tuple[int, str]]] = {}
    for row in rows:
        core = types[row.entity_type].core if row.entity_type in types else ""
        called = [row.label, *(row.aliases if isinstance(row.aliases, list) else [])]
        for name in {" ".join(str(n).split()).lower() for n in called}:
            if len(name) >= 3:
                names.setdefault(name, set()).add((head_of[int(row.entity_id)], core))
    if not names:
        return {}
    stated = fk_free(dataset_entities).alias("stated")
    written = conn.execute(
        select(entities.c.natural_id, entities.c.type, entities.c.normalized_label)
        .where(
            entities.c.type.in_(sorted(TEXT_MAY_BE)),
            entities.c.normalized_label.in_(sorted(names)),
            ~exists().where(stated.c.entity_id == entities.c.entity_id),
        )
        .order_by(entities.c.natural_id)
    )
    out: dict[int, list[str]] = {}
    for text in written:
        for head, core in sorted(names[text.normalized_label]):
            if core in TEXT_MAY_BE[text.type]:
                out.setdefault(head, []).append(str(text.natural_id))
    return out


def named(conn: Connection, natural_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Of the entities ``natural_ids``, each that a shown dataset states now, as it is read (the
    one a joined set is shown as): its id, name and type. One that no shown dataset states is not
    in the answer."""
    asked = sorted(set(natural_ids))
    if not asked:
        return {}
    rows = conn.execute(
        select(entities.c.natural_id, entities.c.entity_id).where(entities.c.natural_id.in_(asked))
    ).all()
    ids = {str(r.natural_id): int(r.entity_id) for r in rows}
    stated = _statements(conn, sorted(ids.values()))
    wholes = _wholes(conn, [i for i in ids.values() if i in stated])
    shown = _nodes(conn, sorted({wholes.get(i, (i,))[0] for i in ids.values() if i in stated}))
    out: dict[str, dict[str, Any]] = {}
    for natural_id, entity_id in ids.items():
        node = shown.get(wholes.get(entity_id, (entity_id,))[0]) if entity_id in stated else None
        if node is not None:
            out[natural_id] = {
                "id": node["id"],
                "label": node["label"],
                "entity_type": node["entity_type"],
            }
    return out


def by_identifier(
    conn: Connection, scheme: str, values: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """Of the public numbers ``values`` of one scheme, each that a shown dataset states now, with
    the entity it names as that entity is read (the one a joined set is shown as): for whoever
    holds a list of identifiers of its own and asks which of them the catalogues know."""
    wanted = sorted({v for v in values if v})
    if not wanted:
        return {}
    t, d, e, n = dataset_entities, datasets, entities, dataset_identifiers
    rows = conn.execute(
        select(n.c.value, e.c.entity_id, e.c.natural_id, t.c.label, t.c.entity_type)
        .select_from(
            n.join(d, d.c.dataset_pk == n.c.dataset_pk)
            .join(
                t,
                and_(
                    t.c.dataset_pk == n.c.dataset_pk,
                    t.c.entity_id == n.c.entity_id,
                    t.c.until_ordinal.is_(None),
                ),
            )
            .join(e, e.c.entity_id == n.c.entity_id)
        )
        .where(_shown(d), n.c.until_ordinal.is_(None), n.c.scheme == scheme, n.c.value.in_(wanted))
        .order_by(n.c.value, d.c.dataset_pk)
    ).all()
    first: dict[str, Any] = {}
    for row in rows:
        first.setdefault(str(row.value), row)
    wholes = _wholes(conn, [int(r.entity_id) for r in first.values()])
    heads = {
        int(r.entity_id): wholes.get(int(r.entity_id), (int(r.entity_id),))[0]
        for r in first.values()
    }
    shown = _nodes(conn, sorted(set(heads.values())))
    out: dict[str, dict[str, Any]] = {}
    for value, row in first.items():
        node = shown.get(heads[int(row.entity_id)])
        out[value] = {
            "id": node["id"] if node else row.natural_id,
            "label": node["label"] if node else row.label,
            "entity_type": node["entity_type"] if node else row.entity_type,
        }
    return out


def numbered(conn: Connection, scheme: str, value: str) -> Optional[dict[str, Any]]:
    """The thing that a shown dataset states now under this public number, with the dataset's
    title, licence and credit line; None when there is none."""
    t, d, e, n = dataset_entities, datasets, entities, dataset_identifiers
    row = conn.execute(
        select(
            e.c.natural_id,
            e.c.entity_id,
            t.c.label,
            d.c.title,
            d.c.licence,
            d.c.licence_url,
            d.c.credit_text,
        )
        .select_from(
            n.join(d, d.c.dataset_pk == n.c.dataset_pk)
            .join(
                t,
                and_(
                    t.c.dataset_pk == n.c.dataset_pk,
                    t.c.entity_id == n.c.entity_id,
                    t.c.until_ordinal.is_(None),
                ),
            )
            .join(e, e.c.entity_id == n.c.entity_id)
        )
        .where(_shown(d), n.c.until_ordinal.is_(None), n.c.scheme == scheme, n.c.value == value)
        .order_by(d.c.dataset_pk)
        .limit(1)
    ).first()
    if row is None:
        return None
    head = _wholes(conn, [int(row.entity_id)]).get(int(row.entity_id), (int(row.entity_id),))[0]
    shown = conn.execute(select(e.c.natural_id).where(e.c.entity_id == head)).scalar_one()
    return {
        "id": shown,
        "label": row.label,
        "dataset": row.title,
        "licence": row.licence,
        "licence_url": row.licence_url,
        "credit": row.credit_text,
    }


def _found(matches: ColumnElement[bool], rank: Any, entity_type: Optional[str]) -> Select[Any]:
    t, d, e = dataset_entities, datasets, entities
    statement = (
        select(
            e.c.natural_id,
            e.c.entity_id,
            t.c.entity_type,
            t.c.label,
            t.c.retired,
            t.c.props,
            d.c.title,
        )
        .select_from(
            t.join(d, d.c.dataset_pk == t.c.dataset_pk).join(e, e.c.entity_id == t.c.entity_id)
        )
        .where(_shown(d), t.c.until_ordinal.is_(None), matches)
        # Of two reports the newer one, of two names the shorter.
        .order_by(
            t.c.retired,
            rank,
            case((t.c.entity_type.in_(_documents()), t.c.props["published"].astext), else_=None)
            .desc()
            .nulls_last(),
            func.length(t.c.label),
            t.c.label,
            d.c.dataset_pk,
        )
    )
    return statement.where(t.c.entity_type == entity_type) if entity_type else statement


def _squeezed(name: Any) -> Any:
    """A name in lower case without what people leave out or put in: "lock bit", "Lock-Bit"."""
    return func.regexp_replace(func.lower(name), "[^[:alnum:]]", "", "g")


def _names_in(text: str) -> list[str]:
    """Each run of its words that is long enough to be a name of its own."""
    words = text.split()[:12]
    runs = {" ".join(words[a:b]) for a in range(len(words)) for b in range(a + 1, len(words) + 1)}
    return sorted(r for r in runs if len(r) > 3)


def _by_name(text: str) -> tuple[ColumnElement[bool], Any]:
    t, n = dataset_entities, dataset_identifiers
    of = fk_free(datasets).alias("holder")
    numbered = t.c.entity_id.in_(
        select(n.c.entity_id)
        .join(of, of.c.dataset_pk == n.c.dataset_pk)
        .where(_shown(of), n.c.until_ordinal.is_(None), func.lower(n.c.value) == text)
    )
    label = func.lower(t.c.label)
    bare = "".join(c for c in text if c.isalnum())
    called = _called(
        lambda name: or_(name == text, _squeezed(name) == bare) if bare else name == text
    )
    same = or_(label == text, _squeezed(t.c.label) == bare) if bare else label == text
    words = and_(*(label.like(_like(w)) for w in text.split()))
    a_report = t.c.entity_type.in_(_documents())
    # "akira ransomware" is on Akira: a whole name that stands in what is asked.
    within = and_(label.in_(_names_in(text)), ~a_report)
    rank = case(
        (numbered, 0),
        (and_(label == text, ~a_report), 1),
        (and_(or_(same, called), ~a_report), 2),
        (and_(label.like(_like(text)), ~a_report), 3),
        (within, 4),
        (same, 5),
        (label.like(_like(text)), 6),
        else_=7,
    )
    return or_(numbered, same, called, words, within), rank


def _by_words(text: str) -> tuple[ColumnElement[bool], Any]:
    """Each word somewhere in what is said of the thing."""
    t = dataset_entities
    said = func.lower(
        func.concat_ws(
            " ",
            t.c.label,
            t.c.props["aliases"].astext,
            t.c.props["publisher"].astext,
            t.c.props["description"].astext,
        )
    )
    in_name = [case((func.lower(t.c.label).like(_like(w)), 1), else_=0) for w in text.split()]
    # The more of the words its name has, the more it is on them.
    missing = literal(len(in_name)) - sum(in_name[1:], in_name[0])
    return and_(*(said.like(_like(w)) for w in text.split())), missing


def _by_likeness(text: str) -> tuple[ColumnElement[bool], Any]:
    likeness = func.similarity(func.lower(dataset_entities.c.label), text)
    return likeness >= _ALIKE, -likeness


def _rep() -> Any:
    """Each entity that is one with others (``entity_same``) and that a shown dataset states now,
    with the member the set is read as: the stored one when it is among them, else the first by
    id. A member no shown dataset states is not there, so nothing of it is carried out."""
    same, e = entity_same, entities
    t, d = fk_free(dataset_entities).alias("st"), fk_free(datasets).alias("sd")
    stated = exists().where(
        t.c.entity_id == e.c.entity_id,
        t.c.until_ordinal.is_(None),
        d.c.dataset_pk == t.c.dataset_pk,
        _shown(d),
    )
    first = func.first_value(e.c.entity_id).over(
        partition_by=same.c.shown,
        order_by=((same.c.natural_id == same.c.shown).desc(), same.c.natural_id),
    )
    return (
        select(e.c.entity_id.label("member"), first.label("rep"))
        .select_from(same.join(e, e.c.natural_id == same.c.natural_id))
        .where(stated)
        .cte("rep")
    )


def _wholes(conn: Connection, entity_ids: Iterable[int]) -> dict[int, tuple[int, ...]]:
    """Of each of the entities that is one with others: every member of its set, the one it is
    read as first. An entity that stands alone is not in the answer."""
    ids = sorted(set(entity_ids))
    if not ids:
        return {}
    rep = _rep()
    mine = rep.alias("mine")
    rows = conn.execute(
        select(rep.c.member, rep.c.rep)
        .where(rep.c.rep.in_(select(mine.c.rep).where(mine.c.member.in_(ids))))
        .order_by(rep.c.rep, rep.c.member)
    ).all()
    sets: dict[int, list[int]] = {}
    for member, head in rows:
        sets.setdefault(int(head), [int(head)])
        if member != head:
            sets[int(head)].append(int(member))
    return {m: tuple(whole) for whole in sets.values() if len(whole) > 1 for m in whole}


def joined(conn: Connection) -> dict[int, tuple[int, ...]]:
    """Every entity that is one with others, with all of its set, the one it is read as first:
    for a reader that walks many relationships and reads each end as the entity it is."""
    rep = _rep()
    sets: dict[int, list[int]] = {}
    rows = conn.execute(select(rep.c.member, rep.c.rep).order_by(rep.c.rep, rep.c.member))
    for member, head in rows:
        sets.setdefault(int(head), [int(head)])
        if member != head:
            sets[int(head)].append(int(member))
    return {m: tuple(whole) for whole in sets.values() if len(whole) > 1 for m in whole}


def nodes(conn: Connection, heads: Sequence[int]) -> dict[int, dict[str, Any]]:
    """Each of ``heads`` with what every shown dataset says of it and of those it is one with."""
    return _nodes(conn, heads)


def _nodes(conn: Connection, heads: Sequence[int]) -> dict[int, dict[str, Any]]:
    """Each of ``heads`` as one graph node: what every shown dataset says of it and of the
    entities it is one with, which ``same`` lists with why each is joined."""
    wholes = _wholes(conn, heads)
    members = sorted({i for head in heads for i in wholes.get(head, (head,))})
    stated = _statements(conn, members)
    twins = [stated[i]["id"] for head in heads for i in wholes.get(head, ())[1:] if i in stated]
    why = {}
    if twins:
        why = dict(
            conn.execute(
                select(entity_same.c.natural_id, entity_same.c.reasons).where(
                    entity_same.c.natural_id.in_(twins)
                )
            ).all()
        )
    out: dict[int, dict[str, Any]] = {}
    for head in heads:
        node = stated.get(head)
        if node is None:
            continue
        others = [stated[i] for i in wholes.get(head, ())[1:] if i in stated]
        if others:
            node = {
                **node,
                "sources": [*node["sources"], *(s for other in others for s in other["sources"])],
                "same": [
                    {
                        "id": other["id"],
                        "label": other["label"],
                        "entity_type": other["entity_type"],
                        "props": other["props"],
                        "datasets": [s["dataset"] for s in other["sources"]],
                        "why": why.get(other["id"]) or [],
                    }
                    for other in others
                ],
            }
        out[head] = node
    return out


def _statements(conn: Connection, entity_ids: list[int]) -> dict[int, dict[str, Any]]:
    """Each thing as a graph node: what every shown dataset says of it, the first loaded first."""
    t, d, r, e = dataset_entities, datasets, dataset_releases, entities
    rows = conn.execute(
        select(
            t.c.entity_id,
            e.c.natural_id,
            t.c.entity_type,
            t.c.label,
            t.c.retired,
            t.c.props,
            d.c.title,
            d.c.landing_url,
            d.c.licence,
            d.c.licence_url,
            d.c.credit_text,
            d.c.show,
            d.c.show_basis,
            r.c.version,
            r.c.released_at,
        )
        .select_from(
            t.join(d, d.c.dataset_pk == t.c.dataset_pk)
            .join(r, and_(r.c.dataset_pk == d.c.dataset_pk, r.c.state == "current"))
            .join(e, e.c.entity_id == t.c.entity_id)
        )
        .where(t.c.entity_id.in_(entity_ids), t.c.until_ordinal.is_(None), _shown(d))
        .order_by(t.c.entity_id, d.c.dataset_pk)
    )
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        node = out.setdefault(
            int(row.entity_id),
            {
                "id": row.natural_id,
                "entity_type": row.entity_type,
                "label": row.label,
                "retired": row.retired,
                "props": dict(row.props or {}),
                "sources": [],
            },
        )
        node["sources"].append(_source(row))
    return out


def _source(row: Any) -> dict[str, Any]:
    source = {
        "origin": "reference",
        "dataset": row.title,
        "url": row.landing_url,
        "version": row.version,
        "released_at": row.released_at.date().isoformat() if row.released_at else None,
        "licence": row.licence,
        "licence_url": row.licence_url,
        "credit": row.credit_text,
    }
    if row.show == "conditional":
        source["condition"] = row.show_basis or "conditions apply"
    return source


def facts(conn: Connection, *, q: str = "", limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """The links of shown datasets that carry the words they rest on (``proof`` in their
    attributes), by the name of their first thing, and the number there are."""
    k, s, d = claims, assertions, datasets
    a, b = dataset_entities.alias("a"), dataset_entities.alias("b")

    def named(t: Any, end: Any) -> ColumnElement[bool]:
        return and_(
            t.c.entity_id == end, t.c.dataset_pk == s.c.dataset_pk, t.c.until_ordinal.is_(None)
        )

    joined = (
        s.join(d, d.c.dataset_pk == s.c.dataset_pk)
        .join(k, k.c.claim_id == s.c.claim_id)
        .join(a, named(a, k.c.from_id))
        .join(b, named(b, k.c.to_id))
    )
    where = [
        _shown(d),
        s.c.until_ordinal.is_(None),
        func.jsonb_typeof(s.c.props["proof"]) == "array",
    ]
    if q.strip():
        where.append(or_(*(func.lower(t.c.label).like(_like(q)) for t in (a, b))))
    total = conn.execute(select(func.count()).select_from(joined).where(*where)).scalar_one()
    rows = conn.execute(
        select(
            k.c.claim_id,
            k.c.type,
            s.c.props,
            d.c.title,
            *(
                column.label(f"{end}_{name}")
                for end, t in (("a", a), ("b", b))
                for name, column in (
                    ("label", t.c.label),
                    ("entity_type", t.c.entity_type),
                    ("pk", t.c.entity_id),
                )
            ),
        )
        .select_from(joined)
        .where(*where)
        .order_by(a.c.label, b.c.label, k.c.claim_id, s.c.dataset_pk)
        .limit(min(max(limit, 1), MAX_PER_GROUP))
        .offset(max(offset, 0))
    ).all()
    ids = {
        int(pk): natural_id
        for pk, natural_id in conn.execute(
            select(entities.c.entity_id, entities.c.natural_id).where(
                entities.c.entity_id.in_({p for r in rows for p in (r.a_pk, r.b_pk)})
            )
        )
    }
    return {
        "total": int(total),
        "facts": [
            {
                "key": f"{r.claim_id}",
                "type": r.type,
                "from": {"id": ids[r.a_pk], "label": r.a_label, "entity_type": r.a_entity_type},
                "to": {"id": ids[r.b_pk], "label": r.b_label, "entity_type": r.b_entity_type},
                "proof": r.props["proof"],
                "checked": r.props.get("checked"),
                "dataset": r.title,
            }
            for r in rows
        ],
    }


def neighbourhood(
    conn: Connection, natural_id: str, *, per_group: int = PER_GROUP
) -> Optional[dict[str, Any]]:
    """The entity ``natural_id``, the entities its relationships reach and those relationships,
    each with the datasets that state it; None when no shown dataset states the entity.

    Entities that are one (``entity_same``) are read as one: the answer's ``id`` is the one the
    set is shown as, its node carries what every member's dataset says, and the relationships of
    every member are its own. At most ``per_group`` neighbours of one relationship type, direction
    and entity type, those that are not retired first; ``left`` counts the others of each group.
    """
    per_group = max(1, min(per_group, MAX_PER_GROUP))
    seed = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    if seed is None or seed not in _statements(conn, [int(seed)]):
        return None
    members = _wholes(conn, [int(seed)]).get(int(seed), (int(seed),))
    head = members[0]
    k, s, d, t = claims, assertions, datasets, dataset_entities
    rep = _rep()
    ends = union_all(
        select(k.c.claim_id, k.c.type, literal("out").label("way"), k.c.to_id.label("other")).where(
            k.c.from_id.in_(members)
        ),
        select(k.c.claim_id, k.c.type, literal("in"), k.c.from_id).where(k.c.to_id.in_(members)),
    ).subquery("ends")
    # The other end as the entity it is read as: two members of one set are one neighbour.
    reached = func.coalesce(rep.c.rep, ends.c.other)
    stated = (
        select(
            ends.c.type,
            ends.c.way,
            reached.label("other"),
            func.array_agg(distinct(ends.c.claim_id)).label("claims"),
        )
        .select_from(
            ends.join(s, s.c.claim_id == ends.c.claim_id)
            .join(d, d.c.dataset_pk == s.c.dataset_pk)
            .outerjoin(rep, rep.c.member == ends.c.other)
        )
        .where(s.c.until_ordinal.is_(None), _shown(d), reached.not_in(members))
        .group_by(ends.c.type, ends.c.way, reached)
        .subquery("stated")
    )
    other = (
        select(
            t.c.entity_id,
            func.bool_and(t.c.retired).label("retired"),
            func.min(t.c.label).label("label"),
            func.min(t.c.entity_type).label("entity_type"),
        )
        .join(d, d.c.dataset_pk == t.c.dataset_pk)
        .where(t.c.until_ordinal.is_(None), _shown(d), t.c.entity_id.in_(select(stated.c.other)))
        .group_by(t.c.entity_id)
        .subquery("other")
    )
    group = (stated.c.type, stated.c.way, other.c.entity_type)
    ranked = (
        select(
            stated,
            other.c.entity_type,
            func.row_number()
            .over(partition_by=group, order_by=(other.c.retired, other.c.label, stated.c.other))
            .label("rank"),
            func.count().over(partition_by=group).label("total"),
        )
        .join(other, other.c.entity_id == stated.c.other)
        .subquery("ranked")
    )
    hits = conn.execute(
        select(ranked)
        .where(ranked.c.rank <= per_group)
        .order_by(ranked.c.type, ranked.c.way, ranked.c.entity_type, ranked.c.rank)
    ).all()
    left: dict[tuple[str, str, str], int] = {}
    for hit in hits:
        if hit.total > per_group:
            left[(hit.type, hit.way, hit.entity_type)] = int(hit.total) - per_group
    # What the stored joins do not hold and may still be the same entity: for a person to judge.
    numbered_as = _same_number(conn, members)
    named_as = _same_name(conn, members) - numbered_as.keys()
    folded = _wholes(conn, [*numbered_as, *named_as])
    same = {folded.get(i, (i,))[0]: number for i, number in numbered_as.items()}
    alike = {folded.get(i, (i,))[0] for i in named_as} - same.keys() - {int(h.other) for h in hits}
    nodes = _nodes(conn, [head, *(int(h.other) for h in hits), *same, *sorted(alike)])
    said = _link_statements(conn, [int(c) for h in hits for c in h.claims])
    edges = []
    for hit in hits:
        a, b = (head, int(hit.other)) if hit.way == "out" else (int(hit.other), head)
        about = [said[int(c)] for c in sorted(hit.claims) if int(c) in said]
        sources: list[dict[str, Any]] = []
        for one in about:
            sources += [source for source in one["sources"] if source not in sources]
        edges.append(
            {
                "type": hit.type,
                "from": nodes[a]["id"],
                "to": nodes[b]["id"],
                "props": about[0]["props"] if about else {},
                "sources": sources,
            }
        )
    for twin, number in same.items():
        if twin in nodes:
            edges.append(
                {
                    "type": SAME_NUMBER,
                    "from": nodes[head]["id"],
                    "to": nodes[twin]["id"],
                    "props": {"number": number},
                    "sources": [],
                }
            )
    for twin in sorted(alike & nodes.keys()):
        edges.append(
            {
                "type": SAME_NAME,
                "from": nodes[head]["id"],
                "to": nodes[twin]["id"],
                "props": {},
                "sources": [],
            }
        )
    return {
        "id": nodes[head]["id"],
        "asked": natural_id,
        "nodes": list(nodes.values()),
        "edges": edges,
        "left": [
            {"type": type_, "way": way, "entity_type": kind, "count": n}
            for (type_, way, kind), n in sorted(left.items())
        ],
    }


def _same_name(conn: Connection, seeds: Sequence[int]) -> set[int]:
    """The entities of other shown datasets whose name, or another name they go by, is one of
    the names of ``seeds``, which are one entity."""
    t, d = dataset_entities, datasets
    rows = conn.execute(
        select(t.c.dataset_pk, t.c.label, t.c.props["aliases"].label("aliases"))
        .join(d, d.c.dataset_pk == t.c.dataset_pk)
        .where(t.c.entity_id.in_(seeds), t.c.until_ordinal.is_(None), _shown(d))
    ).all()
    names = {str(r.label).casefold() for r in rows}
    names |= {str(a).casefold() for r in rows if isinstance(r.aliases, list) for a in r.aliases}
    names = {n for n in names if len(n) > 2}
    if not names:
        return set()
    wanted = sorted(names)
    found = conn.execute(
        select(t.c.entity_id)
        .distinct()
        .join(d, d.c.dataset_pk == t.c.dataset_pk)
        .where(
            _shown(d),
            t.c.until_ordinal.is_(None),
            t.c.entity_id.not_in(seeds),
            t.c.dataset_pk.not_in([r.dataset_pk for r in rows]),
            or_(func.lower(t.c.label).in_(wanted), _called(lambda name: name.in_(wanted))),
        )
        .order_by(t.c.entity_id)
        .limit(MAX_SAME)
    )
    return {int(i) for i in found.scalars()}


def _called(is_named: Callable[[Any], ColumnElement[bool]]) -> ColumnElement[bool]:
    """Whether another name of the thing, in lower case, is one that is asked for."""
    aliases = dataset_entities.c.props["aliases"]
    other = func.jsonb_array_elements_text(
        case((func.jsonb_typeof(aliases) == "array", aliases), else_=func.jsonb_build_array())
    ).table_valued("name")
    return select(literal(1)).select_from(other).where(is_named(func.lower(other.c.name))).exists()


def _same_number(conn: Connection, seeds: Sequence[int]) -> dict[int, str]:
    """The entities that go by a public number of ``seeds``, which are one entity, as shown
    datasets give them."""
    d1, d2 = fk_free(datasets).alias("d1"), fk_free(datasets).alias("d2")
    mine, theirs = fk_free(dataset_identifiers).alias("m"), fk_free(dataset_identifiers).alias("o")
    rows = conn.execute(
        select(theirs.c.entity_id, func.min(theirs.c.value))
        .select_from(
            mine.join(
                theirs, and_(theirs.c.scheme == mine.c.scheme, theirs.c.value == mine.c.value)
            )
            .join(d1, d1.c.dataset_pk == mine.c.dataset_pk)
            .join(d2, d2.c.dataset_pk == theirs.c.dataset_pk)
        )
        .where(
            _shown(d1),
            _shown(d2),
            mine.c.entity_id.in_(seeds),
            theirs.c.entity_id.not_in(seeds),
            mine.c.until_ordinal.is_(None),
            theirs.c.until_ordinal.is_(None),
        )
        .group_by(theirs.c.entity_id)
        .order_by(theirs.c.entity_id)
        .limit(MAX_SAME)
    )
    return {int(entity): str(value) for entity, value in rows}


def _link_statements(conn: Connection, link_ids: list[int]) -> dict[int, dict[str, Any]]:
    s, d, r = assertions, datasets, dataset_releases
    out: dict[int, dict[str, Any]] = {}
    for row in conn.execute(
        select(
            s.c.claim_id,
            s.c.props,
            s.c.valid_from,
            s.c.valid_until,
            d.c.title,
            d.c.landing_url,
            d.c.licence,
            d.c.licence_url,
            d.c.credit_text,
            d.c.show,
            d.c.show_basis,
            r.c.version,
            r.c.released_at,
        )
        .select_from(
            s.join(d, d.c.dataset_pk == s.c.dataset_pk).join(
                r, and_(r.c.dataset_pk == d.c.dataset_pk, r.c.state == "current")
            )
        )
        .where(s.c.claim_id.in_(link_ids), s.c.until_ordinal.is_(None), _shown(d))
        .order_by(s.c.claim_id, d.c.dataset_pk)
    ):
        about = out.setdefault(int(row.claim_id), {"props": dict(row.props or {}), "sources": []})
        source = _source(row)
        for field in ("valid_from", "valid_until"):
            if getattr(row, field):
                source[field] = getattr(row, field).isoformat()
        about["sources"].append(source)
    return out
