"""The checker of proposed joins, on the database: which pairs are to be asked, what each
dataset says of them, and the answers as they are kept (``knowledge_check`` holds the question).

Reading and writing are apart, so that no lock is held while a model is asked: :func:`pending`
reads, the caller asks, :func:`record` writes, and ``db.knowledge_same.rebuild`` then lets the
rules read the answers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from sqlalchemy import delete, insert, select, tuple_
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_check as kc, knowledge_joins as kj
from podcast_scraper.db import knowledge_members
from podcast_scraper.db.knowledge import _shown
from podcast_scraper.db.schema import (
    assertions,
    claims,
    dataset_entities,
    datasets,
    entities,
    entity_same_checks,
)
from podcast_scraper.knowledge_types import registry


@dataclass(frozen=True)
class Question:
    """One pair to put to the checker, with everything it reads and the hash of that."""

    a: str
    b: str
    rule: str
    why: str
    first: kc.Side
    second: kc.Side
    read_hash: str


def sides(conn: Connection, ids: Iterable[str]) -> dict[str, kc.Side]:
    """What the shown datasets say now of each of ``ids``: every property in the words its
    module declares, and what they relate it to, each relationship in its declared words."""
    wanted = sorted(set(ids))
    known = registry()
    t, d, e = dataset_entities, datasets, entities
    rows = conn.execute(
        select(e.c.natural_id, e.c.entity_id, t.c.entity_type, t.c.label, t.c.props, d.c.title)
        .select_from(
            t.join(d, d.c.dataset_pk == t.c.dataset_pk).join(e, e.c.entity_id == t.c.entity_id)
        )
        .where(
            e.c.natural_id.in_(wanted),
            _shown(d),
            t.c.until_ordinal.is_(None),
            t.c.retired.is_(False),
        )
        .order_by(d.c.dataset_pk, t.c.entity_id)
    ).all()
    says: dict[str, list[kc.Said]] = defaultdict(list)
    numbers: dict[int, str] = {}
    for row in rows:
        numbers[int(row.entity_id)] = row.natural_id
        declared = {p.name: p for p in known.properties_of(row.entity_type)}
        stated = []
        for name, value in sorted((row.props or {}).items()):
            one = declared.get(name)
            shown = kc.texts(value, one.kind) if one is not None else ""
            if one is not None and shown:
                stated.append((one.label, shown))
        says[row.natural_id].append(kc.Said(str(row.title), str(row.label), tuple(stated)))
    near = _near(conn, numbers)
    return {i: kc.Side(i, tuple(says.get(i, ())), near.get(i, ())) for i in wanted if says.get(i)}


def _near(
    conn: Connection, numbers: dict[int, str]
) -> dict[str, tuple[tuple[str, tuple[str, ...]], ...]]:
    """For each entity, what the shown datasets relate it to: the relationship in its declared
    words, and the names of the entities on its other end."""
    if not numbers:
        return {}
    k, s, d, t = claims, assertions, datasets, dataset_entities
    stands = (
        select(k.c.from_id, k.c.type, k.c.to_id)
        .select_from(
            s.join(k, k.c.claim_id == s.c.claim_id).join(d, d.c.dataset_pk == s.c.dataset_pk)
        )
        .where(_shown(d), s.c.until_ordinal.is_(None))
        .where(k.c.from_id.in_(numbers) | k.c.to_id.in_(numbers))
        .distinct()
    )
    links = conn.execute(stands).all()
    others = {int(x) for row in links for x in (row.from_id, row.to_id)}
    labels: dict[int, str] = {}
    named = (
        select(t.c.entity_id, t.c.label)
        .join(d, d.c.dataset_pk == t.c.dataset_pk)
        .where(t.c.entity_id.in_(others), _shown(d), t.c.until_ordinal.is_(None))
        .order_by(t.c.entity_id, t.c.label)
    )
    for entity_id, label in conn.execute(named):
        labels.setdefault(int(entity_id), str(label))
    types = registry().relationship_types
    found: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in links:
        kind = types.get(row.type)
        if kind is None:
            continue
        for mine, other, words in (
            (row.from_id, row.to_id, kind.label),
            (row.to_id, row.from_id, kind.inverse_label or f"{kind.label} (of)"),
        ):
            if int(mine) in numbers and int(other) in labels:
                found[numbers[int(mine)]][words].add(labels[int(other)])
    return {
        i: tuple(
            (words, tuple(sorted(names)[: kc.MOST_NAMES]))
            for words, names in sorted(kinds.items())[: kc.MOST_KINDS]
        )
        for i, kinds in found.items()
    }


def pending(
    conn: Connection, checker: str, order: Sequence[str] = ()
) -> tuple[list[Question], list[dict[str, Any]], list[tuple[str, str]], dict[str, int]]:
    """The pairs to put to ``checker`` now, the answers that need no asking, the kept answers
    that no longer rest on what is there, and the count of what was passed over and why.

    A pair is a candidate when the rules propose it, or when a checker's answer joins it today.
    Its question is what the checker would read now. A kept answer to that same question
    stands, and the pair is not asked again. Any other kept answer is stale: its text has
    changed, its question or its checker is another, its kind states no rule any more, or the
    rules no longer propose the pair. A stale answer is given back to be taken away before
    anything is asked, so that no join rests on it.

    A candidate is not asked when its kind declares no rule for a reader, and when joining it
    would break a limit of the rules whatever the answer. Where one of the two states nothing to
    read, the answer is ``cannot_tell`` without asking.
    """
    known = registry()
    things, found = knowledge_members.found(conn, order)
    settled_by = knowledge_members.decided(conn)
    kinds = {m.id: m.entity_type for m in things}
    c = entity_same_checks
    kept = conn.execute(select(c.c.a, c.c.b, c.c.read_hash, c.c.why)).all()
    stored = {(r.a, r.b): r.read_hash for r in kept}
    # A pair is put in the words it was first put in. What the rules say of a pair that an answer
    # joined or that a limit refused names that answer, and is never told with the question.
    asked_as = {(r.a, r.b): r.why for r in kept if r.why}
    candidates: dict[tuple[str, str], str] = {}
    for proposal in found.proposed:
        pair = (proposal.a, proposal.b)
        candidates[pair] = asked_as.get(pair) or proposal.why
    joined_by_it = set()
    for one in found.joined:
        for r in one.reasons:
            if r.rule == kj.CHECKED:
                pair = (r.a, r.b) if r.a < r.b else (r.b, r.a)
                joined_by_it.add(pair)
                candidates.setdefault(pair, asked_as.get(pair) or "they were proposed as one")
    counts: Counter[str] = Counter()
    ruled: dict[tuple[str, str], str] = {}
    for a, b in sorted(candidates):
        rule = known.same_by_reading(kinds[a])
        if rule:
            ruled[a, b] = rule
        else:
            counts["its kind declares no rule for a reader"] += 1
    read = sides(conn, {i for pair in ruled for i in pair})
    questions: list[Question] = []
    settled: list[dict[str, Any]] = []
    current: set[tuple[str, str]] = set()
    for (a, b), rule in sorted(ruled.items()):
        first, second = read.get(a), read.get(b)
        if first is None or second is None:
            counts["no shown dataset states one of them"] += 1
            continue
        why = candidates[a, b]
        tells = first.tells and second.tells
        digest = kc.read_hash(rule, why, first, second, checker if tells else kc.BY_RULE)
        if stored.get((a, b)) == digest:
            counts["answered already"] += 1
            current.add((a, b))
        elif (a, b) not in joined_by_it and kj.limit_between(
            found, things, a, b, apart=settled_by["apart"], accepted=settled_by["accept"]
        ):
            counts["joining would break a limit of the rules"] += 1
        elif not tells:
            counts["one of them states nothing to read"] += 1
            settled.append(_row(a, b, kc.CANNOT_TELL, "", kc.BY_RULE, digest, why))
        else:
            questions.append(Question(a, b, rule, why, first, second, digest))
    stale = sorted(set(stored) - current)
    if stale:
        counts["kept answers that no longer rest on what is there"] = len(stale)
    return questions, settled, stale, dict(counts)


def _row(
    a: str, b: str, answer: str, reason: str, checker: str, digest: str, why: str
) -> dict[str, Any]:
    return {
        "why": why,
        "a": a,
        "b": b,
        "answer": answer,
        "reason": reason,
        "checker": checker,
        "question": kc.QUESTION,
        "read_hash": digest,
    }


def answered(question: Question, answer: str, reason: str, checker: str) -> dict[str, Any]:
    """A checker's answer to ``question`` as the row that :func:`record` keeps."""
    return _row(question.a, question.b, answer, reason, checker, question.read_hash, question.why)


def record(conn: Connection, rows: Sequence[dict[str, Any]]) -> int:
    """Keep the answers, each in place of what was kept for its pair. It takes effect at the
    next rebuild of the joins."""
    if not rows:
        return 0
    c = entity_same_checks
    conn.execute(delete(c).where(tuple_(c.c.a, c.c.b).in_([(r["a"], r["b"]) for r in rows])))
    conn.execute(insert(c), list(rows))
    return len(rows)


def forget(conn: Connection, pairs: Sequence[tuple[str, str]]) -> int:
    """Take away the kept answers on ``pairs``: they no longer rest on what is there."""
    if not pairs:
        return 0
    c = entity_same_checks
    done = conn.execute(delete(c).where(tuple_(c.c.a, c.c.b).in_(list(pairs))))
    return int(done.rowcount or 0)


def answers(conn: Connection) -> list[dict[str, Any]]:
    """Every kept answer, the newest first."""
    c = entity_same_checks
    rows = conn.execute(select(c).order_by(c.c.asked_at.desc(), c.c.a, c.c.b)).mappings()
    return [{**row, "asked_at": row["asked_at"].isoformat()} for row in rows]
