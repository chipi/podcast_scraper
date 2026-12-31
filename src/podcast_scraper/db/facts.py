"""Facts read from an item's text: write a reading, read facts, and keep a person's word (RFC-150).

A fact belongs to the document it was read from and goes with it. A person's decision names the
item and the two names, so it holds when the item is read again.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple, Optional

from sqlalchemy import and_, case, delete, func, insert, or_, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.sql import ColumnElement

from podcast_scraper.db.corpus_spans import segment_lengths, segment_range
from podcast_scraper.db.fk_free import fk_free
from podcast_scraper.db.graph import _served
from podcast_scraper.db.importers.corpus_documents import variant_for
from podcast_scraper.db.intents import ANALYSIS, served_variants_of
from podcast_scraper.db.schema import (
    content_items,
    documents,
    entities,
    fact_decisions,
    item_facts,
    item_readings,
    segments,
    sources,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.facts.reading import Reading

NEEDS = "needs"
MAX_LISTED = 200
#: How much of the text around a quote a list carries, so that it can be judged.
AROUND_SEGMENTS = 3
AROUND_CHARS = 300
#: What a list may be narrowed to: served, not yet judged by a person, judged, or refused by the
#: checker with no person's word.
STATES = ("shown", "new", "right", "wrong", "refused")
#: What a checker said of a fact; ``unsure`` is a kept fact of a method that only proposes.
VERDICTS = ("right", "wrong", "unsure")


class Body(NamedTuple):
    """An item's served transcript as it is stored."""

    item_id: int
    document_id: int
    body_sha256: str
    text: str
    show: str


class BodyChanged(Exception):
    """The document's body is not the one that was read."""


class NoSuchFact(Exception):
    """No stored fact of the item has these names."""


def name_key(name: str) -> str:
    """A name as decisions compare it: lower case, single spaces, no leading article."""
    plain = " ".join(name.replace("\u2019", "'").casefold().split()).strip(" .,;:\"'")
    return re.sub(r"^(?:the|an?) (?=\S)", "", plain) or plain


def _document(conn: Connection, item_id: int) -> Optional[int]:
    language, served = served_variants_of(conn, [item_id]).get(item_id, (None, {}))
    picked = variant_for(ANALYSIS, served, language)
    return served[picked] if picked is not None else None


def load_body(conn: Connection, item_id: int) -> Optional[Body]:
    """The text to read for facts, or ``None`` when the item is not served or has no transcript
    with a known hash."""
    c, s = fk_free(content_items).alias("c"), fk_free(sources).alias("s")
    row = conn.execute(
        select(s.c.title)
        .select_from(c.join(s, s.c.source_id == c.c.source_id))
        .where(c.c.item_id == item_id, _served(c, Viewer.ADMIN))
    ).one_or_none()
    document_id = _document(conn, item_id) if row else None
    if row is None or document_id is None:
        return None
    sha = conn.execute(
        select(documents.c.body_sha256).where(documents.c.document_id == document_id)
    ).scalar_one()
    parts = conn.execute(
        select(segments.c.text)
        .where(segments.c.item_id == item_id, segments.c.document_id == document_id)
        .order_by(segments.c.seq)
    ).scalars()
    text = "".join(parts)
    return Body(item_id, document_id, str(sha), text, str(row.title)) if sha and text else None


def is_read(conn: Connection, body: Body, method: str) -> bool:
    """Whether this method has read this body."""
    r = item_readings
    found = conn.execute(
        select(r.c.reading_id).where(
            r.c.item_id == body.item_id,
            r.c.document_id == body.document_id,
            r.c.body_sha256 == body.body_sha256,
            r.c.method == method,
        )
    ).first()
    return found is not None


def write_reading(conn: Connection, body: Body, method: str, reading: Reading) -> int:
    """Store what ``method`` found in ``body``, in place of any earlier reading of the document,
    and return the number of facts stored. :class:`BodyChanged` when the text was replaced since
    it was loaded."""
    now = conn.execute(
        select(documents.c.body_sha256)
        .where(documents.c.item_id == body.item_id, documents.c.document_id == body.document_id)
        .with_for_update()
    ).scalar_one_or_none()
    if now != body.body_sha256:
        raise BodyChanged(f"item {body.item_id}: its transcript changed while it was read")
    if any(f.verdict not in VERDICTS for f in reading.facts):
        raise ValueError("a fact without a verdict is not stored")
    key = {"item_id": body.item_id, "document_id": body.document_id}
    conn.execute(
        delete(item_readings).where(
            item_readings.c.item_id == body.item_id, item_readings.c.document_id == body.document_id
        )
    )
    conn.execute(
        insert(item_readings).values(
            **key, body_sha256=body.body_sha256, method=method, counts=dict(reading.counts)
        )
    )
    cuts = segment_lengths(conn, body.item_id, body.document_id)
    rows = []
    for f in reading.facts:
        place = segment_range(cuts, f.start, f.end)
        rows.append(
            {
                **key,
                "type": NEEDS,
                "from_text": f.a,
                "to_text": f.b,
                "from_key": name_key(f.a),
                "to_key": name_key(f.b),
                "quote": body.text[f.start : f.end],
                "start_seq": place[0],
                "start_offset": place[1],
                "end_seq": place[2],
                "end_offset": place[3],
                "char_start": f.start,
                "char_end": f.end,
                "verdict": f.verdict,
            }
        )
    if rows:
        conn.execute(insert(item_facts), rows)
    return len(rows)


def _standing() -> Any:
    return fk_free(fact_decisions).alias("w")


def _state(w: Any, f: Any, r: Any, state: str) -> ColumnElement[bool]:
    """A person's ``right`` on what a method only proposed is a word on the words of that reading:
    it does not carry to other words that a later reading proposes for the same two names. Such a
    fact is new again. A ``wrong`` holds over every reading, and so does a word on a checked fact.
    """
    kind, verdict = w.c.kind, f.c.verdict
    seen = or_(verdict != "unsure", w.c.decided_at >= r.c.read_at)
    said_right = and_(kind == "right", seen)
    conditions: dict[str, ColumnElement[bool]] = {
        "shown": or_(said_right, and_(kind.is_(None), verdict == "right")),
        # What nobody decided yet: kept by a checker, or only proposed by a method that proposes.
        "new": and_(or_(kind.is_(None), and_(kind == "right", ~seen)), verdict != "wrong"),
        "right": said_right,
        "wrong": kind == "wrong",
        "refused": and_(kind.is_(None), verdict == "wrong"),
    }
    return conditions[state]


def list_facts(
    conn: Connection,
    *,
    viewer: Viewer,
    state: str = "shown",
    source: Optional[str] = None,
    item: Optional[str] = None,
    q: str = "",
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Facts of the items ``viewer`` may see, the newest item first, each with its words, their
    speakers and their moment, and the number there are. Only of a document that is still served."""
    f, c, s, r, w, joined, where = _listed(viewer, state)
    if source:
        where.append(s.c.natural_id == source)
    if item:
        where.append(c.c.natural_id == item)
    text = " ".join(q.split())
    if text:
        like = "%" + re.sub(r"([%_\\])", r"\\\1", text.lower()) + "%"
        where.append(or_(*(func.lower(x).like(like) for x in (f.c.from_text, f.c.to_text))))
    total = conn.execute(select(func.count()).select_from(joined).where(*where)).scalar_one()
    rows = conn.execute(
        select(
            f,
            c.c.natural_id.label("item"),
            c.c.title.label("item_title"),
            c.c.slug,
            c.c.published_at,
            s.c.natural_id.label("source"),
            s.c.title.label("source_title"),
            r.c.method,
            r.c.read_at,
            w.c.kind.label("decided"),
            w.c.reviewer,
            w.c.reason,
        )
        .select_from(joined)
        .where(*where)
        .order_by(c.c.published_at.desc().nulls_last(), c.c.item_id.desc(), f.c.char_start)
        .limit(min(max(limit, 1), MAX_LISTED))
        .offset(max(offset, 0))
    ).all()
    said = _said(conn, rows)
    return {
        "total": int(total),
        "facts": [
            {
                "id": int(x.fact_id),
                "type": x.type,
                "from": x.from_text,
                "to": x.to_text,
                "held": x.held,
                "quote": x.quote,
                "before": said[x.fact_id].before,
                "after": said[x.fact_id].after,
                "speakers": said[x.fact_id].speakers,
                "start_ms": said[x.fact_id].start_ms,
                "item": {
                    "id": x.item,
                    "title": x.item_title,
                    "slug": x.slug,
                    "published_at": x.published_at.isoformat() if x.published_at else None,
                },
                "source": {"id": x.source, "title": x.source_title},
                "method": x.method,
                "checker": x.verdict,
                "decided": x.decided,
                "reviewer": x.reviewer,
                "reason": x.reason,
            }
            for x in rows
        ],
    }


def shown_words(conn: Connection, viewer: Viewer) -> list[Any]:
    """Every fact that is shown to ``viewer``, as ``from_text``, ``to_text``, ``quote`` and where it
    was said (``source_title``, ``item_title``, ``published_at``): all of them in one read, without
    the words around each, for a reader that asks of all at once (``db.exposure``)."""
    f, c, s, _r, _w, joined, where = _listed(viewer, "shown")
    return list(
        conn.execute(
            select(
                f.c.from_text,
                f.c.to_text,
                f.c.quote,
                c.c.title.label("item_title"),
                c.c.published_at,
                s.c.title.label("source_title"),
            )
            .select_from(joined)
            .where(*where)
            .order_by(c.c.published_at.desc().nulls_last(), c.c.item_id.desc(), f.c.char_start)
        )
    )


def _listed(viewer: Viewer, state: str) -> tuple[Any, Any, Any, Any, Any, Any, list[Any]]:
    """The facts of the items ``viewer`` may see that are in ``state``, only of a document that is
    still served: the tables, their join and its conditions."""
    if state not in STATES:
        raise ValueError(f"state {state!r} is not one of {STATES}")
    f, c, s = (
        fk_free(t).alias(a) for t, a in ((item_facts, "f"), (content_items, "c"), (sources, "s"))
    )
    r, newer, w = fk_free(item_readings).alias("r"), fk_free(documents).alias("newer"), _standing()
    joined = (
        f.join(c, c.c.item_id == f.c.item_id)
        .join(s, s.c.source_id == c.c.source_id)
        .join(r, and_(r.c.item_id == f.c.item_id, r.c.document_id == f.c.document_id))
        .outerjoin(
            w,
            and_(
                w.c.item_id == f.c.item_id,
                w.c.type == f.c.type,
                w.c.from_key == f.c.from_key,
                w.c.to_key == f.c.to_key,
                w.c.withdrawn_at.is_(None),
            ),
        )
    )
    where = [
        _served(c, viewer),
        ~select(newer.c.document_id)
        .where(newer.c.item_id == f.c.item_id, newer.c.supersedes_id == f.c.document_id)
        .exists(),
        _state(w, f, r, state),
    ]
    return f, c, s, r, w, joined, where


class _Said(NamedTuple):
    speakers: list[str]
    start_ms: Optional[int]
    before: str
    after: str


def _said(conn: Connection, rows: Any) -> dict[int, _Said]:
    """By fact, who speaks its words, in order, when the first of them starts, and the text just
    before and after them."""
    if not rows:
        return {}
    f, g, e = (
        fk_free(t).alias(a) for t, a in ((item_facts, "f"), (segments, "g"), (entities, "e"))
    )
    name = case((g.c.speaker_id.is_not(None), e.c.label), else_=g.c.speaker_label)
    near = g.c.seq.between(f.c.start_seq - AROUND_SEGMENTS, f.c.end_seq + AROUND_SEGMENTS)
    statement = (
        select(f.c.fact_id, name.label("name"), g.c.seq, g.c.start_ms, g.c.text)
        .select_from(
            f.join(
                g, and_(g.c.item_id == f.c.item_id, g.c.document_id == f.c.document_id, near)
            ).outerjoin(e, e.c.entity_id == g.c.speaker_id)
        )
        .where(f.c.fact_id.in_([x.fact_id for x in rows]))
        .order_by(f.c.fact_id, g.c.seq)
    )
    by_fact: dict[int, list[Any]] = {}
    for found in conn.execute(statement):
        by_fact.setdefault(found.fact_id, []).append(found)
    out = {}
    for x in rows:
        parts = by_fact.get(x.fact_id, [])
        own = [p for p in parts if x.start_seq <= p.seq <= x.end_seq]
        before = "".join(p.text for p in parts if p.seq < x.start_seq)
        after = "".join(p.text for p in parts if p.seq > x.end_seq)
        if own:
            before += own[0].text[: x.start_offset]
            after = own[-1].text[x.end_offset :] + after
        out[x.fact_id] = _Said(
            list(dict.fromkeys(p.name for p in own if p.name)),
            own[0].start_ms if own else None,
            _tail(before),
            _tail(after[::-1])[::-1],
        )
    return out


def _tail(text: str) -> str:
    """The last whole words of ``text``, ``AROUND_CHARS`` at most."""
    if len(text) <= AROUND_CHARS:
        return text
    return text[-AROUND_CHARS:].partition(" ")[2]


def _named(conn: Connection, fact_id: int, viewer: Viewer) -> Any:
    f, c = fk_free(item_facts).alias("f"), fk_free(content_items).alias("c")
    row = conn.execute(
        select(f.c.item_id, f.c.type, f.c.from_key, f.c.to_key)
        .select_from(f.join(c, c.c.item_id == f.c.item_id))
        .where(f.c.fact_id == fact_id, _served(c, viewer))
    ).one_or_none()
    if row is None:
        raise NoSuchFact(f"no fact {fact_id}")
    return row


def _withdraw(conn: Connection, row: Any, by: str) -> int:
    w = fact_decisions
    done = conn.execute(
        update(w)
        .where(
            w.c.item_id == row.item_id,
            w.c.type == row.type,
            w.c.from_key == row.from_key,
            w.c.to_key == row.to_key,
            w.c.withdrawn_at.is_(None),
        )
        .values(withdrawn_by=by, withdrawn_at=func.now())
    )
    return int(done.rowcount)


def decide(
    conn: Connection,
    fact_id: int,
    kind: Optional[str],
    *,
    by: str,
    viewer: Viewer,
    reason: Optional[str] = None,
) -> None:
    """A person's word on what the item says of the fact's two names: ``right``, ``wrong``, or
    ``None`` to take the last word back. The last word is withdrawn, never deleted."""
    if kind not in ("right", "wrong", None):
        raise ValueError(f"{kind!r} is not right, wrong or None")
    if not by.strip():
        raise ValueError("a decision needs a name")
    row = _named(conn, fact_id, viewer)
    # Two people at once: the second waits here, and then withdraws what the first said.
    conn.execute(
        select(content_items.c.item_id)
        .where(content_items.c.item_id == row.item_id)
        .with_for_update(key_share=True)
    )
    _withdraw(conn, row, by)
    if kind is not None:
        conn.execute(
            insert(fact_decisions).values(
                item_id=row.item_id,
                type=row.type,
                from_key=row.from_key,
                to_key=row.to_key,
                kind=kind,
                reviewer=by,
                reason=(reason or "").strip() or None,
            )
        )
