"""Keyed reads for Common's GI explore on rows (``stages/gi/explore.py``): the insight explorer,
the topic leaderboard, the served-GI gate, and the storyline registry's pending seed.

A module of its own, not :mod:`podcast_scraper.db.intents`, so the 0055 and 0063 code digests do
not change: ``upgrade.outcome_hook.code_digest`` hashes every file in a migration's import closure
byte for byte, and ``intents`` is in both closures. Nothing in either closure may import this
module; it imports from ``intents`` and ``graph`` freely.

Each read matches what explore computes from the files over the same rows (Common's
``gi_artifacts_from_rows`` and ``gi_shown_view``): the written ABOUT topic's label, the quote
speaker's canonical id and shown name with raw labels withheld (``load.build_inspect_output``),
``grounding_confidence`` of a grounded insight, and the files' scan order (items by GI path, then
insights by rank) for ties. Case folding is Postgres ``lower()``, which differs from Python's
``str.lower()`` on some non-ASCII casings."""

from __future__ import annotations

from typing import Any, Collection, Optional, Sequence

from sqlalchemy import (
    and_,
    case,
    cast,
    distinct,
    func,
    literal,
    not_,
    or_,
    REAL,
    select,
    true,
    union,
    union_all,
)
from sqlalchemy.engine import Connection

from podcast_scraper.content_types import gi_content_types
from podcast_scraper.db.cluster_seeds import _PENDING
from podcast_scraper.db.graph import (
    _served,
    _shown_label_of,
    insight_shown,
    quote_current,
    raw_speaker_label,
    served_canonical,
)
from podcast_scraper.db.intents import _keys
from podcast_scraper.db.schema import (
    cluster_registry_seeds,
    content_items,
    entities,
    evidence,
    insight_mentions,
    insight_support,
    insights,
)
from podcast_scraper.db.viewer import Viewer

#: The largest ``limit`` the explore reads take: the ``/explore`` route's range.
EXPLORE_MAX_LIMIT = 500
#: The label of an insight ABOUT no topic in :func:`topic_insight_leaderboard`.
UNTAGGED = "(untagged)"
EXPLORE_ORDERS = ("confidence", "time")

_METADATA_SUFFIX = r"\.metadata\.json$"
#: ``graph_id_utils.is_raw_label_person_id`` as two Postgres patterns: the legacy detector default,
#: and the tail of a ``person:speaker-`` voice whose only name is a raw label.
_RAW_LEGACY_ID = r"^person:unknown-guest-\d+$"
_RAW_VOICE_TAIL = r"(^|-)(\d+|unknown-guest-\d+)$"


def _check_limit(limit: int) -> None:
    if not 1 <= limit <= EXPLORE_MAX_LIMIT:
        raise ValueError(f"limit must be 1..{EXPLORE_MAX_LIMIT}, got {limit}")


def _filter_key(value: Optional[str]) -> Optional[str]:
    key = (value or "").strip().lower()
    return key or None


def _gi_item(c: Any, content_types: Collection[str], *, viewer: Viewer) -> Any:
    return and_(_served(c, viewer), c.c.has_gi, c.c.content_type.in_(sorted(content_types)))


def _gi_path_parts(c: Any) -> Any:
    """The item's GI path as explore's file scan sorts it (``Path`` order, part by part):
    ``{metadata_relative_path minus .metadata.json}.gi.json`` split on ``/``, compared bytewise."""
    meta = func.coalesce(c.c.type_attrs["metadata_relative_path"].astext, "")
    path = func.regexp_replace(meta, _METADATA_SUFFIX, "") + ".gi.json"
    return func.string_to_array(path.collate("C"), "/")


def _raw_label_person_id(natural_id: Any) -> Any:
    pid = func.btrim(natural_id)
    return or_(
        pid.op("~")(_RAW_LEGACY_ID),
        and_(func.left(pid, 15) == "person:speaker-", pid.op("~")(_RAW_VOICE_TAIL)),
    )


def _spoken_by(
    i: Any, key: Optional[str], speaker_ids: Optional[Sequence[str]], *, viewer: Viewer
) -> Optional[Any]:
    """Whether a shown quote of insight ``i`` names a matching speaker, as explore reads one: its
    canonical's written id unless that id is a raw voice's, its shown name unless blank or a raw
    label. ``key`` is a substring of either; ``speaker_ids`` are exact ids. None when neither."""
    if key is None and speaker_ids is None:
        return None
    k, spk = entities.alias("xk"), entities.alias("xspk")
    speaker_id = case((not_(_raw_label_person_id(k.c.natural_id)), k.c.natural_id))
    shown = func.btrim(_shown_label_of(k))
    name = case((and_(shown != "", not_(raw_speaker_label(shown))), shown))
    matching = []
    if key is not None:
        matching.append(
            or_(
                func.strpos(func.lower(speaker_id), key) > 0,
                func.strpos(func.lower(name), key) > 0,
            )
        )
    if speaker_ids is not None:
        matching.append(speaker_id.in_(_keys(list(speaker_ids), "speaker ids")))
    # Only the entities that speak a quote are matched: the shown name over every entity took
    # most of 3.3 s for a name no one speaks on r38_explore.
    any_ev = evidence.alias("xae")
    speakers = (
        select(spk.c.entity_id)
        .select_from(spk.join(k, served_canonical(spk, k)))
        .where(spk.c.entity_id.in_(select(any_ev.c.speaker_id)), *matching)
    )
    sup, ev = insight_support.alias("xs"), evidence.alias("xe")
    # quote_current, not graph.quote_shown: the quote supports ``i``, which the caller holds to
    # insight_shown, so quote_shown's check that it supports a shown insight is already met.
    # MATERIALIZED: under a small LIMIT the planner otherwise walks the shown insights in order
    # and matches each one's quotes (4.2 s at limit 50 for a name no one speaks on r38_explore).
    spoken = (
        select(sup.c.insight_id)
        .join(ev, ev.c.evidence_id == sup.c.evidence_id)
        .where(ev.c.speaker_id.in_(speakers), quote_current(ev, viewer=viewer))
        .cte("spoken")
        .prefix_with("MATERIALIZED")
    )
    return i.c.insight_id.in_(select(spoken.c.insight_id))


def _on_topic(i: Any, key: str) -> Any:
    """Whether insight ``i`` is ABOUT a topic whose written label contains ``key``, or its text
    does."""
    m, w, t = insight_mentions.alias("xm"), entities.alias("xw"), insights.alias("xt")
    topics = select(w.c.entity_id).where(
        w.c.type == "topic", func.strpos(func.lower(w.c.label), key) > 0
    )
    # One MATERIALIZED set, from the matching topics out and over the texts: an EXISTS per shown
    # insight read every one's mentions (about 2 s for "climate" on r38_explore), and an OR of the
    # two keeps the planner from joining the set once.
    hits = (
        union(
            select(m.c.insight_id).where(m.c.entity_id.in_(topics), m.c.kind == "ABOUT"),
            select(t.c.insight_id).where(func.strpos(func.lower(t.c.text), key) > 0),
        )
        .cte("on_topic")
        .prefix_with("MATERIALIZED")
    )
    return i.c.insight_id.in_(select(hits.c.insight_id))


def explore_insight_keys(
    conn: Connection,
    *,
    topic_substring: Optional[str] = None,
    speaker_substring: Optional[str] = None,
    speaker_ids: Optional[Sequence[str]] = None,
    min_confidence: Optional[float] = None,
    order: str = "confidence",
    limit: int = 50,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """``{"item_id", "insight"}`` (the insight's natural id) of the shown insights
    (``graph.insight_shown``) of the served items with GI (:func:`gi_content_types`) that explore
    finds, best first, at most ``limit`` (1..:data:`EXPLORE_MAX_LIMIT`).

    - ``topic_substring``: in an ABOUT topic's written label or in the insight's text.
    - ``speaker_substring``: in a shown quote speaker's canonical id or shown name, raw labels
      withheld; ``speaker_ids``: that id exactly (an empty list matches nothing). Both given,
      both hold.
    - Each filter is stripped and case-insensitive; blank is no filter.
    - ``min_confidence`` above 0 keeps the insights whose confidence (``grounding_confidence`` of a
      grounded insight) reaches it, so none without one; 0 or none sets no bound.
    - ``order``: ``confidence`` or ``time`` (the item's ``published_at``), descending with nulls
      last, ties in the files' scan order (GI path, then rank, then insight id).

    One statement."""
    _check_limit(limit)
    if order not in EXPLORE_ORDERS:
        raise ValueError(f"order must be one of {EXPLORE_ORDERS}, got {order!r}")
    i, c = insights.alias("i"), content_items.alias("c")
    # The scan position is ranked once per item: the GI path computed per insight row cost about
    # 0.8 s of the sort on r38_explore. dense_rank keeps items with one path tied, as Path order.
    items = (
        select(
            c.c.item_id,
            c.c.published_at,
            func.dense_rank().over(order_by=_gi_path_parts(c)).label("scan_pos"),
        )
        .where(_gi_item(c, gi_content_types(), viewer=viewer))
        .cte("gi_items")
    )
    confidence = case((i.c.grounded.is_(True), i.c.grounding_confidence))
    where = [insight_shown(i, viewer=viewer)]
    topic_key = _filter_key(topic_substring)
    if topic_key is not None:
        where.append(_on_topic(i, topic_key))
    speakers = _spoken_by(i, _filter_key(speaker_substring), speaker_ids, viewer=viewer)
    if speakers is not None:
        where.append(speakers)
    if min_confidence is not None and min_confidence > 0:
        # The column is REAL: compared with the float8 a caller passes, a stored 0.9 (float4's
        # 0.899999976) fell below 0.9. Cast to REAL, the threshold has the column's precision.
        bound = cast(literal(min_confidence), REAL)
        where.append(and_(confidence.is_not(None), confidence >= bound))
    first = confidence if order == "confidence" else items.c.published_at
    statement = (
        select(items.c.item_id, i.c.natural_id.label("insight"))
        .select_from(i.join(items, items.c.item_id == i.c.item_id))
        .where(*where)
        .order_by(first.desc().nulls_last(), items.c.scan_pos, i.c.rank, i.c.insight_id)
        .limit(limit)
    )
    return [dict(row) for row in conn.execute(statement).mappings()]


def topic_insight_leaderboard(
    conn: Connection, content_types: Collection[str], limit: int = 20, *, viewer: Viewer
) -> dict[str, Any]:
    """Explore's UC4 leaderboard over the served items with GI of ``content_types``: ``topics``,
    the first ``limit`` (1..:data:`EXPLORE_MAX_LIMIT`) labels as ``{"label", "insight_count",
    "item_count"}``, by insight count descending, then ``lower(label)``, then label; and
    ``topic_count`` (every label, before the limit), ``insight_count`` (the shown insights,
    ``graph.insight_shown``, each once) and ``item_count`` (the items, with a shown insight or not).

    A label is an ABOUT topic's written label, not blank; an insight ABOUT no topic counts under
    :data:`UNTAGGED`. An insight counts once per label. One statement, none for no types."""
    _check_limit(limit)
    if not content_types:
        return {"topics": [], "topic_count": 0, "insight_count": 0, "item_count": 0}
    c, i = content_items.alias("c"), insights.alias("i")
    m, w = insight_mentions.alias("m"), entities.alias("w")
    items = select(c.c.item_id).where(_gi_item(c, content_types, viewer=viewer)).cte("gi_items")
    shown = (
        select(i.c.insight_id, i.c.item_id)
        .where(i.c.item_id.in_(select(items.c.item_id)), insight_shown(i, viewer=viewer))
        .cte("shown")
    )
    topic = and_(m.c.kind == "ABOUT", w.c.type == "topic", w.c.label != "")
    labelled = (
        select(shown.c.insight_id, shown.c.item_id, w.c.label)
        .select_from(
            shown.join(m, m.c.insight_id == shown.c.insight_id).join(
                w, w.c.entity_id == m.c.entity_id
            )
        )
        .where(topic)
    )
    m2, w2 = insight_mentions.alias("m2"), entities.alias("w2")
    tagged = (
        select(m2.c.insight_id)
        .join(w2, w2.c.entity_id == m2.c.entity_id)
        .where(
            m2.c.insight_id == shown.c.insight_id,
            m2.c.kind == "ABOUT",
            w2.c.type == "topic",
            w2.c.label != "",
        )
    )
    untagged = select(shown.c.insight_id, shown.c.item_id, literal(UNTAGGED).label("label")).where(
        ~tagged.exists()
    )
    pairs = union_all(labelled, untagged).subquery("pairs")
    per_label = (
        select(
            pairs.c.label,
            func.count(distinct(pairs.c.insight_id)).label("insight_count"),
            func.count(distinct(pairs.c.item_id)).label("item_count"),
        )
        .group_by(pairs.c.label)
        .subquery("per_label")
    )
    ranked = (
        select(
            per_label.c.label,
            per_label.c.insight_count,
            per_label.c.item_count,
            func.count().over().label("topic_count"),
        )
        .order_by(
            per_label.c.insight_count.desc(),
            func.lower(per_label.c.label).collate("C"),
            per_label.c.label.collate("C"),
        )
        .limit(limit)
        .lateral("ranked")
    )
    totals = select(
        select(func.count()).select_from(shown).scalar_subquery().label("all_insights"),
        select(func.count()).select_from(items).scalar_subquery().label("all_items"),
    ).subquery("totals")
    statement = select(
        totals.c.all_insights,
        totals.c.all_items,
        ranked.c.label,
        ranked.c.insight_count,
        ranked.c.item_count,
        ranked.c.topic_count,
    ).select_from(totals.outerjoin(ranked, true()))
    rows = list(conn.execute(statement).mappings())
    topics = [
        {"label": r["label"], "insight_count": r["insight_count"], "item_count": r["item_count"]}
        for r in rows
        if r["label"] is not None
    ]
    return {
        "topics": topics,
        "topic_count": int(rows[0]["topic_count"] or 0) if topics else 0,
        "insight_count": int(rows[0]["all_insights"]),
        "item_count": int(rows[0]["all_items"]),
    }


def served_gi_count(conn: Connection, content_types: Collection[str], *, viewer: Viewer) -> int:
    """How many served items of ``content_types`` have GI: explore's ``episodes_searched`` and the
    UC4 question gate (``> 0``). One statement, none for no types."""
    if not content_types:
        return 0
    c = content_items.alias("c")
    statement = select(func.count()).select_from(c).where(_gi_item(c, content_types, viewer=viewer))
    return int(conn.execute(statement).scalar_one())


def pending_registry_seed(conn: Connection) -> Optional[str]:
    """The oldest pending storyline registry seed's id (``cluster_registry_seeds``), by
    ``written_at`` then ``seed_id`` as ``cluster_seeds.pending_seed`` takes it, or None. One
    statement."""
    seeds = cluster_registry_seeds.c
    statement = (
        select(seeds.seed_id).where(*_PENDING).order_by(seeds.written_at, seeds.seed_id).limit(1)
    )
    return conn.execute(statement).scalar_one_or_none()
