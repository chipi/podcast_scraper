"""The projections job (CRFC-005 §5, tracker r-projections): what is computed once per batch.

One build after a batch of writes (the nightly, a migration, the cut-over), in one transaction
under the leases ``corpus`` shared and ``build:projections`` exclusive (w-leases), with
``work_mem`` raised for that transaction only (§5: run 3 measured the builds at 64 MB). The
build is published in the same transaction, so a read during a rebuild sees the previous build.
Its id is the graph's ``graph_build_id``: preset caches, ETags and a client's stale mark key on
it (§4), not on ``corpus_revision``, which moves hundreds of times a night.

Every projection counts what the graph serves (``db.graph``): shown items (``graph._served``),
and insights that ``graph.insight_shown`` serves: visible, not routed ``drop``, grounded, with a
current supporting quote, current and on a shown item. Entities count under
their canonical id, every member's rows included (§3.3).

The counts, weeks, reach, rankings, relations and speakers are over public items: the build reads
as ``Viewer.PUBLIC``, so a show in review adds to no count and reaches no group (RFC-138 §4: an
aggregate is one answer for everyone). A review show's own page may therefore show public-only
counts (accepted by the database reviewer, 2026-12-10).

- :data:`~podcast_scraper.db.schema.entity_item_counts`: per canonical entity, its distinct
  items and insights.
- :data:`~podcast_scraper.db.schema.entity_weeks`: the same per UTC ISO week (its Monday), for
  trending and timelines; an item with no publish time has no week.
- :data:`~podcast_scraper.db.schema.cluster_reach`: per group of the published cluster build,
  the distinct items its members reach (AP-34). A theme or storyline reaches its member topics'
  items, an insight cluster its insights' items, a super-theme (no member rows of its own) its
  child storylines' members' items.
- :data:`~podcast_scraper.db.schema.person_rankings` (``GET /api/corpus/persons/top``, the MCP
  ``top_people``; Common's ``_rank_all_persons`` on files): per canonical person, the distinct
  insights a quote the person spoke supports (Insight SUPPORTED_BY Quote SPOKEN_BY Person), the
  items they are on, and the rank (insights descending, then the canonical natural id). A speaker
  whose canonical entity is an unresolved diarization voice (``entities.placeholder``, set at insert
  by ``graph_id_utils.is_unresolved_speaker_placeholder``: the question "is this a corpus-identified
  person?", shared with ``topic_speakers``) never counts; a person with no such insight has no row.
  Top topics: the person's three topics by how many of their quoted insights are ABOUT each (an
  explicit count, not a confidence sum: ``insight_mentions.confidence`` has no source, ingestion
  2026-11-30), ties by natural id; ABOUT is the stored edge (the insight's episode carries the KG
  topic), so this is not the file code's confidence-weighted rule. No ``total_persons``. The file
  code counts SPOKEN_BY only, while ``evidence.speaker_id`` also holds an ATTRIBUTED_TO target
  for a quote with no SPOKEN_BY; snapshot-prod-20261127 has no ATTRIBUTED_TO edge in any of its
  4,125 episodes' GI, so the two agree there. Should one appear, ``evidence`` needs the edge it
  came from.
- :data:`~podcast_scraper.db.schema.topic_relations`, kind ``shares_insight``
  (``GET /relational/related-topics``, the MCP ``related_topics``; ``relational_queries.
  related_topics`` on files): per ordered pair of canonical topics, the distinct current insights
  on shown items ABOUT both, in both directions; each topic keeps its :data:`RELATED_PER_TOPIC`
  strongest, by weight and then the other topic's natural id, as the route ranks them. Each
  direction is cut by its own topic's list, so ``(a, b)`` can be stored without ``(b, a)``: read
  one topic's related topics by ``topic_a``, never the table as symmetric. Not shown-item
  co-occurrence: ``topic_cooccurrence_corpus``'s ``entity_pairs`` give that.
- :data:`~podcast_scraper.db.schema.topic_speakers` (one topic's perspectives, unscoped;
  ``cil_queries.topics_perspectives`` on files): per canonical topic and canonical speaker, the
  distinct current insights on shown items ABOUT the topic that the speaker is attributed, and
  their items, ranked by insights and then the speaker's natural id. An insight's speaker is its
  first supporting quote's (the lowest ``insight_support.ord``), as the file code takes the first
  SUPPORTED_BY edge; a first quote with no speaker attributes it to no one. A canonical speaker
  that is an unresolved voice (``entities.placeholder``) has no row, the same test
  ``person_rankings`` applies. What it cannot serve stays per request: ``scope=mine``,
  the insight-type filter, and a grouping's
  union of topics.

The published build and the one before it are kept, so undo can publish the previous one; older
builds are deleted with their rows.
"""

from __future__ import annotations

import collections
import logging
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Collection, Optional

from sqlalchemy import (
    and_,
    BigInteger,
    cast,
    Date,
    delete,
    distinct,
    func,
    insert,
    literal,
    select,
    union_all,
    update,
)
from sqlalchemy.dialects.postgresql import (
    aggregate_order_by,
    ARRAY,
    insert as pg_insert,
)
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.content_types import PODCAST_ONLY
from podcast_scraper.db import analyze, leases
from podcast_scraper.db.graph import _served, _shown, first_speaker, insight_shown
from podcast_scraper.db.schema import (
    cluster_builds,
    cluster_members,
    cluster_reach,
    clusters,
    content_items,
    corpus_revision,
    entities,
    entity_item_counts,
    entity_type_counts,
    entity_weeks,
    identity_builds,
    insight_mentions,
    insights,
    item_entities,
    item_nodes,
    person_rankings,
    projection_builds,
    topic_relations,
    topic_speakers,
)
from podcast_scraper.db.viewer import Viewer

logger = logging.getLogger(__name__)

#: How each :func:`after_batch` ended, since the process started.
OUTCOMES: collections.Counter[str] = collections.Counter()

#: The lease resource of this job (w-leases: a corpus-wide build takes ``corpus`` shared, then
#: its ``build:<kind>`` exclusive).
RESOURCE = leases.build_resource("projections")
#: §5: run 3 measured the builds with 64 MB, not the plane's 16 MB.
WORK_MEM = "64MB"
#: Builds kept: the published one and the one before it.
KEEP = 2
#: The tables a build writes, analyzed before it publishes: autoanalyze has not seen a new
#: ``build_id``'s rows when a reader first queries them, and the planner then estimates one row
#: (0070's verify spent 15 minutes on that plan on prod, 0.13 s with statistics).
BUILT_TABLES = (
    "entity_item_counts",
    "entity_type_counts",
    "entity_weeks",
    "cluster_reach",
    "person_rankings",
    "topic_relations",
    "topic_speakers",
)
#: The related topics kept per topic: the related-topics route's ``k`` maximum.
RELATED_PER_TOPIC = 200
#: ``topic_relations.kind`` for two topics ABOUT the same insight.
SHARES_INSIGHT = "shares_insight"
#: A topic on at least this share of the served items that have a KG is an umbrella (#1669,
#: ``app_umbrellas``; D4.2): it says nothing about any one item, show or week.
UMBRELLA_SHARE = 0.9
#: Below this many such items a share says too little: in a 5-item corpus a topic on all 5 is what
#: the corpus is about.
UMBRELLA_MIN_ITEMS = 20
#: A ranked person's topics kept (persons/top's ``top_topics``; the file code's ``most_common(3)``).
TOP_TOPICS = 3


@dataclass(frozen=True)
class Build:
    """A published projections build and what it wrote; ``unchanged`` when no build was needed,
    the published one already built from the same inputs, and nothing was written."""

    build_id: int
    stats: dict[str, int]
    unchanged: bool = False


def graph_build_id(conn: Connection) -> Optional[int]:
    """The published projections build: the key the graph's caches and ETags carry."""
    found: Optional[int] = conn.execute(
        select(projection_builds.c.build_id).where(projection_builds.c.state == "published")
    ).scalar_one_or_none()
    return found


def _written(conn: Connection, statement: Any) -> int:
    """Run an ``INSERT ... SELECT`` and count its rows in the same statement (the driver reports
    no rowcount for it): ``WITH w AS (INSERT ... RETURNING 1) SELECT count(*) FROM w``."""
    w = statement.returning(literal(1)).cte("w")
    return int(conn.execute(select(func.count()).select_from(w)).scalar_one())


def _week(at: Any) -> Any:
    return cast(func.date_trunc("week", func.timezone("UTC", at)), Date)


def _reached(*, by_week: bool, viewer: Viewer, by_type: bool = False) -> Any:
    """``(canonical entity[, week][, content_type], items, insights)``: the distinct shown items an
    entity is on and the distinct visible current insights that mention it, under the entity's
    canonical id; with ``by_week``, per week of the item's publication (a null week left out); with
    ``by_type``, per ``content_items.content_type`` of the item (an insight under its item's type),
    so the per-type counts sum to the totals (RFC-139 §1).

    Each side is counted on its own and the two are joined after. Counting both distinct columns
    over the union of the two sides sorted every reached row on all its columns: on prod's corpus
    of 2026-12-11, entity_weeks' select (1,869,889 reached rows) took 3.6-3.9 s serially, 2.0-2.2 s
    this way (batch 3 item 42)."""
    e = entities.alias("e")
    ie = item_entities.alias("ie")
    m = insight_mentions.alias("m")
    i = insights.alias("i")
    c = content_items.alias("c")
    ic = content_items.alias("ic")

    def counted(
        entity: Any, counted_id: Any, at: Any, kind: Any, name: str, source: Any, shown: Any
    ) -> Any:
        keys = [entity.label("entity_id")]
        if by_week:
            keys.append(_week(at).label("week"))
        if by_type:
            keys.append(kind.label("content_type"))
        found = select(*keys, counted_id.label("counted")).select_from(source).where(shown)
        if by_week:
            found = found.where(_week(at).is_not(None))
        f = found.subquery(name + "_found")
        group = [f.c[k.key] for k in keys]
        return (
            select(*group, func.count(distinct(f.c.counted)).label("n"))
            .group_by(*group)
            .subquery(name)
        )

    item_side = ie.join(e, e.c.entity_id == ie.c.entity_id)
    if by_type:
        item_side = item_side.join(ic, ic.c.item_id == ie.c.item_id)
    on_items = counted(
        e.c.canonical_id,
        ie.c.item_id,
        ie.c.published_at,
        ic.c.content_type,
        "on_items",
        item_side,
        _shown(ie.c.item_id, viewer),
    )
    in_insights = counted(
        e.c.canonical_id,
        m.c.insight_id,
        c.c.published_at,
        c.c.content_type,
        "in_insights",
        m.join(e, e.c.entity_id == m.c.entity_id)
        .join(i, i.c.insight_id == m.c.insight_id)
        .join(c, c.c.item_id == i.c.item_id),
        insight_shown(i, viewer=viewer),
    )
    dims = ["entity_id"] + (["week"] if by_week else []) + (["content_type"] if by_type else [])
    on = and_(*(on_items.c[d] == in_insights.c[d] for d in dims))
    keys = [func.coalesce(on_items.c[d], in_insights.c[d]).label(d) for d in dims]
    return (
        select(
            *keys,
            func.coalesce(on_items.c.n, 0).label("items"),
            func.coalesce(in_insights.c.n, 0).label("insights"),
        )
        .select_from(on_items.join(in_insights, on, full=True))
        .subquery("r")
    )


def umbrella_rule(
    conn: Connection, content_types: Collection[str] = PODCAST_ONLY, *, viewer: Viewer
) -> set[int]:
    """The canonical entity ids of the topics that are umbrellas (D4.2): on at least
    :data:`UMBRELLA_SHARE` of the shown items of ``content_types`` (the catalog's, podcast
    episodes) that have a KG, and none below :data:`UMBRELLA_MIN_ITEMS` such items. A topic counts
    under its canonical id, an item once however many written ids of it the item carries. Counted
    over ``item_nodes`` (the KG's nodes), not ``entity_item_counts``, whose ``items`` also holds
    the bridge's items with no KG and so cannot be divided by the KG items. The one rule: the build
    stores it (``entity_item_counts.umbrella``) and ``intents.umbrella`` reads that. Two statements.
    """
    types = sorted(set(content_types))
    if not types:
        return set()
    with_kg = and_(
        _served(content_items, viewer),
        content_items.c.has_kg.is_(True),
        content_items.c.content_type.in_(types),
    )
    total = conn.execute(
        select(func.count()).select_from(content_items).where(with_kg)
    ).scalar_one()
    if total < UMBRELLA_MIN_ITEMS:
        return set()
    # ``n >= share * total`` for whole ``n`` is ``n >= ceil(share * total)``, the file rule's float.
    needed = math.ceil(UMBRELLA_SHARE * total)
    member = entities.alias("member")
    statement = (
        select(member.c.canonical_id)
        .select_from(
            item_nodes.join(content_items, content_items.c.item_id == item_nodes.c.item_id).join(
                member, member.c.entity_id == item_nodes.c.entity_id
            )
        )
        .where(with_kg, member.c.type == "topic")
        .group_by(member.c.canonical_id)
        .having(func.count(distinct(item_nodes.c.item_id)) >= needed)
    )
    return {int(entity_id) for (entity_id,) in conn.execute(statement).all()}


def _write_counts(conn: Connection, build_id: int, *, viewer: Viewer) -> int:
    r = _reached(by_week=False, viewer=viewer)
    statement = insert(entity_item_counts).from_select(
        ["build_id", "entity_id", "items", "insights"],
        select(literal(build_id, BigInteger), r.c.entity_id, r.c["items"], r.c.insights),
    )
    written = _written(conn, statement)
    umbrellas = umbrella_rule(conn, viewer=viewer)
    if umbrellas:
        # A topic on nine tenths of the KG items has edges to them, so it has its counts row; one
        # that somehow has none gets one with no items, so the build still says it is an umbrella.
        upsert = pg_insert(entity_item_counts)
        conn.execute(
            upsert.values(
                [
                    {"build_id": build_id, "entity_id": entity_id, "items": 0, "insights": 0}
                    | {"umbrella": True}
                    for entity_id in sorted(umbrellas)
                ]
            ).on_conflict_do_update(
                index_elements=["build_id", "entity_id"], set_={"umbrella": True}
            )
        )
    return written


def type_counts(viewer: Viewer) -> Any:
    """``(entity_id, content_type, items, insights)``: :func:`_reached`'s counts split by the item's
    content type, so per entity the types sum to its ``entity_item_counts`` row (an umbrella with
    no items has none). The build writes it and corpus change 0070 fills a published build with it:
    one definition."""
    r = _reached(by_week=False, by_type=True, viewer=viewer)
    return select(r.c.entity_id, r.c.content_type, r.c["items"], r.c.insights)


def _write_type_counts(conn: Connection, build_id: int, *, viewer: Viewer) -> int:
    counted = type_counts(viewer).subquery("t")
    statement = insert(entity_type_counts).from_select(
        ["build_id", "entity_id", "content_type", "items", "insights"],
        select(
            literal(build_id, BigInteger),
            counted.c.entity_id,
            counted.c.content_type,
            counted.c["items"],
            counted.c.insights,
        ),
    )
    return _written(conn, statement)


def _write_weeks(conn: Connection, build_id: int, *, viewer: Viewer) -> int:
    r = _reached(by_week=True, viewer=viewer)
    k = entities.alias("k")
    statement = insert(entity_weeks).from_select(
        ["build_id", "kind", "entity_id", "week", "items", "insights"],
        select(
            literal(build_id, BigInteger),
            k.c.type,
            r.c.entity_id,
            r.c.week,
            r.c["items"],
            r.c.insights,
        ).select_from(r.join(k, k.c.entity_id == r.c.entity_id)),
    )
    return _written(conn, statement)


def _cluster_items(cluster_build_id: int, *, viewer: Viewer) -> Any:
    """``(cluster, item)``: each shown item a group of this cluster build reaches."""
    g = clusters.alias("g")
    cm = cluster_members.alias("cm")
    e = entities.alias("e")
    em = entities.alias("em")
    ie = item_entities.alias("ie")
    i = insights.alias("i")
    child = clusters.alias("child")

    topics = (
        select(g.c.cluster_id.label("cluster_id"), ie.c.item_id.label("item_id"))
        .select_from(
            g.join(cm, and_(cm.c.build_id == g.c.build_id, cm.c.cluster_id == g.c.cluster_id))
            .join(e, e.c.entity_id == cm.c.entity_id)
            .join(em, em.c.canonical_id == e.c.canonical_id)
            .join(ie, ie.c.entity_id == em.c.entity_id)
        )
        .where(g.c.build_id == cluster_build_id, _shown(ie.c.item_id, viewer))
    )
    of_insights = (
        select(g.c.cluster_id.label("cluster_id"), i.c.item_id.label("item_id"))
        .select_from(
            g.join(cm, and_(cm.c.build_id == g.c.build_id, cm.c.cluster_id == g.c.cluster_id)).join(
                i, i.c.insight_id == cm.c.insight_id
            )
        )
        .where(g.c.build_id == cluster_build_id, insight_shown(i, viewer=viewer))
    )
    super_themes = (
        select(g.c.cluster_id.label("cluster_id"), ie.c.item_id.label("item_id"))
        .select_from(
            g.join(
                child,
                and_(child.c.build_id == g.c.build_id, child.c.parent_id == g.c.cluster_id),
            )
            .join(
                cm, and_(cm.c.build_id == child.c.build_id, cm.c.cluster_id == child.c.cluster_id)
            )
            .join(e, e.c.entity_id == cm.c.entity_id)
            .join(em, em.c.canonical_id == e.c.canonical_id)
            .join(ie, ie.c.entity_id == em.c.entity_id)
        )
        .where(
            g.c.build_id == cluster_build_id,
            g.c.kind == "super_theme",
            _shown(ie.c.item_id, viewer),
        )
    )
    return union_all(topics, of_insights, super_themes).subquery("ci")


def _write_reach(
    conn: Connection, build_id: int, cluster_build_id: Optional[int], *, viewer: Viewer
) -> int:
    if cluster_build_id is None:
        return 0
    ci = _cluster_items(cluster_build_id, viewer=viewer)
    reached = (
        select(ci.c.cluster_id, func.count(distinct(ci.c.item_id)).label("reach"))
        .group_by(ci.c.cluster_id)
        .subquery("reached")
    )
    # Every group of the build gets a row, 0 when its members reach no shown item, so a reader
    # tells a group that reaches nothing from one this build did not compute.
    statement = insert(cluster_reach).from_select(
        ["build_id", "cluster_build_id", "cluster_id", "reach"],
        select(
            literal(build_id, BigInteger),
            literal(cluster_build_id, BigInteger),
            clusters.c.cluster_id,
            func.coalesce(reached.c.reach, 0),
        )
        .select_from(clusters.outerjoin(reached, reached.c.cluster_id == clusters.c.cluster_id))
        .where(clusters.c.build_id == cluster_build_id),
    )
    return _written(conn, statement)


def _write_person_rankings(conn: Connection, build_id: int, *, viewer: Viewer) -> int:
    """persons/top on rows: per canonical person, the insights their quotes support (each once),
    the items those insights are in, the rank by insight count then natural id, and
    ``top_topic_ids``. That is the person's three topics by the number of their quoted insights
    ABOUT each (an insight once per canonical topic, however many of its ids it names), ties by
    topic natural id. The file code weighs each ABOUT edge by its confidence; that column has no
    source (ingestion, 2026-11-30: 77 of 1.74M edges carry one) and the weight is a count.
    Topics are the GI and KG ids' canonical, where the file keeps GI's own."""
    k = entities.alias("pk")
    i = insights.alias("i")
    quoted = (
        select(
            k.c.entity_id.label("person_id"),
            k.c.natural_id.label("natural_id"),
            i.c.insight_id.label("insight_id"),
            i.c.item_id.label("item_id"),
        )
        .select_from(i.join(k, k.c.entity_id == first_speaker(i)))
        .where(~k.c.placeholder, insight_shown(i, viewer=viewer))
        .cte("quoted")
    )
    insight_count = func.count(quoted.c.insight_id)
    ranked = (
        select(
            quoted.c.person_id.label("entity_id"),
            func.count(distinct(quoted.c.item_id)).label("items"),
            insight_count.label("insights"),
            func.row_number()
            .over(order_by=(insight_count.desc(), quoted.c.natural_id.asc()))
            .label("rank"),
        )
        .group_by(quoted.c.person_id, quoted.c.natural_id)
        .subquery("ranked")
    )
    m = insight_mentions.alias("tm")
    te, tk = entities.alias("te"), entities.alias("tk")
    weight = func.count(distinct(quoted.c.insight_id))
    scored = (
        select(
            quoted.c.person_id.label("person_id"),
            tk.c.entity_id.label("topic_id"),
            func.row_number()
            .over(
                partition_by=quoted.c.person_id,
                order_by=(weight.desc(), tk.c.natural_id.asc()),
            )
            .label("n"),
        )
        .select_from(
            quoted.join(m, and_(m.c.insight_id == quoted.c.insight_id, m.c.kind == "ABOUT"))
            .join(te, te.c.entity_id == m.c.entity_id)
            .join(tk, tk.c.entity_id == te.c.canonical_id)
        )
        .where(te.c.type == "topic")
        .group_by(quoted.c.person_id, tk.c.entity_id, tk.c.natural_id)
        .subquery("scored")
    )
    tops = (
        select(
            scored.c.person_id,
            func.array_agg(aggregate_order_by(scored.c.topic_id, scored.c.n)).label("topic_ids"),
        )
        .where(scored.c.n <= TOP_TOPICS)
        .group_by(scored.c.person_id)
        .subquery("tops")
    )
    statement = insert(person_rankings).from_select(
        ["build_id", "entity_id", "items", "insights", "rank", "top_topic_ids"],
        select(
            literal(build_id, BigInteger),
            ranked.c.entity_id,
            ranked.c["items"],
            ranked.c.insights,
            ranked.c.rank,
            func.coalesce(tops.c.topic_ids, literal([], ARRAY(BigInteger))),
        ).select_from(ranked.outerjoin(tops, tops.c.person_id == ranked.c.entity_id)),
    )
    return _written(conn, statement)


def _write_topic_relations(conn: Connection, build_id: int, *, viewer: Viewer) -> int:
    e = entities.alias("te")
    m = insight_mentions.alias("tm")
    i = insights.alias("ti")
    about = (
        select(e.c.canonical_id.label("topic_id"), m.c.insight_id.label("insight_id"))
        .distinct()
        .select_from(
            m.join(e, e.c.entity_id == m.c.entity_id).join(i, i.c.insight_id == m.c.insight_id)
        )
        .where(m.c.kind == "ABOUT", e.c.type == "topic", insight_shown(i, viewer=viewer))
        .cte("about")
    )
    x, y = about.alias("x"), about.alias("y")
    # The pairs are counted before the other topic's natural id is joined for the tiebreak:
    # grouped with it, the join and a sort ran over every (insight, topic, topic) row, 15,065,694
    # on prod's corpus of 2026-12-11, to make 340,036 pairs (batch 3 item 41; prod 66-67 s).
    # ``about`` is distinct by (topic, insight), so a pair's row count is its distinct insights.
    pairs = (
        select(
            x.c.topic_id.label("topic_a"),
            y.c.topic_id.label("topic_b"),
            func.count().label("weight"),
        )
        .select_from(
            x.join(y, and_(y.c.insight_id == x.c.insight_id, y.c.topic_id != x.c.topic_id))
        )
        .group_by(x.c.topic_id, y.c.topic_id)
        .subquery("pairs")
    )
    other = entities.alias("tb")
    ranked = (
        select(
            pairs.c.topic_a,
            pairs.c.topic_b,
            pairs.c.weight,
            func.row_number()
            .over(
                partition_by=pairs.c.topic_a,
                order_by=(pairs.c.weight.desc(), other.c.natural_id.asc()),
            )
            .label("n"),
        )
        .select_from(pairs.join(other, other.c.entity_id == pairs.c.topic_b))
        .subquery("ranked")
    )
    statement = insert(topic_relations).from_select(
        ["build_id", "topic_a", "topic_b", "kind", "weight"],
        select(
            literal(build_id, BigInteger),
            ranked.c.topic_a,
            ranked.c.topic_b,
            literal(SHARES_INSIGHT),
            ranked.c.weight,
        ).where(ranked.c.n <= RELATED_PER_TOPIC),
    )
    return _written(conn, statement)


def _write_topic_speakers(conn: Connection, build_id: int, *, viewer: Viewer) -> int:
    e = entities.alias("ae")
    m = insight_mentions.alias("am")
    i = insights.alias("ai")
    about = (
        select(
            e.c.canonical_id.label("topic_id"),
            m.c.insight_id.label("insight_id"),
            i.c.item_id.label("item_id"),
            first_speaker(i).label("person_id"),
        )
        .distinct()
        .select_from(
            m.join(e, e.c.entity_id == m.c.entity_id).join(i, i.c.insight_id == m.c.insight_id)
        )
        .where(m.c.kind == "ABOUT", e.c.type == "topic", insight_shown(i, viewer=viewer))
        .subquery("about")
    )
    k = entities.alias("sk")
    insight_count = func.count(distinct(about.c.insight_id))
    ranked = (
        select(
            about.c.topic_id.label("topic_id"),
            k.c.entity_id.label("person_id"),
            func.count(distinct(about.c.item_id)).label("items"),
            insight_count.label("insights"),
            func.row_number()
            .over(partition_by=about.c.topic_id, order_by=(insight_count.desc(), k.c.natural_id))
            .label("rank"),
        )
        .select_from(about.join(k, k.c.entity_id == about.c.person_id))
        .where(~k.c.placeholder)
        .group_by(about.c.topic_id, k.c.entity_id, k.c.natural_id)
        .subquery("ranked")
    )
    statement = insert(topic_speakers).from_select(
        ["build_id", "topic_id", "person_id", "items", "insights", "rank"],
        select(
            literal(build_id, BigInteger),
            ranked.c.topic_id,
            ranked.c.person_id,
            ranked.c["items"],
            ranked.c.insights,
            ranked.c.rank,
        ),
    )
    return _written(conn, statement)


def _published(conn: Connection, table: Any) -> Optional[int]:
    found: Optional[int] = conn.execute(
        select(table.c.build_id).where(table.c.state == "published")
    ).scalar_one_or_none()
    return found


def inputs_now(conn: Connection) -> dict[str, Any]:
    """The inputs a build made now would record: the published identity and cluster builds and
    the corpus revision, which every write of served content bumps. A published build whose
    ``inputs`` equal these is current."""
    return {
        "identity_build_id": _published(conn, identity_builds),
        "cluster_build_id": _published(conn, cluster_builds),
        "corpus_revision": conn.execute(select(corpus_revision.c.revision)).scalar(),
    }


def _publish(conn: Connection, build_id: int, now: datetime) -> list[int]:
    """Publish ``build_id``, retire the previous published build, delete every build but these
    two; the build ids deleted."""
    conn.execute(
        update(projection_builds)
        .where(projection_builds.c.state == "published")
        .values(state="retired")
    )
    conn.execute(
        update(projection_builds)
        .where(projection_builds.c.build_id == build_id)
        .values(state="published", published_at=now)
    )
    kept = (
        select(projection_builds.c.build_id)
        .order_by(projection_builds.c.build_id.desc())
        .limit(KEEP)
        .subquery("kept")
    )
    gone = conn.execute(
        delete(projection_builds)
        .where(projection_builds.c.build_id.not_in(select(kept.c.build_id)))
        .returning(projection_builds.c.build_id)
    )
    return sorted(int(row[0]) for row in gone)


def build_in(
    conn: Connection, *, now: Optional[datetime] = None, unless_unchanged: bool = False
) -> Build:
    """Build and publish one projections build in the caller's transaction. With
    ``unless_unchanged``, when the published build was built from the same inputs (the published
    identity and cluster builds and the corpus revision, which every write of served content bumps)
    nothing is built and that build is returned, ``unchanged``."""
    at = now or datetime.now(timezone.utc)
    conn.execute(select(func.set_config("work_mem", WORK_MEM, True)))
    inputs = inputs_now(conn)
    clusters_of = inputs["cluster_build_id"]
    if unless_unchanged:
        published = conn.execute(
            select(projection_builds.c.build_id, projection_builds.c.inputs).where(
                projection_builds.c.state == "published"
            )
        ).first()
        if published is not None and published.inputs == inputs:
            return Build(build_id=int(published.build_id), stats={}, unchanged=True)
    # Before anything is written: ANALYZE only warns and skips a table the role may not analyze.
    analyze.require_maintain(conn, BUILT_TABLES)
    build_id = int(
        conn.execute(
            insert(projection_builds)
            .values(inputs=inputs, state="built", built_at=at)
            .returning(projection_builds.c.build_id)
        ).scalar_one()
    )
    stats = {
        "entity_item_counts": _write_counts(conn, build_id, viewer=Viewer.PUBLIC),
        "entity_type_counts": _write_type_counts(conn, build_id, viewer=Viewer.PUBLIC),
        "entity_weeks": _write_weeks(conn, build_id, viewer=Viewer.PUBLIC),
        "cluster_reach": _write_reach(conn, build_id, clusters_of, viewer=Viewer.PUBLIC),
        "person_rankings": _write_person_rankings(conn, build_id, viewer=Viewer.PUBLIC),
        "topic_relations": _write_topic_relations(conn, build_id, viewer=Viewer.PUBLIC),
        "topic_speakers": _write_topic_speakers(conn, build_id, viewer=Viewer.PUBLIC),
    }
    # In this transaction (ANALYZE counts its own inserted rows), so the statistics commit with
    # the build and no reader sees the published build without them.
    stats["analyzed"] = analyze.analyze(conn, BUILT_TABLES)
    stats["builds_deleted"] = len(_publish(conn, build_id, at))
    conn.execute(
        update(projection_builds)
        .where(projection_builds.c.build_id == build_id)
        .values(stats=stats)
    )
    return Build(build_id=build_id, stats=stats)


def build(
    engine: Engine, *, now: Optional[datetime] = None, unless_unchanged: bool = False
) -> Build:
    """Take the leases, build and publish one projections build, release the leases. Raises
    :class:`~podcast_scraper.db.leases.LeaseRefused` when another build or a corpus-exclusive
    job holds them: a refused build is not deferred, the next batch builds again."""
    holder = f"projections:{uuid.uuid4().hex[:12]}"
    taken = leases.acquire(
        engine,
        [
            leases.LeaseRequest(leases.CORPUS, leases.SHARED),
            leases.LeaseRequest(RESOURCE, leases.EXCLUSIVE),
        ],
        holder,
    )
    try:
        with engine.begin() as conn:
            leases.heartbeat(conn, holder, taken)
            return build_in(conn, now=now, unless_unchanged=unless_unchanged)
    finally:
        leases.release(engine, holder)


def after_batch() -> str:
    """The job's call after a batch (``stage_hooks.corpus_indexed``, after every hook): build and
    publish on the pipeline's engine; returns and counts the outcome. ``not_configured`` without a
    pipeline database URL; ``lease_refused`` when another build holds the lease (the next batch
    builds again); ``unchanged`` when the published build has this build's inputs (another caller
    built them; nothing is written); ``failed`` is logged. Never raises unless
    ``PODCAST_CORPUS_WRITE_STRICT`` is set, as the row writer (``corpus_writer``)."""
    from podcast_scraper.db import corpus_writer
    from podcast_scraper.db.settings import pipeline_is_configured

    if not pipeline_is_configured():
        outcome = "not_configured"
    else:
        from podcast_scraper.db.engines import pipeline_rw_engine

        try:
            built = build(pipeline_rw_engine(), unless_unchanged=True)
            if built.unchanged:
                logger.info("projections: inputs unchanged, build %s stays", built.build_id)
                outcome = "unchanged"
            else:
                logger.info("projections: build %s published %s", built.build_id, built.stats)
                outcome = "published"
        except leases.LeaseRefused:
            outcome = "lease_refused"
        except Exception as exc:  # noqa: BLE001 - a failed build keeps the published one
            logger.warning("projections: build failed: %s", exc)
            OUTCOMES["failed"] += 1
            if corpus_writer._strict():
                raise corpus_writer.SyncFailed(f"projections build failed: {exc}") from exc
            return "failed"
    OUTCOMES[outcome] += 1
    return outcome


__all__ = [
    "after_batch",
    "Build",
    "build",
    "build_in",
    "graph_build_id",
    "KEEP",
    "OUTCOMES",
    "RELATED_PER_TOPIC",
    "RESOURCE",
    "SHARES_INSIGHT",
    "WORK_MEM",
]
