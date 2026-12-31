"""Named query intents over the corpus rows: the only way a route reads them (DECISIONS rule 9).

Each intent is one fixed statement with array parameters; no client text reaches SQL, and the
number of statements an intent runs is fixed by its arguments, asserted by
``tests/unit/podcast_scraper/db/test_db_intents.py``. This module holds the item intents the
Player's routes need first (CRFC-005 §2; e06-analysis reads-player-and-studio AP-01, AP-02, AP-03,
AP-04, AP-23):

- items by key: slug, natural id, ``(raw feed id, external item id)``; every item whatever its
  ``served``, which each row carries, since a listener's saved item may no longer be served;
- transcript search hits by their index id: the chunk's item, range, text, times and speakers
  (``search_chunks`` over ``segments``, r-search), and quote hits by theirs, the shown ones only;
- the visibility rule every reader of an insight or a quote applies, :func:`insight_shown` and
  :func:`quote_shown` (defined in ``db.graph``, exported here for Common: plan row 22);
- served items newest first, of some sources or of one content type, with a keyset cursor
  ``(published_at, item_id)``: dated items first, then undated ones, item id descending within a
  time;
- entities (r-intents, for the Player's GI and KG reads): entity rows by written id, the entities
  an item carries, an entity's or a person's newest items over every member of its canonical
  (CRFC-005 §3.3), and an item's current insights with their quotes and speakers;
- the Player's transcript reads (nf-r-player): the segments of an item's served transcript of
  one variant, an item's sidecars by kind, and the corpus revision as the cache token;
- enrichment outputs of each enricher's published build: the corpus output, an item's, an
  entity's (``person_web``, ``org_web``, ``temporal_velocity``), the entity pairs touching some
  entities (``guest_coappearance``, ``topic_cooccurrence_corpus``), and a
  corpus list's rows naming some entities (``topic_consensus``), which ``/corpus/entity-signals``
  reads;
- the CIL reads (plan row 19): a topic's insights by speaker (:func:`topic_insights`), its weekly
  sentiment arc (:func:`topic_arc`), a person's brief (:func:`person_brief`), the episodes that
  name an entity (:func:`entity_episodes`) and an item's identity partition by source
  (:func:`item_identity_partition`);
- the published cluster build (player's storyline and theme reads): the clusters of one kind, the
  clusters some topics belong to, and the build's id changes;
- canonical insights (plan row 27, CRFC-007 §3.4): an insight's canonical and how many other
  served episodes say it (:func:`canonical_of`), a canonical's members (:func:`canonical_members`)
  and the current ids a retired one became (:func:`canonical_successors`).

Results are plain dicts keyed by column name. No heavy column is read unless named: ``type_attrs``
is not in :data:`ITEM_COLUMNS`.
"""

from __future__ import annotations

import math
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Collection, Mapping, Optional, Sequence, Tuple

from sqlalchemy import (
    and_,
    any_,
    BigInteger,
    case,
    cast,
    column,
    DateTime,
    distinct,
    exists,
    false,
    Float,
    func,
    literal,
    literal_column,
    null,
    or_,
    select,
    Text,
    text,
    true,
    tuple_,
    union,
    union_all,
    values,
)
from sqlalchemy.dialects.postgresql import aggregate_order_by, ARRAY, distinct_on, JSONB, JSONPATH
from sqlalchemy.engine import Connection

from podcast_scraper.content_types import document_kinds, gi_content_types, PODCAST_ONLY
from podcast_scraper.db.fk_free import fk_free
from podcast_scraper.db.graph import (  # noqa: F401 - Common imports the two rules from here
    _display_name,
    _served,
    _shown,
    _shown_label_of,
    clusters_named_for_unseen,
    first_speaker,
    insight_current,
    insight_shown,
    not_superseded,
    quote_current,
    quote_shown,
    raw_speaker_label,
)
from podcast_scraper.db.importers.corpus_documents import (  # noqa: F401 - readers import these
    ANALYSIS,
    ARTICLE,
    PLAYBACK,
    PURPOSES,
    READING,
    variant_for,
)

# The umbrella constants stay importable from here (the rule moved to projections).
from podcast_scraper.db.projections import (  # noqa: F401
    SHARES_INSIGHT,
    UMBRELLA_MIN_ITEMS,
    umbrella_rule,
    UMBRELLA_SHARE,
)
from podcast_scraper.db.schema import (
    assets,
    canonical_insight_id_history,
    canonical_insight_ids,
    canonical_insight_members,
    canonical_insights,
    cluster_builds,
    cluster_events,
    cluster_id_history as cluster_id_changes,
    cluster_ids,
    cluster_members,
    clusters,
    content_items,
    corpus_meta,
    corpus_revision,
    CORPUS_SCHEMA,
    documents,
    enrichment_builds,
    enrichment_outputs,
    enrichment_runs,
    entities,
    entity_item_counts,
    entity_pairs,
    evidence,
    identity_builds,
    identity_clusters,
    ingestion_runs,
    insight_attribution,
    insight_mentions,
    insight_support,
    insights,
    item_entities,
    item_nodes,
    item_sidecars,
    person_rankings,
    person_roles,
    projection_builds,
    search_chunks,
    search_queries,
    segments,
    sources,
    topic_relations,
    topic_speakers,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.document_cut import show_turns
from podcast_scraper.graph_id_utils import is_raw_speaker_label

#: The most keys one by-key call takes (AP-01: rails, favourites and world sets reach hundreds).
MAX_KEYS = 500
#: The longest page a list intent returns.
MAX_PAGE = 200
#: persons/top's ceiling, Common's route's: a corpus-wide person statistic reads every ranked
#: person (#1654, about 850 people), and the intent reads one table.
MAX_TOP_PERSONS = 1000

ITEM_COLUMNS = (
    "item_id",
    "natural_id",
    "slug",
    "source_id",
    "external_item_id",
    "content_type",
    "editorial_type",
    "title",
    "published_at",
    "duration_s",
    "language",
    "served",
    "audience",
    "has_transcript",
    "has_gi",
    "has_kg",
    "has_moments",
    "withheld",
    "unusable",
    "text_kept",
    "updated_at",
)

#: A list cursor: the last row's ``(published_at, item_id)``.
Cursor = Tuple[Optional[datetime], int]

_ITEM = [content_items.c[name] for name in ITEM_COLUMNS]


def _keys(values: Sequence[Any], what: str) -> list[Any]:
    keys = list(dict.fromkeys(values))
    if len(keys) > MAX_KEYS:
        raise ValueError(f"{len(keys)} {what} is more than {MAX_KEYS}")
    return keys


def _rows(conn: Connection, statement: Any) -> list[dict[str, Any]]:
    # The keys once: dict(row) over .mappings() built a key view per row, 121 ms of a theme read's
    # 12,280 rows on g66 (database's review R2.3).
    result = conn.execute(statement)
    keys = list(result.keys())
    return [dict(zip(keys, row)) for row in result]


def _bulk_rows(conn: Connection, statement: Any) -> list[dict[str, Any]]:
    """:func:`_rows` of a corpus-wide read, in FETCHes (:func:`~podcast_scraper.db.engines.
    bulk_rows`): a GIL-starved reader of the whole result as one statement hit the 5 s
    statement_timeout (2026-12-23)."""
    from podcast_scraper.db.engines import bulk_rows

    keys = list(statement.selected_columns.keys())
    return [dict(zip(keys, row)) for row in bulk_rows(conn, statement)]


def items_by_slugs(conn: Connection, slugs: Sequence[str]) -> list[dict[str, Any]]:
    """The items with these slugs, any ``served``; unknown slugs are left out (AP-01)."""
    keys = _keys(slugs, "slugs")
    if not keys:
        return []
    return _rows(conn, select(*_ITEM).where(content_items.c.slug.in_(keys)))


def items_by_natural_ids(conn: Connection, natural_ids: Sequence[str]) -> list[dict[str, Any]]:
    """The items with these natural ids (``episode:...``, ``item:...``), any ``served`` (AP-02,
    a search hit's id to its row)."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    return _rows(conn, select(*_ITEM).where(content_items.c.natural_id.in_(keys)))


def items_by_feed_episode(
    conn: Connection, pairs: Sequence[Tuple[str, str]]
) -> list[dict[str, Any]]:
    """The items of these ``(raw feed id, external item id)`` pairs, any ``served`` (AP-02); each
    row also carries ``raw_feed_id``."""
    keys = _keys([tuple(p) for p in pairs], "pairs")
    if not keys:
        return []
    statement = (
        select(*_ITEM, sources.c.raw_feed_id)
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .where(tuple_(sources.c.raw_feed_id, content_items.c.external_item_id).in_(keys))
    )
    return _rows(conn, statement)


def articles_by_natural_ids(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """Kept articles for a board (I4): each item's ``item_id``, ``natural_id``, ``title``,
    ``published_at``, its source's ``title`` as ``source_title`` and its ``url`` (the one key of
    ``type_attrs``), served or not; unknown ids are left out. ``shown`` is the visibility rule for
    ``viewer``; ``served`` is it for the admin, so a board tells an article in review (kept,
    hidden) from one gone (RFC-138 §5)."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    statement = (
        select(
            content_items.c.item_id,
            content_items.c.natural_id,
            _served(content_items, viewer).label("shown"),
            _served(content_items, Viewer.ADMIN).label("served"),
            content_items.c.title,
            content_items.c.published_at,
            sources.c.title.label("source_title"),
            content_items.c.type_attrs["url"].astext.label("url"),
        )
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .where(content_items.c.natural_id.in_(keys))
    )
    return _rows(conn, statement)


def _chunks_statement(keys: list[str]) -> Any:
    sc, s = fk_free(search_chunks).alias("sc"), fk_free(segments).alias("s")
    e, k = fk_free(entities).alias("e"), fk_free(entities).alias("k")
    first, last = s.c.seq == sc.c.start_seq, s.c.seq == sc.c.end_seq
    # Python slices count code points and so does Postgres's substr on text: the same cut.
    piece = case(
        (
            and_(first, last),
            func.substr(s.c.text, sc.c.start_offset + 1, sc.c.end_offset - sc.c.start_offset),
        ),
        (first, func.substr(s.c.text, sc.c.start_offset + 1)),
        (last, func.substr(s.c.text, 1, sc.c.end_offset)),
        else_=s.c.text,
    )
    # Each segment's own piece, label and decided speaker display (the one expression of
    # :func:`shown_speakers`), so a line-start label reads as its speaker is shown.
    speaker = entities.alias("ss")
    display = (
        select(_display_name(speaker.c.canonical_id))
        .where(speaker.c.entity_id == s.c.speaker_id)
        .scalar_subquery()
    )
    seg = (
        select(
            func.string_agg(piece, aggregate_order_by(literal(""), s.c.seq)).label("text"),
            func.array_agg(aggregate_order_by(piece, s.c.seq)).label("pieces"),
            func.array_agg(aggregate_order_by(s.c.speaker_label, s.c.seq)).label("labels"),
            func.array_agg(aggregate_order_by(display, s.c.seq)).label("displays"),
            func.min(s.c.start_ms).label("start_ms"),
            func.max(s.c.end_ms).label("end_ms"),
        )
        .where(
            s.c.item_id == sc.c.item_id,
            s.c.document_id == sc.c.document_id,
            s.c.seq.between(sc.c.start_seq, sc.c.end_seq),
        )
        .lateral("seg")
    )
    spk = (
        select(
            func.array_agg(aggregate_order_by(k.c.natural_id, k.c.natural_id.collate("C"))).label(
                "speakers"
            ),
            func.jsonb_object_agg(k.c.natural_id, _shown_label_of(k)).label("speaker_names"),
        )
        .select_from(e.join(k, k.c.entity_id == e.c.canonical_id))
        .where(e.c.entity_id == any_(sc.c.speakers))
        .lateral("spk")
    )
    return (
        select(
            sc.c.natural_id,
            sc.c.item_id,
            content_items.c.natural_id.label("item_natural_id"),
            content_items.c.served,
            content_items.c.withheld,
            content_items.c.audience,
            content_items.c.content_type,
            content_items.c.title,
            content_items.c.published_at,
            sources.c.title.label("source_title"),
            sc.c.document_id,
            sc.c.start_seq,
            sc.c.start_offset,
            sc.c.end_seq,
            sc.c.end_offset,
            seg.c.text,
            seg.c.pieces,
            seg.c.labels,
            seg.c.displays,
            seg.c.start_ms,
            seg.c.end_ms,
            spk.c.speakers,
            spk.c.speaker_names,
        )
        .select_from(
            sc.join(content_items, content_items.c.item_id == sc.c.item_id)
            .join(sources, sources.c.source_id == content_items.c.source_id)
            .join(seg, true())
            .join(spk, true())
        )
        .where(sc.c.natural_id.in_(keys))
    )


def chunks_by_natural_ids(conn: Connection, natural_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Transcript search hits by their index id (``chunk:<scope>:<n>``, CRFC-005 §6): each
    chunk's item (``item_id``, ``item_natural_id``, ``served``, ``withheld``, ``audience``,
    ``content_type``, ``title``, ``published_at``, ``source_title``), its range in its document,
    the range's ``text`` cut from ``segments``, ``start_ms`` and ``end_ms`` (the range's first
    and last segment, so a chunk that starts inside a segment gets that segment's start; null
    when untimed) and ``speakers``, the canonical natural ids of the range's speakers. Any
    ``served``; unknown ids are left out."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    rows = _rows(conn, _chunks_statement(keys))
    for row in rows:
        # Two members of one canonical person in one range name it once.
        row["speakers"] = list(dict.fromkeys(row["speakers"] or []))
        row["speaker_names"] = row["speaker_names"] or {}
        pieces, labels, displays = row.pop("pieces"), row.pop("labels"), row.pop("displays")
        if pieces is not None:
            row["text"] = _shown_slice(pieces, labels, displays, whole=row["start_offset"] == 0)
    return rows


def _shown_slice(
    pieces: Sequence[str],
    labels: Sequence[Optional[str]],
    displays: Sequence[Optional[str]],
    *,
    whole: bool,
) -> str:
    """A chunk's text from its segments' pieces, each written as its speaker is shown
    (:func:`show_turns`: line-start labels respelled, a turn prefix where the voice changes). The
    first piece starts a line only when the chunk starts at its segment's start (``whole``); a
    later one when the piece before it ended a line."""
    return "".join(show_turns(list(zip(pieces, labels, displays)), at_line_start=whole))


def english_passages(
    conn: Connection,
    wanted: Sequence[tuple[str, int, Optional[int], Optional[int]]],
) -> dict[str, str]:
    """The English render's text at the moment of each source-language transcript hit (#2776; the
    operator: every user surface in English where possible): ``wanted`` is ``(hit id, item_id,
    start_ms, end_ms)`` for hits of a translated episode's source layer, whose offsets index the
    source text and share only the audio timeline with the English body (``search.indexer``). The
    answer is, per hit, the item's served ``en`` document's segments that overlap the range,
    joined in ``seq`` order, stripped. A hit with no times, or whose item has no English render or
    none of it in that range, is left out (its source text stays). One statement."""
    timed = [(nid, item, s, e) for nid, item, s, e in wanted if s is not None and e is not None]
    if not timed:
        return {}
    _keys([nid for nid, *_ in timed], "hit ids")
    w = (
        select(
            literal_column("w.nid", Text).label("nid"),
            literal_column("w.item_id", BigInteger).label("item_id"),
            literal_column("w.s", BigInteger).label("s"),
            literal_column("w.e", BigInteger).label("e"),
        )
        .select_from(
            text(
                "unnest(CAST(:nids AS text[]), CAST(:items AS bigint[]), "
                "CAST(:starts AS bigint[]), "
                "CAST(:ends AS bigint[])) AS w(nid, item_id, s, e)"
            ).bindparams(
                nids=[t[0] for t in timed],
                items=[t[1] for t in timed],
                starts=[t[2] for t in timed],
                ends=[t[3] for t in timed],
            )
        )
        .subquery("w")
    )
    speaker = entities.alias("ss")
    display = (
        select(_display_name(speaker.c.canonical_id))
        .where(speaker.c.entity_id == segments.c.speaker_id)
        .scalar_subquery()
    )
    statement = (
        select(w.c.nid, segments.c.text, segments.c.speaker_label, display)
        .select_from(
            w.join(
                documents,
                and_(
                    documents.c.item_id == w.c.item_id,
                    documents.c.kind == "transcript",
                    documents.c.variant == "en",
                    not_superseded(documents),
                ),
            ).join(segments, segments.c.document_id == documents.c.document_id)
        )
        .where(segments.c.start_ms < w.c.e, segments.c.end_ms > w.c.s)
        .order_by(w.c.nid, segments.c.seq)
    )
    parts: dict[str, list[tuple[str, Optional[str], Optional[str]]]] = {}
    for nid, piece, label, shown in conn.execute(statement).all():
        parts.setdefault(nid, []).append((piece or "", label, shown))
    out = {nid: "".join(show_turns(p)).strip() for nid, p in parts.items()}
    return {nid: t for nid, t in out.items() if t}


def english_bodies(conn: Connection, item_ids: Sequence[int]) -> dict[int, str]:
    """Each item's served ``en`` transcript document, its segments joined in ``seq`` order: the
    English a source-layer hit's query words are tested against (the operator, 2026-12-12: a
    search in English never shows the source language). An item with no English render is left
    out. One statement."""
    items = sorted({int(i) for i in item_ids})
    if not items:
        return {}
    statement = (
        select(documents.c.item_id, segments.c.text)
        .select_from(documents.join(segments, segments.c.document_id == documents.c.document_id))
        .where(
            documents.c.item_id.in_(items),
            documents.c.kind == "transcript",
            documents.c.variant == "en",
            not_superseded(documents),
        )
        .order_by(documents.c.item_id, segments.c.seq)
    )
    parts: dict[int, list[str]] = {}
    for item_id, piece in conn.execute(statement).all():
        parts.setdefault(int(item_id), []).append(piece or "")
    return {item: "".join(p) for item, p in parts.items()}


def quotes_by_natural_ids(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """Quote search hits by their index id (``evidence.natural_id``, the GI quote node id): only
    the quotes :func:`~podcast_scraper.db.graph.quote_shown` shows (plan row 22), each with the
    quote's fields (:func:`_quote_fields`) and its item's ``item_natural_id``. A hidden or
    unknown id is left out. One statement."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    ev, spk, canon = (
        fk_free(evidence).alias("ev"),
        fk_free(entities).alias("spk"),
        fk_free(entities).alias("canon"),
    )
    statement = (
        select(
            *[expr.label(name) for name, expr in _quote_fields(ev, canon)],
            content_items.c.natural_id.label("item_natural_id"),
        )
        .select_from(
            ev.join(content_items, content_items.c.item_id == ev.c.item_id)
            .outerjoin(spk, spk.c.entity_id == ev.c.speaker_id)
            .outerjoin(canon, canon.c.entity_id == spk.c.canonical_id)
        )
        .where(ev.c.natural_id.in_(keys), quote_shown(ev, viewer=viewer))
        .order_by(ev.c.natural_id.collate("C"))
    )
    return _rows(conn, statement)


def _later(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """The later of two ``(seq, offset)`` positions, as two expressions."""
    first = tuple_(*a) >= tuple_(*b)
    return case((first, a[0]), else_=b[0]), case((first, a[1]), else_=b[1])


def _earlier(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """The earlier of two ``(seq, offset)`` positions, as two expressions."""
    first = tuple_(*a) <= tuple_(*b)
    return case((first, a[0]), else_=b[0]), case((first, a[1]), else_=b[1])


def transcript_lifts(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> dict[str, dict[str, Any]]:
    """Transcript search hits by their index id to the insight each lifts to (plan row 22 search
    M2), in ``transcript_chunk_lift``'s ``lifted`` shape: ``insight`` (``id``, ``text``,
    ``grounded``, ``insight_type``, ``position_hint``, and ``date_unverified`` over all its shown
    quotes, batch 4 item A6), ``quote`` (its times, 0 when untimed),
    ``speaker`` (the quote's canonical person and shown label, left out for none or a raw
    label) and ``topic`` (the insight's first ``ABOUT``, canonical). The quote is the one of the
    chunk's document whose range overlaps the chunk's by the most characters, among the quotes
    :func:`~podcast_scraper.db.graph.quote_shown` shows and only through an insight
    :func:`~podcast_scraper.db.graph.insight_shown` shows; ties go to the lower support ``ord``,
    insight rank and id. The characters are counted over the segments between the overlap's ends
    only. A chunk with no such quote, or an unknown id, is left out. One statement."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return {}
    sc, ev, s, i = (
        fk_free(search_chunks).alias("sc"),
        fk_free(evidence).alias("ev"),
        fk_free(insight_support).alias("s"),
        fk_free(insights).alias("i"),
    )
    lo = _later((sc.c.start_seq, sc.c.start_offset), (ev.c.start_seq, ev.c.start_offset))
    hi = _earlier((sc.c.end_seq, sc.c.end_offset), (ev.c.end_seq, ev.c.end_offset))
    seg = fk_free(segments).alias("seg")
    between = (
        select(func.coalesce(func.sum(func.char_length(seg.c.text)), 0))
        .where(
            seg.c.item_id == sc.c.item_id,
            seg.c.document_id == sc.c.document_id,
            seg.c.seq >= lo[0],
            seg.c.seq < hi[0],
        )
        .correlate(sc, ev)
        .scalar_subquery()
    )
    overlap = (between - lo[1] + hi[1]).label("overlap")
    sp, k = fk_free(entities).alias("sp"), fk_free(entities).alias("k")
    m, tm, tk = (
        fk_free(insight_mentions).alias("m"),
        fk_free(entities).alias("tm"),
        fk_free(entities).alias("tk"),
    )
    topic = (
        select(tk.c.natural_id.label("topic_id"), _shown_label_of(tk).label("topic_name"))
        .select_from(
            m.join(tm, tm.c.entity_id == m.c.entity_id).join(
                tk, tk.c.entity_id == tm.c.canonical_id
            )
        )
        .where(m.c.insight_id == i.c.insight_id, m.c.kind == "ABOUT", tk.c.type == "topic")
        .order_by(m.c.rank, tk.c.natural_id.collate("C"))
        .limit(1)
        .lateral("topic")
    )
    speaker = _shown_label_of(k)
    # The lifted insight's shown quotes and its item's publication time, for its date flag only.
    s2, ev2, ci2 = (
        fk_free(insight_support).alias(),
        fk_free(evidence).alias(),
        fk_free(content_items).alias(),
    )
    said = (
        select(func.array_agg(aggregate_order_by(ev2.c.text, s2.c.ord)))
        .select_from(s2.join(ev2, ev2.c.evidence_id == s2.c.evidence_id))
        .where(s2.c.insight_id == i.c.insight_id, quote_shown(ev2, viewer=viewer))
        .correlate_except(s2, ev2)
        .scalar_subquery()
    )
    published = (
        select(ci2.c.published_at)
        .where(ci2.c.item_id == i.c.item_id)
        .correlate_except(ci2)
        .scalar_subquery()
    )
    statement = (
        select(
            sc.c.natural_id.label("chunk"),
            i.c.natural_id,
            i.c.text,
            i.c.grounded,
            i.c.insight_type,
            i.c.position_hint,
            ev.c.start_ms,
            ev.c.end_ms,
            k.c.natural_id.label("speaker_id"),
            case((raw_speaker_label(speaker), None), else_=speaker).label("speaker_name"),
            topic.c.topic_id,
            topic.c.topic_name,
            said.label("said"),
            published.label("published_at"),
        )
        .select_from(
            sc.join(
                ev,
                and_(
                    ev.c.item_id == sc.c.item_id,
                    ev.c.document_id == sc.c.document_id,
                    tuple_(ev.c.start_seq, ev.c.start_offset)
                    < tuple_(sc.c.end_seq, sc.c.end_offset),
                    tuple_(sc.c.start_seq, sc.c.start_offset)
                    < tuple_(ev.c.end_seq, ev.c.end_offset),
                ),
            )
            .join(s, s.c.evidence_id == ev.c.evidence_id)
            .join(i, i.c.insight_id == s.c.insight_id)
            .outerjoin(sp, and_(sp.c.entity_id == ev.c.speaker_id, sp.c.type == "person"))
            .outerjoin(k, k.c.entity_id == sp.c.canonical_id)
            .outerjoin(topic, true())
        )
        .where(
            sc.c.natural_id.in_(keys),
            quote_shown(ev, viewer=viewer),
            insight_shown(i, viewer=viewer),
        )
        .order_by(
            sc.c.natural_id.collate("C"),
            overlap.desc(),
            s.c.ord,
            i.c.rank,
            i.c.insight_id,
            ev.c.evidence_id,
        )
        .ext(distinct_on(sc.c.natural_id.collate("C")))
    )
    from podcast_scraper.insight_dates import date_unverified

    out: dict[str, dict[str, Any]] = {}
    for row in _rows(conn, statement):
        lifted: dict[str, Any] = {
            "insight": {
                "id": row["natural_id"],
                "text": row["text"],
                "grounded": bool(row["grounded"]),
                "insight_type": row["insight_type"],
                "position_hint": row["position_hint"],
                "date_unverified": date_unverified(
                    row["text"], row["said"] or [], row["published_at"]
                ),
            },
            "quote": {
                "timestamp_start_ms": row["start_ms"] or 0,
                "timestamp_end_ms": row["end_ms"] or 0,
            },
        }
        if row["speaker_id"] and row["speaker_name"]:
            lifted["speaker"] = {"id": row["speaker_id"], "display_name": row["speaker_name"]}
        if row["topic_id"]:
            lifted["topic"] = {"id": row["topic_id"], "display_name": row["topic_name"] or ""}
        out[row["chunk"]] = lifted
    return out


def _after(cursor: Optional[Cursor]) -> Any:
    if cursor is None:
        return None
    published_at, item_id = cursor
    published = content_items.c.published_at
    if published_at is None:
        return and_(published.is_(None), content_items.c.item_id < item_id)
    return or_(
        published < published_at,
        and_(published == published_at, content_items.c.item_id < item_id),
        published.is_(None),
    )


def newest_items(
    conn: Connection,
    *,
    source_ids: Optional[Sequence[int]] = None,
    content_type: Optional[str] = None,
    after: Optional[Cursor] = None,
    limit: int = 50,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """Served items newest first (dated before undated, then item id descending), of these
    sources or of this content type when given, after ``after`` (AP-03, AP-04)."""
    conditions: list[Any] = []
    if source_ids is not None:
        conditions.append(content_items.c.source_id.in_(_keys(source_ids, "source ids")))
    if content_type is not None:
        conditions.append(content_items.c.content_type == content_type)
    return _page(conn, conditions, after, limit, viewer=viewer)


def _page(
    conn: Connection, conditions: list[Any], after: Optional[Cursor], limit: int, *, viewer: Viewer
) -> list[dict[str, Any]]:
    """One page of served items meeting ``conditions``, newest first, after ``after``."""
    if not 1 <= limit <= MAX_PAGE:
        raise ValueError(f"limit {limit} is not between 1 and {MAX_PAGE}")
    where = [_served(content_items, viewer), *conditions]
    cursor = _after(after)
    if cursor is not None:
        where.append(cursor)
    statement = (
        select(*_ITEM)
        .where(and_(*where))
        .order_by(content_items.c.published_at.desc().nulls_last(), content_items.c.item_id.desc())
        .limit(limit)
    )
    return _rows(conn, statement)


def index_source_state(conn: Connection, *, viewer: Viewer) -> dict[str, Any]:
    """What the search index's staleness weighs, from rows (plan row 22 search M5): ``newest``,
    the newest ``updated_at`` of a served podcast item (every writer sets it when it changes the
    item; null with none), ``has_items``, whether one is served, and ``batch_ok``, the stored run
    summary's ``overall_ok`` (null when absent or not a boolean). One statement."""
    podcast = and_(content_items.c.content_type.in_(PODCAST_ONLY), _served(content_items, viewer))
    flag = corpus_meta.c.value["overall_ok"]
    statement = select(
        select(func.max(content_items.c.updated_at))
        .where(podcast)
        .scalar_subquery()
        .label("newest"),
        exists().where(podcast).label("has_items"),
        select(case((func.jsonb_typeof(flag) == "boolean", flag.as_boolean()), else_=None))
        .where(corpus_meta.c.key == "corpus_run_summary")
        .scalar_subquery()
        .label("batch_ok"),
    )
    return _rows(conn, statement)[0]


def catalog_items(
    conn: Connection, content_types: Collection[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """Every served item of these content types with what a catalog row reads (AP-02): the item
    columns, its ``type_attrs`` and ``source_attrs`` (the source columns this item states, which
    the file catalog reads per episode), its source's ``raw_feed_id``, and the ``assets.path``
    of its own and its source's artwork (``episode_art_path``, ``feed_art_path``; null with
    none: ``content_items`` and ``sources`` ``artwork_asset_id``). The whole catalog in one
    statement, as ``catalog_cache`` holds it."""
    types = sorted(content_types)
    if not types:
        return []
    statement = _catalog_rows().where(
        and_(_served(content_items, viewer), content_items.c.content_type.in_(types))
    )
    return _bulk_rows(conn, statement.order_by(content_items.c.item_id))


def held_content_types(conn: Connection, *, viewer: Viewer) -> set[str]:
    """The content types with a served item ``viewer`` may see. One statement."""
    statement = select(content_items.c.content_type).where(_served(content_items, viewer))
    return {str(r[0]) for r in conn.execute(statement.distinct())}


def content_type_counts(conn: Connection, *, viewer: Viewer) -> list[dict[str, Any]]:
    """Per content type of the served items ``viewer`` may see: ``content_type``, ``total``,
    ``with_kg``, ``with_gi`` and ``unpathed`` (no metadata path, so no catalog row). The flags are
    the item's columns, but a news item's KG is read from its rows, since no writer flags news
    (``corpus_items._write_flags``). One statement."""
    has_kg = case(
        (
            content_items.c.content_type == "news_article",
            exists().where(item_nodes.c.item_id == content_items.c.item_id),
        ),
        else_=content_items.c.has_kg,
    )
    items = (
        select(
            content_items.c.content_type,
            has_kg.label("has_kg"),
            content_items.c.has_gi,
            content_items.c.type_attrs["metadata_relative_path"].astext.label("path"),
        )
        .where(_served(content_items, viewer))
        .subquery("held")
    )
    statement = (
        select(
            items.c.content_type,
            func.count().label("total"),
            func.count().filter(items.c.has_kg.is_(True)).label("with_kg"),
            func.count().filter(items.c.has_gi.is_(True)).label("with_gi"),
            func.count().filter(items.c.path.is_(None)).label("unpathed"),
        )
        .group_by(items.c.content_type)
        .order_by(items.c.content_type)
    )
    return _rows(conn, statement)


def item_id_of(conn: Connection, natural_id: str) -> Optional[int]:
    """The row id of the item with this natural id, any ``served``; None for an unknown one."""
    found = conn.execute(
        select(content_items.c.item_id).where(content_items.c.natural_id == natural_id)
    ).scalar_one_or_none()
    return None if found is None else int(found)


def natural_id_of(conn: Connection, item_id: int) -> Optional[str]:
    """The natural id of this item, or None for an unknown row id."""
    found = conn.execute(
        select(content_items.c.natural_id).where(content_items.c.item_id == item_id)
    ).scalar_one_or_none()
    return None if found is None else str(found)


def reading_document(conn: Connection, item_id: int, kind: str) -> Optional[int]:
    """The id of the item's served document of ``kind`` a reader takes (:data:`READING`), or
    None when it has none."""
    language, served = served_variants_of(conn, [item_id], kind).get(item_id, (None, {}))
    variant = variant_for(READING, served, language)
    return None if variant is None else served[variant]


def document_page(
    conn: Connection, item_id: int, document_id: int, *, offset: int, limit: int
) -> tuple[int, list[dict[str, Any]]]:
    """``(segments in all, the page)`` of one document: ``seq`` from ``offset``, at most
    ``limit``, each ``seq``, ``text``, ``start_ms`` and ``speaker`` (the shown label of its
    canonical, null with none). A long document is read by the key, never whole. Two
    statements."""
    mine = and_(segments.c.item_id == item_id, segments.c.document_id == document_id)
    total = conn.execute(select(func.count()).select_from(segments).where(mine)).scalar_one()
    s = fk_free(segments).alias("s")
    e, k = fk_free(entities).alias("e"), fk_free(entities).alias("k")
    statement = (
        select(s.c.seq, s.c.text, s.c.start_ms, _shown_label_of(k).label("speaker"))
        .select_from(
            s.outerjoin(e, e.c.entity_id == s.c.speaker_id).outerjoin(
                k, k.c.entity_id == e.c.canonical_id
            )
        )
        .where(s.c.item_id == item_id, s.c.document_id == document_id, s.c.seq >= offset)
        .order_by(s.c.seq)
        .limit(limit)
    )
    return int(total), _rows(conn, statement)


def paragraph_seq(conn: Connection, item_id: int, document_id: int, number: int) -> Optional[int]:
    """The ``seq`` of the document's ``number``-th segment with any text, from 0: how the written
    index numbers its passages (``search.written_index``). None past the end."""
    found = conn.execute(
        select(segments.c.seq)
        .where(
            segments.c.item_id == item_id,
            segments.c.document_id == document_id,
            segments.c.text.regexp_match(r"\S"),
        )
        .order_by(segments.c.seq)
        .offset(number)
        .limit(1)
    ).scalar_one_or_none()
    return None if found is None else int(found)


def evidence_documents(conn: Connection, item_id: int) -> dict[str, int]:
    """Each of the item's quotes, by natural id, to the document its range is in."""
    statement = select(evidence.c.natural_id, evidence.c.document_id).where(
        evidence.c.item_id == item_id
    )
    return {str(r[0]): int(r[1]) for r in conn.execute(statement)}


def gi_item_ids(
    conn: Connection, content_types: Collection[str], *, viewer: Viewer
) -> dict[str, int]:
    """``natural_id`` to ``item_id`` of each item :func:`catalog_items` returns for these types
    that has GI, in ``item_id`` order: the two columns the search's GI map keeps of those rows.
    The whole rows are about 3.7 KB each (29 MB for the rehearsal clone's 7,826 items); a
    GIL-starved warm read them too slowly and the statement_timeout cancelled a FETCH (load gate,
    2026-12-25). The same join to ``sources``, so the same items."""
    types = sorted(content_types)
    if not types:
        return {}
    statement = (
        select(content_items.c.natural_id, content_items.c.item_id)
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .where(
            and_(
                _served(content_items, viewer),
                content_items.c.content_type.in_(types),
                content_items.c.has_gi,
            )
        )
        .order_by(content_items.c.item_id)
    )
    return {str(r["natural_id"]): int(r["item_id"]) for r in _rows(conn, statement)}


def served_item_ids_in_corpus_order(
    conn: Connection, content_types: Collection[str], *, viewer: Viewer
) -> list[int]:
    """The served items of these content types, in the order the files plane walks them.

    A walk that keeps the first form it meets (the entity reader's label) answers what the files
    plane answers only when it meets the items in the same order: sorted KG paths. An episode
    keeps its metadata's corpus path (``type_attrs.metadata_relative_path``, under ``feeds/``),
    compared part by part, each part in byte order, as Python compares ``Path`` objects (whole
    strings would put ``show-2/`` before ``show/``: ``-`` sorts before ``/``; fable review C3);
    ``sources/`` sorts after ``feeds/``, so the news follow. A news item keeps no path, and its
    run directory starts with the run's uuid, so its files order cannot be rebuilt: it walks by
    its source's natural id, ``ingested_at`` and
    ``external_item_id``, a stand-in. ``item_id`` last, so the order never rests on the heap."""
    types = sorted(content_types)
    if not types:
        return []
    path = content_items.c.type_attrs["metadata_relative_path"].astext
    parts = func.string_to_array(path, "/", type_=ARRAY(Text)).collate("C")
    statement = (
        select(content_items.c.item_id)
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .where(and_(_served(content_items, viewer), content_items.c.content_type.in_(types)))
        .order_by(
            path.is_(None),
            parts,
            sources.c.natural_id.collate("C"),
            content_items.c.ingested_at,
            content_items.c.external_item_id.collate("C"),
            content_items.c.item_id,
        )
    )
    return [int(r[0]) for r in conn.execute(statement)]


def catalog_items_of(
    conn: Connection, item_ids: Sequence[int], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """These items' :func:`catalog_items` rows, by ``item_id``: the served ones of any content
    type, in item id order; an unserved or unknown id is left out. A few items' cards without the
    whole catalog (Common's CIL cards). One statement, none for no ids."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return []
    statement = _catalog_rows().where(
        and_(_served(content_items, viewer), content_items.c.item_id.in_(keys))
    )
    return _rows(conn, statement.order_by(content_items.c.item_id))


def catalog_items_of_slugs(
    conn: Connection, slugs: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """:func:`catalog_items_of` by ``content_items.slug`` (a listener's stored episode slugs): the
    board summarizer reads a board's episodes without the whole catalog (prod #46). One statement,
    none for no slugs."""
    return _catalog_items_where(conn, content_items.c.slug, _keys(slugs, "slugs"), viewer=viewer)


def catalog_items_of_natural_ids(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """:func:`catalog_items_of` by ``content_items.natural_id`` (a storyline's ``episode_ids``).
    One statement, none for no ids."""
    return _catalog_items_where(
        conn, content_items.c.natural_id, _keys(natural_ids, "natural ids"), viewer=viewer
    )


def catalog_items_naming(
    conn: Connection,
    natural_ids: Sequence[str],
    content_types: Collection[str],
    *,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """:func:`catalog_items`' rows of the items of these types with a KG and a node of any id of
    these written ids' canonical groups (:func:`items_naming`'s join), by ``item_id``: the
    catalog rows of the episodes a job's few entities are named in, without the whole catalog.
    One statement, none for no ids or no types, however many items name them (``bulk_rows``)."""
    keys = _keys(natural_ids, "natural ids")
    types = sorted(content_types)
    if not keys or not types:
        return []
    statement = _catalog_rows().where(
        and_(
            _served(content_items, viewer),
            content_items.c.content_type.in_(types),
            content_items.c.has_kg.is_(True),
            content_items.c.item_id.in_(_items_naming_groups(keys)),
        )
    )
    return _bulk_rows(conn, statement.order_by(content_items.c.item_id))


def _catalog_items_where(
    conn: Connection, column: Any, keys: list[Any], *, viewer: Viewer
) -> list[dict[str, Any]]:
    if not keys:
        return []
    statement = _catalog_rows().where(and_(_served(content_items, viewer), column.in_(keys)))
    return _rows(conn, statement.order_by(content_items.c.item_id))


def _catalog_rows() -> Any:
    episode_art, feed_art = fk_free(assets).alias("episode_art"), fk_free(assets).alias("feed_art")
    return (
        select(
            *_ITEM,
            content_items.c.type_attrs,
            content_items.c.source_attrs,
            sources.c.raw_feed_id,
            episode_art.c.path.label("episode_art_path"),
            feed_art.c.path.label("feed_art_path"),
        )
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .outerjoin(episode_art, episode_art.c.asset_id == content_items.c.artwork_asset_id)
        .outerjoin(feed_art, feed_art.c.asset_id == sources.c.artwork_asset_id)
    )


def item_type_attrs(conn: Connection, item_ids: Sequence[int]) -> list[dict[str, Any]]:
    """``item_id``, ``slug`` and ``type_attrs`` (an episode's ``media_url``, ``media_type``,
    ``media_id``, episode number and licence, as ``corpus_rows._podcast_type_attrs`` writes them;
    no transcript path) of these items, any ``served``: one item's media without
    the whole :func:`catalog_items` (the Player's audio source and detail routes). Unknown ids
    are left out. One statement."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return []
    statement = select(
        content_items.c.item_id, content_items.c.slug, content_items.c.type_attrs
    ).where(content_items.c.item_id.in_(keys))
    return _rows(conn, statement.order_by(content_items.c.item_id))


def cursor_of(row: dict[str, Any]) -> Cursor:
    """The cursor that continues a list after ``row``."""
    return (row["published_at"], row["item_id"])


def entity_id_map(conn: Connection, types: Collection[str]) -> dict[str, str]:
    """Each joined entity of these types, written id to its canonical's written id
    (``entities.canonical_id``); an entity that is its own canonical is left out. The served
    map's rows form (``read_hooks.entity_id_map``, the identity ledger's joins): the Player calls
    it with ``("person", "org")``. One statement."""
    wanted = sorted(set(types))
    if not wanted:
        return {}
    canonical = fk_free(entities).alias("canonical")
    statement = (
        select(entities.c.natural_id, canonical.c.natural_id.label("canonical_natural_id"))
        .join(canonical, canonical.c.entity_id == entities.c.canonical_id)
        .where(entities.c.canonical_id != entities.c.entity_id, entities.c.type.in_(wanted))
    )
    from podcast_scraper.db.engines import bulk_rows

    return {written: joined for written, joined in bulk_rows(conn, statement)}


def entity_id_map_of(
    conn: Connection, natural_ids: Sequence[str], types: Collection[str]
) -> dict[str, str]:
    """:func:`entity_id_map`'s entries of these written ids: a job's few entities without the
    whole map (prod #46). One statement, none for no ids or no types."""
    keys = _keys(natural_ids, "natural ids")
    wanted = sorted(set(types))
    if not keys or not wanted:
        return {}
    canonical = fk_free(entities).alias("canonical")
    statement = (
        select(entities.c.natural_id, canonical.c.natural_id.label("canonical_natural_id"))
        .join(canonical, canonical.c.entity_id == entities.c.canonical_id)
        .where(
            entities.c.canonical_id != entities.c.entity_id,
            entities.c.type.in_(wanted),
            entities.c.natural_id.in_(keys),
        )
    )
    return {written: joined for written, joined in conn.execute(statement).all()}


def items_naming(
    conn: Connection,
    natural_ids: Sequence[str],
    content_types: Collection[str],
    *,
    viewer: Viewer,
) -> dict[str, set[int]]:
    """For each of these written ids, the items :func:`kg_item_nodes` holds (served to ``viewer``,
    with a KG, of these types) that have a node of any id of its canonical group: the few items a
    job reads to tell whether an entity is named, without every KG item's nodes (prod #46). A
    superset: what the KG reading then keeps (``entities_from_kg``'s filters) is the caller's.
    An id nothing names is left out. One statement, none for no ids or no types, read in FETCHes
    (``bulk_rows``): a hub topic can be named by thousands of items, for each of up to
    :data:`MAX_KEYS` ids."""
    keys = _keys(natural_ids, "natural ids")
    types = sorted(content_types)
    if not keys or not types:
        return {}
    asked, named = fk_free(entities).alias("asked"), fk_free(entities).alias("named")
    statement = (
        select(asked.c.natural_id, item_nodes.c.item_id)
        .distinct()
        .select_from(
            asked.join(named, named.c.canonical_id == asked.c.canonical_id)
            .join(item_nodes, item_nodes.c.entity_id == named.c.entity_id)
            .join(content_items, content_items.c.item_id == item_nodes.c.item_id)
        )
        .where(
            asked.c.natural_id.in_(keys),
            _served(content_items, viewer),
            content_items.c.has_kg.is_(True),
            content_items.c.content_type.in_(types),
        )
    )
    from podcast_scraper.db.engines import bulk_rows

    out: dict[str, set[int]] = {}
    for natural_id, item_id in bulk_rows(conn, statement):
        out.setdefault(str(natural_id), set()).add(int(item_id))
    return out


def kg_nodes_naming(
    conn: Connection,
    natural_ids: Sequence[str],
    *,
    content_types: Collection[str],
    kg_required: Collection[str],
    viewer: Viewer,
) -> dict[str, dict[int, dict[str, Any]]]:
    """For each of these written ids, each item served to ``viewer`` of these types that has a node
    of any id of its canonical group (:func:`items_naming`'s join), with those nodes as
    :func:`kg_item_nodes` gives them, in the item's node order: ``{written id: {item id:
    {"natural_id", "content_type", "nodes"}}}``. An item of a type in ``kg_required`` counts only
    with a KG (``has_kg``), as the catalog's KG reads do; a news item's nodes are read whatever
    its flag says, as its reader does (``news_access.items_with_nodes``). The KG reading
    (``entities_from_kg``'s filters, a type's own rules) is the caller's. Each node also carries
    ``author``: whether the item's byline names it (its ``author`` ``person_roles`` row, which
    ``kg_artifacts_from_rows`` writes as a ``PARTICIPATES_IN`` edge). An id nothing names is left
    out. One statement, none for no ids or no types, read in FETCHes (``bulk_rows``)."""
    keys = _keys(natural_ids, "natural ids")
    types = sorted(content_types)
    if not keys or not types:
        return {}
    from podcast_scraper.db.artifacts_from_rows import kg_node_properties, with_node_role

    asked, named = fk_free(entities).alias("asked"), fk_free(entities).alias("named")
    byline = fk_free(person_roles).alias("byline")
    needs_kg = sorted(set(kg_required) & set(types))
    is_author = (
        select(byline.c.item_id)
        .where(
            byline.c.item_id == item_nodes.c.item_id,
            byline.c.person_id == item_nodes.c.entity_id,
            byline.c.role == "author",
        )
        .exists()
    )
    statement = (
        select(
            asked.c.natural_id,
            item_nodes.c.item_id,
            content_items.c.natural_id,
            content_items.c.content_type,
            entities.c.natural_id,
            entities.c.type,
            item_nodes.c.props,
            person_roles.c.role,
            is_author,
        )
        .select_from(
            with_node_role(
                asked.join(named, named.c.canonical_id == asked.c.canonical_id)
                .join(item_nodes, item_nodes.c.entity_id == named.c.entity_id)
                .join(entities, entities.c.entity_id == item_nodes.c.entity_id)
                .join(content_items, content_items.c.item_id == item_nodes.c.item_id)
            )
        )
        .where(
            asked.c.natural_id.in_(keys),
            _served(content_items, viewer),
            content_items.c.content_type.in_(types),
            or_(
                content_items.c.content_type.not_in(needs_kg),
                content_items.c.has_kg.is_(True),
            ),
        )
        .order_by(
            asked.c.natural_id, item_nodes.c.item_id, item_nodes.c.position, person_roles.c.role
        )
    )
    from podcast_scraper.db.engines import bulk_rows

    out: dict[str, dict[int, dict[str, Any]]] = {}
    for (
        key,
        item_id,
        item_natural_id,
        content_type,
        node_id,
        kind,
        props,
        role,
        author,
    ) in bulk_rows(conn, statement):
        item = out.setdefault(str(key), {}).setdefault(
            int(item_id),
            {"natural_id": item_natural_id, "content_type": content_type, "nodes": []},
        )
        item["nodes"].append(
            {
                "id": node_id,
                "type": KG_NODE_TYPES[kind],
                "properties": kg_node_properties(kind, node_id, props, role),
                "author": bool(author),
            }
        )
    return out


#: ``entities.type`` to the KG 3.0 node type it was written from (``importers.corpus_kg``). The
#: importer writes only these four, so a new type is a ``KeyError`` here, not a guessed node.
KG_NODE_TYPES = {"person": "Person", "org": "Organization", "topic": "Topic", "object": "Object"}


def kg_item_nodes(
    conn: Connection, content_types: Collection[str], *, viewer: Viewer
) -> dict[int, list[dict[str, Any]]]:
    """Every served item of these content types with a KG (the catalog's types,
    :func:`catalog_items`), item id to its entity nodes as its KG file holds them:
    ``{"id": written id, "type": KG node type, "properties": the node's own properties in this
    item}`` (:func:`~podcast_scraper.db.artifacts_from_rows.kg_node_properties`), in the file's
    node order (``item_nodes.position``). The corpus-wide KG index's rows
    form (Player G2): it is built once per catalog token over every KG item, so it takes no keys.
    One statement, none for no types."""
    types = sorted(content_types)
    if not types:
        return {}
    from podcast_scraper.db.artifacts_from_rows import kg_node_properties, with_node_role

    statement = (
        select(
            item_nodes.c.item_id,
            entities.c.natural_id,
            entities.c.type,
            item_nodes.c.props,
            person_roles.c.role,
        )
        .select_from(
            with_node_role(
                item_nodes.join(entities, entities.c.entity_id == item_nodes.c.entity_id).join(
                    content_items, content_items.c.item_id == item_nodes.c.item_id
                )
            )
        )
        .where(
            _served(content_items, viewer),
            content_items.c.has_kg.is_(True),
            content_items.c.content_type.in_(types),
        )
        .order_by(item_nodes.c.item_id, item_nodes.c.position, person_roles.c.role)
    )
    out: dict[int, list[dict[str, Any]]] = {}
    # Every KG item's nodes, 26 MB on the rehearsal clone: in FETCHes (``bulk_rows``), since a
    # GIL-starved API reading it as one statement hit the 5 s statement_timeout (2026-12-23).
    from podcast_scraper.db.engines import bulk_rows

    for item_id, natural_id, kind, props, role in bulk_rows(conn, statement):
        out.setdefault(item_id, []).append(
            {
                "id": natural_id,
                "type": KG_NODE_TYPES[kind],
                "properties": kg_node_properties(kind, natural_id, props, role),
            }
        )
    return out


# --- entities (CRFC-005 §3.3): written ids in and out; a canonical id resolves, never serialises

ENTITY_COLUMNS = ("entity_id", "natural_id", "type", "label", "normalized_label")
#: The ``person_roles`` roles an item's entities include (``mentioned`` is the KG's ``MENTIONS``;
#: ``author`` is a news byline).
PERSON_ITEM_ROLES = ("host", "guest", "author")

_ENTITY = [entities.c[name] for name in ENTITY_COLUMNS]


def entities_by_natural_ids(conn: Connection, natural_ids: Sequence[str]) -> list[dict[str, Any]]:
    """The entity rows of these written ids (``topic:...``, ``person:...``); unknown ids are left
    out. Each carries its own label, so a caller never builds one from the id."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    return _rows(conn, select(*_ENTITY).where(entities.c.natural_id.in_(keys)))


def shown_label(conn: Connection, entity_ids: Collection[int]) -> dict[int, str]:
    """The one label every surface shows for a person, topic or organisation (D2.2: one thing,
    one label): the published identity build's ``identity_clusters.display_name`` of the entity's
    canonical cluster where its ``display_evidence`` is non-empty (a decided display), else the
    canonical entity's own ``entities.label``. The guard keeps the operator's 2026-11-28 "match
    files" rule for every entity type: an undecided display_name (a title added to a person, a
    topic's punctuation) is not shown. An alias shows its
    canonical's label, never its own spelling; an entity id not in ``entities`` is left out. Ids,
    not natural ids, so a caller that already holds rows does not resolve twice. One statement,
    none for no ids."""
    keys = _keys(sorted(set(entity_ids)), "entity ids")
    if not keys:
        return {}
    canon = fk_free(entities).alias("canon")
    statement = (
        select(entities.c.entity_id, _shown_label_of(canon))
        .select_from(entities.join(canon, canon.c.entity_id == entities.c.canonical_id))
        .where(entities.c.entity_id.in_(keys))
    )
    return {entity_id: label for entity_id, label in conn.execute(statement).all()}


def shown_speakers(conn: Connection, entity_ids: Collection[int]) -> dict[int, str]:
    """The name a transcript shows for a segment's speaker (``segments.speaker_id``): the
    published identity build's ``display_name`` of the entity's canonical where its
    ``display_evidence`` is decided (:func:`shown_label`'s expression, not a second definition),
    and nothing for an entity whose display is undecided or absent, or an id not in ``entities``:
    the segment keeps its stored ``speaker_label``. A read-time fix; no stored row or file is
    written. One statement, none for no ids."""
    keys = _keys(sorted(set(entity_ids)), "entity ids")
    if not keys:
        return {}
    display = _display_name(entities.c.canonical_id)
    statement = (
        select(entities.c.entity_id, display)
        .where(entities.c.entity_id.in_(keys))
        .where(display.is_not(None))
    )
    return {entity_id: name for entity_id, name in conn.execute(statement).all()}


def shown_labels_by_type(conn: Connection, types: Collection[str]) -> dict[str, str]:
    """Each entity of ``types`` (``entities.type``), written id to :func:`shown_label`'s label
    of its canonical: the corpus-wide form for a caller that renames every entity of a type
    (the KG index's topics and orgs). One statement, none for no types."""
    wanted = sorted(set(types))
    if not wanted:
        return {}
    canon = fk_free(entities).alias("canon")
    statement = (
        select(entities.c.natural_id, _shown_label_of(canon))
        .select_from(entities.join(canon, canon.c.entity_id == entities.c.canonical_id))
        .where(entities.c.type.in_(wanted))
    )
    from podcast_scraper.db.engines import bulk_rows

    return {natural_id: label for natural_id, label in bulk_rows(conn, statement)}


def shown_labels_of(
    conn: Connection, natural_ids: Collection[str], *, viewer: Viewer
) -> dict[str, str]:
    """These written ids to :func:`shown_label`'s label of their canonical: for a caller that
    holds an entity only by id (the viewer's out-of-slice node), since an id is no spelling of
    its label (CADR-003). Unknown ids are left out. For a viewer who does not see review, so is
    an id whose canonical no item the viewer sees carries (``item_entities``) or names a person
    of (``person_roles``): an entity only a show in review has is that show's (RFC-138 §3). One
    statement, none for no ids."""
    keys = _keys(sorted(set(natural_ids)), "natural ids")
    if not keys:
        return {}
    canon = fk_free(entities).alias("canon")
    statement = (
        select(entities.c.natural_id, _shown_label_of(canon))
        .select_from(entities.join(canon, canon.c.entity_id == entities.c.canonical_id))
        .where(entities.c.natural_id.in_(keys))
    )
    if not viewer.sees_review:
        member, ie, pr = (
            fk_free(entities).alias("lm"),
            fk_free(item_entities).alias("lie"),
            fk_free(person_roles).alias("lpr"),
        )
        statement = statement.where(
            or_(
                exists().where(
                    member.c.canonical_id == canon.c.entity_id,
                    ie.c.entity_id == member.c.entity_id,
                    _shown(ie.c.item_id, viewer),
                ),
                exists().where(
                    member.c.canonical_id == canon.c.entity_id,
                    pr.c.person_id == member.c.entity_id,
                    _shown(pr.c.item_id, viewer),
                ),
            )
        )
    return {natural_id: label for natural_id, label in conn.execute(statement).all()}


def attributions_of(
    conn: Connection, natural_ids: Collection[str], *, viewer: Viewer
) -> dict[str, dict[str, str]]:
    """These written ids, as a written item's type attributes its text to them (#2830), to their
    canonical's written id, type and :func:`shown_labels_of`'s label for ``viewer``. An unknown
    id, and one whose label ``viewer`` is not shown, are left out. Two statements, none for no
    ids."""
    labels = shown_labels_of(conn, natural_ids, viewer=viewer)
    if not labels:
        return {}
    canon = fk_free(entities).alias("canon")
    statement = (
        select(entities.c.natural_id, canon.c.natural_id, canon.c.type)
        .select_from(entities.join(canon, canon.c.entity_id == entities.c.canonical_id))
        .where(entities.c.natural_id.in_(_keys(sorted(labels), "natural ids")))
    )
    return {
        written: {"entity_id": joined, "label": labels[written], "type": kind}
        for written, joined, kind in conn.execute(statement).all()
    }


def canonical_ids_of(conn: Connection, natural_ids: Collection[str]) -> dict[str, str]:
    """These written ids, each that is an alias, to its canonical's written id: for a stored
    reference read back after a re-id (CADR-003 decision 6, ``graph_events``). A canonical itself
    and an unknown id are left out. One statement, none for no ids."""
    keys = _keys(sorted(set(natural_ids)), "natural ids")
    if not keys:
        return {}
    canon = fk_free(entities).alias("canon")
    statement = (
        select(entities.c.natural_id, canon.c.natural_id)
        .select_from(entities.join(canon, canon.c.entity_id == entities.c.canonical_id))
        .where(entities.c.natural_id.in_(keys), entities.c.canonical_id != entities.c.entity_id)
    )
    return {written: joined for written, joined in conn.execute(statement).all()}


def item_entities_of(
    conn: Connection, item_ids: Sequence[int], roles: Optional[Collection[str]] = None
) -> list[dict[str, Any]]:
    """The entities these items carry: the KG's ``MENTIONS``, ``CONTRIBUTES_TO`` and the bridge's
    ``about`` (``item_entities``, CRFC-005 §3.4), and the item's hosts, guests and a news
    article's byline authors (``person_roles``, roles ``host``, ``guest`` and ``author``), whether
    or not their KG node has an edge (operator, 2026-11-28). One row per item, entity and role,
    with the entity's written id, type, label and ``position``. Within an item the rows follow the
    KG file's node order, the extraction's strongest first (``item_nodes.position``, corpus_0019);
    rows with no KG node (the bridge's ``about``, news) come after, by label. ``roles`` keeps only
    those roles. ``label`` is :func:`shown_label`'s, whatever the entity's type (D2.2; it was a
    person's ledger name where the ledger had evidence, else the written label), also as
    ``shown_label``; ``canonical_id`` is the group's canonical natural id; ``placeholder`` is the
    canonical's (an unresolved diarization voice) and ``filler`` the written entity's (a filler
    topic), the flags a reader leaves such an entity out by. ``natural_id`` and
    ``normalized_label`` are the written entity's own. One statement."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return []
    carried = select(
        item_entities.c.item_id, item_entities.c.role, item_entities.c.entity_id
    ).where(item_entities.c.item_id.in_(keys))
    hosted = select(
        person_roles.c.item_id, person_roles.c.role, person_roles.c.person_id.label("entity_id")
    ).where(person_roles.c.item_id.in_(keys), person_roles.c.role.in_(PERSON_ITEM_ROLES))
    taken = union_all(carried, hosted).subquery("taken")
    canon = fk_free(entities).alias("canon")
    label = _shown_label_of(canon)
    conditions = [] if roles is None else [taken.c.role.in_(sorted(roles))]
    statement = (
        select(
            taken.c.item_id,
            taken.c.role,
            entities.c.entity_id,
            entities.c.natural_id,
            entities.c.type,
            label.label("label"),
            label.label("shown_label"),
            canon.c.natural_id.label("canonical_id"),
            canon.c.placeholder,
            entities.c.filler,
            entities.c.normalized_label,
            item_nodes.c.position,
        )
        .select_from(
            taken.join(entities, entities.c.entity_id == taken.c.entity_id)
            .join(canon, canon.c.entity_id == entities.c.canonical_id)
            .outerjoin(
                item_nodes,
                and_(
                    item_nodes.c.item_id == taken.c.item_id,
                    item_nodes.c.entity_id == taken.c.entity_id,
                ),
            )
        )
        .where(and_(true(), *conditions))
        .order_by(
            taken.c.item_id,
            item_nodes.c.position.asc().nulls_last(),
            func.lower(label),
            entities.c.natural_id.collate("C"),
            taken.c.role,
        )
    )
    return _bulk_rows(conn, statement)


def entity_items(
    conn: Connection,
    natural_id: str,
    *,
    content_types: Optional[Collection[str]] = None,
    after: Optional[Cursor] = None,
    limit: int = 50,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """The served items that carry this entity, newest first (dated before undated, then item id
    descending), after ``after``. The written id resolves to every member of its canonical
    (``entities WHERE canonical_id = ...``), so an item that carries the thing under another
    written id is in the list, and once (CRFC-005 §3.3); an unknown id has no items."""
    conditions = [item_entities.c.entity_id.in_(_members(natural_id))]
    if content_types is not None:
        conditions.append(item_entities.c.content_type.in_(sorted(content_types)))
    carried = select(item_entities.c.item_id).where(and_(*conditions))
    return _page(conn, [content_items.c.item_id.in_(carried)], after, limit, viewer=viewer)


def _members(natural_id: str) -> Any:
    """Every entity id of this written id's canonical (CRFC-005 §3.3); none for an unknown id."""
    seed = select(entities.c.canonical_id).where(entities.c.natural_id == natural_id)
    return select(entities.c.entity_id).where(entities.c.canonical_id == seed.scalar_subquery())


INSIGHT_COLUMNS = (
    "insight_id",
    "natural_id",
    "item_id",
    "insight_type",
    "rank",
    "salience",
    "routing_tag",
    "surfaceable",
    "grounded",
    "tier",
    "grounding_confidence",
    "confidence",
    "speaker_voice_type",
    "position_hint",
    "text",
)


#: Where in its document a written quote falls (ADR-178, corpus_0043); absent when null.
_QUOTE_LOCATION = ("section", "page")


def _quote_fields(ev: Any, canon: Any) -> list[tuple[str, Any]]:
    """The fields of a quote as every intent that returns one names them (``ev`` is ``evidence``,
    ``canon`` the speaker's canonical entity): :func:`_quotes_of` packs them per insight,
    :func:`person_brief` returns them per row."""
    return [
        ("natural_id", ev.c.natural_id),
        ("text", ev.c.text),
        ("start_ms", ev.c.start_ms),
        ("end_ms", ev.c.end_ms),
        ("start_seq", ev.c.start_seq),
        ("start_offset", ev.c.start_offset),
        ("end_seq", ev.c.end_seq),
        ("end_offset", ev.c.end_offset),
        ("char_start", ev.c.char_start),
        ("char_end", ev.c.char_end),
        ("translated_from", ev.c.translated_from),
        ("speaker_natural_id", canon.c.natural_id),
        ("speaker", _shown_label_of(canon)),
    ]


def _quotes_of(
    i: Any,
    fields: Optional[Collection[str]] = None,
    rule: Any = quote_shown,
    *,
    viewer: Viewer,
) -> Any:
    """The scalar subquery of an insight's supporting quotes as a JSON array in ``ord`` order, each
    with its speaker (the canonical's id and :func:`shown_label`'s label), correlated to ``i``;
    ``fields`` limits the quote fields (:func:`_quote_fields`) packed; ``rule`` is the quotes'
    (:func:`~podcast_scraper.db.graph.quote_shown` unless given).

    A quote's ``section`` and ``page`` (corpus_0043) are packed only when set, so podcast and news
    quotes, which hold neither, keep the keys they had."""
    ev, sup = fk_free(evidence).alias("ev"), fk_free(insight_support).alias("sup")
    spk, canon = fk_free(entities).alias("spk"), fk_free(entities).alias("canon")
    quote: Any = func.jsonb_build_object(
        *[
            part
            for name, expr in _quote_fields(ev, canon)
            if fields is None or name in fields
            for part in (name, expr)
        ],
        "canonical_natural_id",
        canon.c.natural_id,
    )
    located = [n for n in _QUOTE_LOCATION if fields is None or n in fields]
    if located:
        where = func.jsonb_strip_nulls(
            func.jsonb_build_object(*[p for n in located for p in (n, ev.c[n])])
        )
        quote = quote.op("||", return_type=JSONB)(where)
    return (
        select(
            func.coalesce(
                func.jsonb_agg(aggregate_order_by(quote, sup.c.ord, ev.c.evidence_id)),
                literal("[]").cast(JSONB),
            )
        )
        .select_from(
            sup.join(ev, ev.c.evidence_id == sup.c.evidence_id)
            .outerjoin(spk, spk.c.entity_id == ev.c.speaker_id)
            .outerjoin(canon, canon.c.entity_id == spk.c.canonical_id)
        )
        .where(sup.c.insight_id == i.c.insight_id, rule(ev, viewer=viewer))
        .scalar_subquery()
    )


def _mentions_of(i: Any) -> Any:
    """The scalar subquery of an insight's ``insight_mentions`` as a JSON array of ``{kind,
    natural_id, type, label, canonical_id, shown_label}``, by kind then natural id. ``natural_id``,
    ``type`` and ``label`` are the written entity's own (``entities``): the GI file's edges name
    the entity the extractor wrote. ``canonical_id`` and ``shown_label`` are its group's, for a
    reader that shows the entity (:func:`shown_label`)."""
    m, w, k = (
        fk_free(insight_mentions).alias("m"),
        fk_free(entities).alias("w"),
        fk_free(entities).alias("k"),
    )
    mention = func.jsonb_build_object(
        "kind",
        m.c.kind,
        "natural_id",
        w.c.natural_id,
        "type",
        w.c.type,
        "label",
        w.c.label,
        "canonical_id",
        k.c.natural_id,
        "shown_label",
        _shown_label_of(k),
    )
    return (
        select(
            func.coalesce(
                func.jsonb_agg(
                    aggregate_order_by(mention, m.c.kind.collate("C"), w.c.natural_id.collate("C"))
                ),
                literal("[]").cast(JSONB),
            )
        )
        .select_from(
            m.join(w, w.c.entity_id == m.c.entity_id).join(k, k.c.entity_id == w.c.canonical_id)
        )
        .where(m.c.insight_id == i.c.insight_id)
        .scalar_subquery()
    )


def _insight_columns(
    i: Any,
    quote_rule: Any = quote_shown,
    *,
    viewer: Viewer,
    quote_fields: Optional[Collection[str]] = None,
) -> list[Any]:
    published = fk_free(content_items).alias()
    return [
        *[i.c[name] for name in INSIGHT_COLUMNS if name != "position_hint"],
        # REAL is float4: read as itself it widens to 0.30000001192092896. Through its text (the
        # shortest form that round-trips, "0.3") to a double it is the number GI wrote.
        cast(cast(i.c.position_hint, Text), Float(53)).label("position_hint"),
        _quotes_of(i, quote_fields, rule=quote_rule, viewer=viewer).label("quotes"),
        _mentions_of(i).label("mentions"),
        # Read for the date flag only (:func:`_flag_dates`) and dropped before a row is returned.
        select(published.c.published_at)
        .where(published.c.item_id == i.c.item_id)
        .correlate_except(published)
        .scalar_subquery()
        .label(_PUBLISHED_AT),
    ]


#: The item's publication time an insight row carries until :func:`_with_attribution` drops it.
_PUBLISHED_AT = "_insight_published_at"
_UNREAD = object()


def _with_attribution(rows: list[dict[str, Any]], *, dated: bool = True) -> list[dict[str, Any]]:
    """:func:`_attribute` and ``translated_from`` on each row, and the date flag when ``dated``
    (:func:`_flag_dates`): every serving read; the enrichers' read leaves it out, so the GI they
    fingerprint (``rows_inputs.gi_doc``) is unchanged by it."""
    published = [row.pop(_PUBLISHED_AT, _UNREAD) for row in rows]
    for row in rows:
        _attribute(row)
        row["translated_from"] = next(
            (q["translated_from"] for q in row["quotes"] if q["translated_from"]), None
        )
    return _flag_dates(rows, published) if dated else rows


def _flag_dates(rows: list[dict[str, Any]], published: list[Any]) -> list[dict[str, Any]]:
    """Set ``date_unverified`` (batch 4 item A6, ``insight_dates.date_unverified``) on each row
    read with its text, its quotes' texts and its item's publication time: over the quotes the
    row carries, which are the ones its reader is shown. A row read without them (a perspective
    take, the enrichers' text-free quotes) is left as it was: the flag cannot be judged from it."""
    from podcast_scraper.insight_dates import date_unverified

    for row, published_at in zip(rows, published):
        quotes = row.get("quotes") or []
        if published_at is _UNREAD or "text" not in row or any("text" not in q for q in quotes):
            continue
        row["date_unverified"] = date_unverified(
            row["text"], [q["text"] for q in quotes], published_at
        )
    return rows


def item_insights(
    conn: Connection,
    item_ids: Sequence[int],
    *,
    viewer: Viewer,
    shown_only: bool = True,
    quote_fields: Optional[Collection[str]] = None,
) -> list[dict[str, Any]]:
    """The insights of these items a surface may see, by item then ``rank`` (the stored display
    order): current, visible and not routed ``drop`` (``graph.insight_shown``, D5.1: a
    ``drop``-tagged insight is no row here, where it was one the surface was to filter, ADR-135).
    Each has
    ``attributed`` (Common's read-time rule, :func:`_attribute`), ``translated_from`` (its first
    translated quote's, as ``gi_view.insights_from_gi`` reads it) and ``quotes``: its supporting
    quotes in ``ord`` order, each with its text, times, segment range, character span, source
    language, and its speaker's canonical id and :func:`shown_label` (one id and one label per
    person, as :func:`item_segments` names a speaker), or
    ``None`` when no speaker is named, and ``mentions``: its ``insight_mentions`` (kinds ``ABOUT``,
    ``MENTIONS_PERSON``, ``MENTIONS_ORG``, ``MENTIONS_OBJECT``) as ``{kind, natural_id, type,
    label}`` of the written entity, by kind then natural id (Common's GI-from-rows builder
    rebuilds the file's edges from them). One statement, the quotes and mentions aggregated per
    insight.

    ``shown_only=False`` is the enrichers' read (plan row 31): every current insight, grounded
    or not and with a quote or not, with its current quotes (``graph.insight_current``,
    ``graph.quote_current``), as the GI file holds them; every serving read keeps the default.
    ``quote_fields`` limits each quote's fields (:func:`_quotes_of`; ``natural_id``,
    ``translated_from``, ``speaker_natural_id`` and ``speaker`` are read here, so a limit keeps
    them)."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return []
    i = fk_free(insights).alias("i")
    insight_rule, quote_rule = (
        (insight_shown, quote_shown) if shown_only else (insight_current, quote_current)
    )
    statement = (
        select(*_insight_columns(i, quote_rule, viewer=viewer, quote_fields=quote_fields))
        .where(i.c.item_id.in_(keys), insight_rule(i, viewer=viewer))
        .order_by(i.c.item_id, i.c.rank, i.c.insight_id)
    )
    return mark_surfaced(_with_attribution(_bulk_rows(conn, statement), dated=shown_only))


#: The insight columns clip scoring reads (Player's reel cold path, ``gi_view.insights_from_gi``
#: and ``app_moments.score_candidates``; Player's list, batch 3 item 40).
CLIP_INSIGHT_COLUMNS = (
    "insight_id",
    "natural_id",
    "item_id",
    "insight_type",
    "salience",
    "routing_tag",
    "surfaceable",
    "grounded",
    "tier",
    "speaker_voice_type",
    "text",
)
#: The quote fields clip scoring reads: the clip's times, its text, its speaker.
CLIP_QUOTE_FIELDS = ("natural_id", "text", "start_ms", "end_ms", "speaker_natural_id", "speaker")


def item_clip_insights(
    conn: Connection, item_ids: Sequence[int], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """:func:`item_insights` with only what clip scoring reads: the shown insights of these items
    in the same order, each with :data:`CLIP_INSIGHT_COLUMNS` and ``attributed``, its shown quotes
    with :data:`CLIP_QUOTE_FIELDS` in ``ord`` order, and its ``ABOUT`` mentions as
    :func:`_mentions_of` packs them without the group's ``canonical_id`` and ``shown_label``:
    ``{kind, natural_id, type, label}`` of the written entity, by natural id. Each value is
    ``item_insights``' own. Player's reel read every
    insight's full quotes and every mention with its group's label for 1,316 items cold, three
    statements of 500 that each hit prod's 5 s cap for corpus_ro (batch 3 item 40)."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return []
    i = fk_free(insights).alias("i")
    found = (
        select(*[i.c[name] for name in CLIP_INSIGHT_COLUMNS], i.c.rank)
        .where(i.c.item_id.in_(keys), insight_shown(i, viewer=viewer))
        .cte("found")
    )
    ids = select(found.c.insight_id)
    ev, sup = fk_free(evidence).alias("ev"), fk_free(insight_support).alias("sup")
    spk, canon = fk_free(entities).alias("spk"), fk_free(entities).alias("canon")
    quote = func.jsonb_build_object(
        *[
            part
            for name, expr in _quote_fields(ev, canon)
            if name in CLIP_QUOTE_FIELDS
            for part in (name, expr)
        ],
        "canonical_natural_id",
        canon.c.natural_id,
    )
    by_quotes = (
        select(
            sup.c.insight_id,
            func.jsonb_agg(aggregate_order_by(quote, sup.c.ord, ev.c.evidence_id)).label("quotes"),
        )
        .select_from(
            sup.join(ev, ev.c.evidence_id == sup.c.evidence_id)
            .outerjoin(spk, spk.c.entity_id == ev.c.speaker_id)
            .outerjoin(canon, canon.c.entity_id == spk.c.canonical_id)
        )
        # quote_shown is quote_current and "supports a shown insight", which the quote's own
        # support row of a found (shown) insight already is: its corpus-wide semi-join cost ~0.3 s.
        .where(sup.c.insight_id.in_(ids), quote_current(ev, viewer=viewer))
        .group_by(sup.c.insight_id)
        .subquery("by_quotes")
    )
    m, w = fk_free(insight_mentions).alias("m"), fk_free(entities).alias("w")
    mention = func.jsonb_build_object(
        "kind", m.c.kind, "natural_id", w.c.natural_id, "type", w.c.type, "label", w.c.label
    )
    by_about = (
        select(
            m.c.insight_id,
            func.jsonb_agg(aggregate_order_by(mention, w.c.natural_id.collate("C"))).label(
                "mentions"
            ),
        )
        .select_from(m.join(w, w.c.entity_id == m.c.entity_id))
        .where(m.c.insight_id.in_(ids), m.c.kind == "ABOUT")
        .group_by(m.c.insight_id)
        .subquery("by_about")
    )
    empty = literal("[]").cast(JSONB)
    statement = (
        select(
            *[found.c[name] for name in CLIP_INSIGHT_COLUMNS],
            func.coalesce(by_quotes.c.quotes, empty).label("quotes"),
            func.coalesce(by_about.c.mentions, empty).label("mentions"),
        )
        .select_from(
            found.outerjoin(by_quotes, by_quotes.c.insight_id == found.c.insight_id).outerjoin(
                by_about, by_about.c.insight_id == found.c.insight_id
            )
        )
        .order_by(found.c.item_id, found.c.rank, found.c.insight_id)
    )
    rows = _rows(conn, statement)
    for row in rows:
        _attribute(row)
    return rows


def shown_insights_among(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """Of these insights, by natural id, the :func:`item_insights` rows (shown, with
    ``attributed``), without reading the rest of their items: an enrichment row names insights,
    not episodes. ``attributed`` is judged on each row's own quotes, so it is ``item_insights``'
    value; ``surfaced`` is not set, as it depends on the item's other insights."""
    keys = _keys([str(n) for n in natural_ids], "insight ids")
    if not keys:
        return []
    i = fk_free(insights).alias("i")
    statement = (
        select(*_insight_columns(i, viewer=viewer))
        .where(i.c.natural_id.in_(keys), insight_shown(i, viewer=viewer))
        .order_by(i.c.item_id, i.c.rank, i.c.insight_id)
    )
    return _with_attribution(_rows(conn, statement))


#: The quotes :func:`canonical_members` returns per member, first by ``ord``.
CANONICAL_QUOTES = 3
#: How many id changes :func:`canonical_successors` follows from an old id.
CANONICAL_CHAIN = 32


def _published_cluster_build() -> Any:
    return (
        select(cluster_builds.c.build_id)
        .where(cluster_builds.c.state == "published")
        .scalar_subquery()
    )


def _canonical_uuid(value: str) -> Optional[str]:
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        return None


def canonical_of(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> dict[str, dict[str, Any]]:
    """The canonical insight of each of these insights in the published cluster build, by the
    insight's natural id (a search hit and an ``item_insights`` row both carry it):
    ``canonical_id`` (its UUID), ``other_episode_count`` (the served items other than
    the asking insight's own that hold a member) and ``show_count`` (those items' distinct
    sources). The counts are read now, so an item unserved since the build drops out. An insight
    in no canonical (a singleton) is absent; its payload carries null and 0. One statement per
    :data:`MAX_KEYS` insights."""
    keys = list(dict.fromkeys(str(n) for n in natural_ids))
    m, o = fk_free(canonical_insight_members).alias("m"), fk_free(canonical_insight_members).alias(
        "o"
    )
    asking, other, ci = (
        fk_free(insights).alias("a"),
        fk_free(insights).alias("oi"),
        fk_free(content_items).alias("ci"),
    )
    k = fk_free(canonical_insight_ids).alias("k")
    elsewhere = and_(other.c.item_id != asking.c.item_id, _served(ci, viewer))
    statement = (
        select(
            asking.c.natural_id,
            cast(k.c.natural_id, Text).label("canonical_id"),
            func.count(distinct(case((elsewhere, ci.c.item_id)))).label("other_episode_count"),
            func.count(distinct(case((elsewhere, ci.c.source_id)))).label("show_count"),
        )
        .select_from(
            m.join(k, k.c.canonical_insight_id == m.c.canonical_insight_id)
            .join(asking, asking.c.insight_id == m.c.insight_id)
            .join(
                o,
                and_(
                    o.c.build_id == m.c.build_id,
                    o.c.canonical_insight_id == m.c.canonical_insight_id,
                ),
            )
            .join(other, other.c.insight_id == o.c.insight_id)
            .join(ci, ci.c.item_id == other.c.item_id)
        )
        .group_by(asking.c.natural_id, k.c.natural_id)
    )
    found: dict[str, dict[str, Any]] = {}
    for start in range(0, len(keys), MAX_KEYS):
        chunk = keys[start : start + MAX_KEYS]
        rows = conn.execute(
            statement.where(
                m.c.build_id == _published_cluster_build(), asking.c.natural_id.in_(chunk)
            )
        ).mappings()
        for row in rows:
            found[str(row["natural_id"])] = {
                "canonical_id": row["canonical_id"],
                "other_episode_count": int(row["other_episode_count"]),
                "show_count": int(row["show_count"]),
            }
    return found


def canonical_members(
    conn: Connection, canonical_id: str, *, viewer: Viewer
) -> Optional[dict[str, Any]]:
    """The canonical insight ``canonical_id`` of the published cluster build, or None when it has
    none or ``viewer`` sees none of its members (RFC-138 §3; database, 2026-12-13: its head named a
    review show's counts and representative, and a 200 beside an unknown id's 404 told that it
    exists): ``canonical_id``, ``insight_type``, ``representative`` (its insight's natural id),
    ``member_count``, ``item_count``, ``speaker_count``, ``publisher_count``,
    ``first_published_at`` and ``last_published_at``, counted now over the members below (the ones
    stored at publish go stale when an item is rolled back or becomes unusable), and ``members``:
    the members :func:`insight_shown` shows on a served item, newest item first, each an
    :func:`item_insights` row (its first :data:`CANONICAL_QUOTES` quotes, ``quote_count`` the
    rest's total) with ``similarity`` and its item's ``item_natural_id``, ``item_slug``,
    ``item_title``, ``item_published_at`` and ``source_title``. Three statements; one when there
    is no such canonical."""
    natural_id = _canonical_uuid(canonical_id)
    if natural_id is None:
        return None
    published = _published_cluster_build()
    c, k, rep = (
        fk_free(canonical_insights).alias("c"),
        fk_free(canonical_insight_ids).alias("k"),
        fk_free(insights).alias("r"),
    )
    head = (
        conn.execute(
            select(
                c.c.canonical_insight_id,
                cast(k.c.natural_id, Text).label("canonical_id"),
                c.c.insight_type,
                rep.c.natural_id.label("representative"),
            )
            .select_from(
                c.join(k, k.c.canonical_insight_id == c.c.canonical_insight_id).join(
                    rep, rep.c.insight_id == c.c.representative_insight_id
                )
            )
            .where(c.c.build_id == published, k.c.natural_id == natural_id)
        )
        .mappings()
        .first()
    )
    if head is None:
        return None
    m, i, ci = (
        fk_free(canonical_insight_members).alias("m"),
        fk_free(insights).alias("i"),
        fk_free(content_items).alias("ci"),
    )
    shown = (
        m.c.build_id == published,
        m.c.canonical_insight_id == head["canonical_insight_id"],
        _served(ci, viewer),
        insight_shown(i, viewer=viewer),
    )
    statement = (
        select(
            *_insight_columns(i, viewer=viewer),
            m.c.similarity,
            ci.c.natural_id.label("item_natural_id"),
            ci.c.slug.label("item_slug"),
            ci.c.title.label("item_title"),
            ci.c.published_at.label("item_published_at"),
            sources.c.title.label("source_title"),
        )
        .select_from(
            m.join(i, i.c.insight_id == m.c.insight_id)
            .join(ci, ci.c.item_id == i.c.item_id)
            .join(sources, sources.c.source_id == ci.c.source_id)
        )
        .where(*shown)
        .order_by(ci.c.published_at.desc().nulls_last(), i.c.insight_id)
    )
    members = _with_attribution(_rows(conn, statement))
    if not members:
        return None
    a = fk_free(insight_attribution).alias("a")
    counted = (
        conn.execute(
            select(
                func.count(distinct(i.c.insight_id)).label("member_count"),
                func.count(distinct(ci.c.item_id)).label("item_count"),
                func.count(distinct(a.c.person_id)).label("speaker_count"),
                func.count(distinct(ci.c.source_id)).label("publisher_count"),
                func.min(ci.c.published_at).label("first_published_at"),
                func.max(ci.c.published_at).label("last_published_at"),
            )
            .select_from(
                m.join(i, i.c.insight_id == m.c.insight_id)
                .join(ci, ci.c.item_id == i.c.item_id)
                .outerjoin(a, a.c.insight_id == m.c.insight_id)
            )
            .where(*shown)
        )
        .mappings()
        .one()
    )
    for member in members:
        member["quote_count"] = len(member["quotes"])
        member["quotes"] = member["quotes"][:CANONICAL_QUOTES]
    out = {key: value for key, value in head.items() if key != "canonical_insight_id"}
    out.update(counted)
    out["members"] = members
    return out


def canonical_successors(conn: Connection, canonical_id: str, *, viewer: Viewer) -> list[str]:
    """The canonical ids of the published cluster build that ``canonical_id`` became through its
    id history (merges and splits, followed up to :data:`CANONICAL_CHAIN` changes), sorted: one for
    a merge, several for a split, none for an unknown id or one whose line ended. Only the ones
    ``viewer`` may see: some member :func:`insight_shown` shows on an item served to it (RFC-138
    §3; database, 2026-12-13), so a split names the public no canonical a show in review alone
    carries. One statement."""
    natural_id = _canonical_uuid(canonical_id)
    if natural_id is None:
        return []
    published = _published_cluster_build()
    h = canonical_insight_id_history
    chain = (
        select(h.c.new_id.label("id"), literal(1).label("depth"))
        .where(h.c.build_id == published, h.c.old_id == natural_id)
        .cte("chain", recursive=True)
    )
    step = fk_free(h).alias("step")
    chain = chain.union(
        select(step.c.new_id, chain.c.depth + 1)
        .select_from(step.join(chain, step.c.old_id == chain.c.id))
        .where(step.c.build_id == published, chain.c.depth < CANONICAL_CHAIN)
    )
    c, k = fk_free(canonical_insights).alias("c"), fk_free(canonical_insight_ids).alias("k")
    m, i, ci = (
        fk_free(canonical_insight_members).alias("m"),
        fk_free(insights).alias("i"),
        fk_free(content_items).alias("ci"),
    )
    seen = exists().where(
        m.c.build_id == published,
        m.c.canonical_insight_id == c.c.canonical_insight_id,
        i.c.insight_id == m.c.insight_id,
        ci.c.item_id == i.c.item_id,
        _served(ci, viewer),
        insight_shown(i, viewer=viewer),
    )
    statement = (
        select(cast(k.c.natural_id, Text).label("id"))
        .distinct()
        .select_from(
            chain.join(k, k.c.natural_id == chain.c.id).join(
                c,
                and_(
                    c.c.canonical_insight_id == k.c.canonical_insight_id,
                    c.c.build_id == published,
                ),
            )
        )
        .where(seen)
        .order_by(text("id"))
    )
    return [str(r) for r in conn.execute(statement).scalars()]


#: Common's ``value_gate.TIER_USEFUL``: the lowest tier GI routes ``surface``.
TIER_USEFUL = 2


def _fallback_ok(row: dict[str, Any]) -> bool:
    tier = row.get("tier")
    return row.get("speaker_voice_type") != "commercial" and (tier is None or tier >= TIER_USEFUL)


def mark_surfaced(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set ``surfaced`` on each of an item's :func:`item_insights` rows (all of them, attributed):
    the insights the episode's Knowledge panel headlines, the one rule (plan row 22) that was
    Common's ``insights_from_gi(unattributed_fallback=True)`` with Player's filter over it. An
    attributed insight is surfaced; an unattributed one only when its item has no attributed one,
    and then never an advert read (``speaker_voice_type`` ``commercial``) nor a tier below
    :data:`TIER_USEFUL`. Every shown insight has a quote, so the fallback's "an attributed insight
    with quotes" is "an attributed insight". Python, not a clause: ``attributed`` is
    :func:`_attribute`'s, judged on the shown label."""
    named = {r["item_id"] for r in rows if r["attributed"]}
    for row in rows:
        row["surfaced"] = row["attributed"] or (row["item_id"] not in named and _fallback_ok(row))
    return rows


def _attribute(row: dict[str, Any]) -> None:
    """Common's read-time rule (gi_view.insights_from_gi, RFC-131 S3), on the rows and judged on
    the canonical person, as everything else about a speaker is: a speaker whose canonical's
    :func:`shown_label` is a raw diarization label (``SPEAKER_07``, ``unknown_guest_1``,
    ``is_raw_speaker_label``) is no speaker; a ``SPEAKER_07`` written id joined to a named person
    is that person, a role word such as "Host" is a name, and so is an episode-scoped person with a
    real name (``person:unresolved-ilya-...``, "Ilya"), as in Common's rule. An insight is
    unattributed when GI routed it ``connect`` (the rule ``insights.surfaceable`` stored: false on
    exactly the ``connect`` rows, null on the others, 34,833 of 159,703 on snapshot-prod-20261127),
    or when no quote names a speaker and at least one carries a raw label. Common reads
    ``attributed`` and does not recompute it.

    The question here is "is the speaker named?", not "is this a corpus-identified person?": an
    episode-scoped "Ilya" is named, so the quote is attributed to them. The projections ask the
    other question (``entities.placeholder``: for corpus rankings, an episode-scoped placeholder
    by id is excluded). The two differ on purpose."""
    named = raw = 0
    for quote in row["quotes"]:
        quote.pop("canonical_natural_id")
        label = quote["speaker"]
        if is_raw_speaker_label(label):
            quote["speaker"], quote["speaker_natural_id"] = None, None
            raw += 1
        elif label is not None:
            named += 1
    row["attributed"] = row["routing_tag"] != "connect" and not (named == 0 and raw > 0)


def person_items(
    conn: Connection,
    natural_id: str,
    *,
    roles: Optional[Collection[str]] = None,
    after: Optional[Cursor] = None,
    limit: int = 50,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """The served items this person takes part in (``person_roles``: host, guest), newest first,
    after ``after``, of ``roles`` when given. As :func:`entity_items`, the written id resolves to
    every member of its canonical and an item is listed once."""
    conditions = [person_roles.c.person_id.in_(_members(natural_id))]
    if roles is not None:
        conditions.append(person_roles.c.role.in_(sorted(roles)))
    taking_part = select(person_roles.c.item_id).where(and_(*conditions))
    return _page(conn, [content_items.c.item_id.in_(taking_part)], after, limit, viewer=viewer)


def top_persons(conn: Connection, limit: int = 20) -> dict[str, Any]:
    """persons/top from the published projections build (``person_rankings``, CRFC-005 §5): the
    first ``limit`` ranked people in rank order, each with its written id, its
    :func:`shown_label`, ``items``,
    ``insights`` and ``top_topics`` (its topics' written ids in rank order), and ``total``, how
    many the build ranked. ``graph_build_id`` is the build read: ``None`` before the first one is
    published, when nobody is ranked. One statement."""
    if not 1 <= limit <= MAX_TOP_PERSONS:
        raise ValueError(f"limit {limit} is not between 1 and {MAX_TOP_PERSONS}")
    built = (
        select(projection_builds.c.build_id)
        .where(projection_builds.c.state == "published")
        .scalar_subquery()
    )
    pr, person, topic = (
        fk_free(person_rankings).alias("pr"),
        fk_free(entities).alias("p"),
        fk_free(entities).alias("t"),
    )
    listed = (
        func.unnest(pr.c.top_topic_ids)
        .table_valued("topic_id", with_ordinality="n")
        .render_derived()
    )
    top_topics = (
        select(
            func.coalesce(
                func.array_agg(aggregate_order_by(topic.c.natural_id, listed.c.n)),
                cast(literal([], ARRAY(Text)), ARRAY(Text)),
            )
        )
        .select_from(listed.join(topic, topic.c.entity_id == listed.c.topic_id))
        .scalar_subquery()
    )
    ranked = (
        select(
            person.c.natural_id,
            _shown_label_of(person).label("label"),
            pr.c["items"],
            pr.c.insights,
            pr.c.rank,
            top_topics.label("top_topics"),
            func.count().over().label("total"),
        )
        .select_from(pr.join(person, person.c.entity_id == pr.c.entity_id))
        .where(pr.c.build_id == built)
        .order_by(pr.c.rank)
        .limit(limit)
        .subquery("ranked")
    )
    build = select(built.label("graph_build_id")).subquery("build")
    statement = (
        select(build.c.graph_build_id, *[c for c in ranked.c])
        .select_from(build.outerjoin(ranked, true()))
        .order_by(ranked.c.rank)
    )
    rows = _rows(conn, statement)
    persons = [
        {k: v for k, v in row.items() if k not in ("graph_build_id", "total")}
        for row in rows
        if row["natural_id"] is not None
    ]
    return {
        "graph_build_id": rows[0]["graph_build_id"],
        "total": rows[0]["total"] or 0,
        "persons": persons,
    }


#: The transcript variants a segment read takes (``documents_variant_check``).
VARIANTS = ("raw", "cleaned", "adfree", "en")

SEGMENT_COLUMNS = (
    "item_id",
    "seq",
    "start_ms",
    "end_ms",
    "text",
    "speaker",
    "speaker_label",
    "voice_type",
    "speaker_role",
    "source_segment_id",
)


def served_variants_of(
    conn: Connection, keys: list[int], kind: str = "transcript"
) -> dict[int, tuple[Any, dict[str, int]]]:
    """Per item of ``keys``, ``(language, {variant: document_id})``: the item's language and each
    variant of its served document of ``kind`` (the document nothing supersedes; of two, the higher
    version, as ``corpus_documents.served_document`` takes), one statement for all of them. An item
    with no such document is absent. A caller picks a variant per item with
    :func:`variant_for` ``(purpose, variants, language)``, as :func:`served_variant` does for one
    item and :func:`item_segments` for many; Player's highlights re-anchor batches the same way
    (database's review R9)."""
    d, newer = fk_free(documents).alias("d"), fk_free(documents).alias("newer")
    statement = (
        select(d.c.item_id, content_items.c.language, d.c.variant, d.c.document_id)
        .join(content_items, content_items.c.item_id == d.c.item_id)
        .where(
            d.c.item_id.in_(keys),
            d.c.kind == kind,
            ~select(newer.c.document_id)
            .where(newer.c.item_id == d.c.item_id, newer.c.supersedes_id == d.c.document_id)
            .exists(),
        )
        .order_by(d.c.item_id, d.c.variant, d.c.version)
    )
    out: dict[int, tuple[Any, dict[str, int]]] = {}
    for item_id, language, variant, document_id in conn.execute(statement).all():
        out.setdefault(item_id, (language, {}))[1][variant] = document_id
    return out


#: The name Player called before R9; kept until its callers move to :func:`served_variants_of`.
_served_variants_of = served_variants_of


def served_variant(
    conn: Connection, item_id: int, purpose: str, kind: str = "transcript"
) -> Optional[str]:
    """The variant of the item's served document of ``kind`` a reader of ``purpose`` takes
    (:func:`variant_for` over the variants it has, :data:`READING` for what a listener reads),
    or None when it has none that purpose can use."""
    if purpose not in PURPOSES:
        raise ValueError(f"purpose {purpose!r} is not one of {PURPOSES}")
    language, served = served_variants_of(conn, [item_id], kind).get(item_id, (None, {}))
    return variant_for(purpose, served, language)


def item_segments(
    conn: Connection,
    item_ids: Sequence[int],
    variant: Optional[str] = None,
    *,
    purpose: str = ANALYSIS,
    kind: str = "transcript",
    ms_windows: Optional[Mapping[int, Sequence[Tuple[int, int]]]] = None,
) -> list[dict[str, Any]]:
    """The segments of each item's served transcript (the document nothing supersedes), by item
    then ``seq``: :data:`SEGMENT_COLUMNS`, where ``speaker`` is the canonical natural id of the
    segment's speaker (null when it has none). With ``variant``, that variant's document, one
    statement (a translated item's source-language text is ``raw``, its English ``en``). Without
    one, each item's document is the variant :func:`variant_for` names for ``purpose`` (``analysis``
    by default) among those it has, resolved per item, two statements. An item with no such
    document has no rows. ``kind`` ``article`` reads a news item's body instead, one segment a
    paragraph (``document_cut.paragraph_cuts``), untimed and with no speaker.

    With ``ms_windows`` (item id to ``(lo_ms, hi_ms)`` windows), only the segments that overlap
    one of their item's windows (``end_ms > lo and start_ms < hi``): a search hit timed without
    its whole transcript (Player's row 6). An item the mapping does not name, or names with no
    window, has no rows, and an untimed segment overlaps nothing. The same statements."""
    if kind not in document_kinds():
        raise ValueError(f"kind {kind!r} is not one of {sorted(document_kinds())}")
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} is not one of {VARIANTS}")
    if variant is None and purpose not in PURPOSES:
        raise ValueError(f"purpose {purpose!r} is not one of {PURPOSES}")
    keys = _keys(item_ids, "item ids")
    windows: list[tuple[int, int, int]] = []
    if ms_windows is not None:
        windows = [(int(i), int(lo), int(hi)) for i in keys for lo, hi in ms_windows.get(i) or ()]
        keys = sorted({i for i, _, _ in windows})
    if not keys:
        return []
    d, newer, s = (
        fk_free(documents).alias("d"),
        fk_free(documents).alias("newer"),
        fk_free(segments).alias("s"),
    )
    e, k = fk_free(entities).alias("e"), fk_free(entities).alias("k")
    if variant is not None:
        which = [
            d.c.item_id.in_(keys),
            d.c.kind == kind,
            d.c.variant == variant,
            ~select(newer.c.document_id)
            .where(newer.c.item_id == d.c.item_id, newer.c.supersedes_id == d.c.document_id)
            .exists(),
        ]
    else:
        chosen = []
        for language, served in served_variants_of(conn, keys, kind).values():
            picked = variant_for(purpose, served, language)
            if picked is not None:
                chosen.append(served[picked])
        if not chosen:
            return []
        which = [d.c.document_id.in_(chosen)]
    if windows:
        w = values(
            column("item_id", BigInteger),
            column("lo", BigInteger),
            column("hi", BigInteger),
            name="w",
        ).data(windows)
        which.append(
            exists().where(w.c.item_id == s.c.item_id, s.c.end_ms > w.c.lo, s.c.start_ms < w.c.hi)
        )
    statement = (
        select(
            s.c.item_id,
            s.c.seq,
            s.c.start_ms,
            s.c.end_ms,
            s.c.text,
            k.c.natural_id.label("speaker"),
            s.c.speaker_label,
            s.c.voice_type,
            s.c.speaker_role,
            s.c.source_segment_id,
        )
        .select_from(
            d.join(s, and_(s.c.item_id == d.c.item_id, s.c.document_id == d.c.document_id))
            .outerjoin(e, e.c.entity_id == s.c.speaker_id)
            .outerjoin(k, k.c.entity_id == e.c.canonical_id)
        )
        .where(s.c.item_id.in_(keys), *which)
        .order_by(s.c.item_id, s.c.seq)
    )
    return _rows(conn, statement)


def _media_url(c: Any) -> Any:
    return c.c.type_attrs["media_url"].astext


def audio_sync_inputs(conn: Connection, item_ids: Sequence[int]) -> list[dict[str, Any]]:
    """What audio sync's ``drift-check`` and ``build-maps`` read of these items (any served):
    ``natural_id``, ``external_item_id``, the stream's ``media_url`` and ``asr_duration_s``, the
    transcribed audio's length from the ``asr`` sidecar's provenance (its body, when it has no
    ``provenance``, as the file is read), null without one. The timeline is
    :func:`item_segments`. One statement, by item id; unknown ids are left out."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return []
    c, asr = content_items, fk_free(item_sidecars).alias("asr")
    duration = case(
        (asr.c.body.has_key("provenance"), asr.c.body["provenance"]["source_audio_duration_s"]),
        else_=asr.c.body["source_audio_duration_s"],
    )
    statement = (
        select(
            c.c.item_id,
            c.c.natural_id,
            c.c.external_item_id,
            _media_url(c).label("media_url"),
            duration.label("asr_duration_s"),
        )
        .select_from(c.outerjoin(asr, and_(asr.c.item_id == c.c.item_id, asr.c.kind == "asr")))
        .where(c.c.item_id.in_(keys))
        .order_by(c.c.item_id)
    )
    return [
        {**r, "asr_duration_s": None if r["asr_duration_s"] is None else float(r["asr_duration_s"])}
        for r in _rows(conn, statement)
    ]


def items_without_audioref(conn: Connection, *, viewer: Viewer) -> list[dict[str, Any]]:
    """The audio reference backfill's selection (docs/wip/AUDIO-SYNC-ON-ROWS.md): the served
    podcast items with a stream (``media_url``) and no ``item``/``audioref`` asset row, by item
    id. Each with ``natural_id`` (the run's lookup key), ``external_item_id``, ``has_guid`` (that
    id is the feed's GUID: ``generate_episode_id`` makes the GUID the episode id, so both ids are
    the GUID, and only an item with none carries its ``sha256:`` fallback), ``media_url`` and
    ``has_segments`` (any segment row). A pass that stores a reference is not selected again.
    One statement."""
    c = content_items
    media = _media_url(c)
    reference = (
        select(assets.c.asset_id)
        .where(
            assets.c.owner_kind == "item",
            assets.c.owner_id == c.c.item_id,
            assets.c.role == "audioref",
        )
        .exists()
    )
    has_segments = select(segments.c.item_id).where(segments.c.item_id == c.c.item_id).exists()
    statement = (
        select(
            c.c.item_id,
            c.c.natural_id,
            c.c.external_item_id,
            c.c.external_item_id.notlike("sha256:%").label("has_guid"),
            media.label("media_url"),
            has_segments.label("has_segments"),
        )
        .where(
            _served(c, viewer),
            c.c.content_type.in_(sorted(PODCAST_ONLY)),
            func.coalesce(media, "") != "",
            ~reference,
        )
        .order_by(c.c.item_id)
    )
    return _rows(conn, statement)


def item_sidecars_of(
    conn: Connection, item_ids: Sequence[int], kinds: Collection[str]
) -> list[dict[str, Any]]:
    """The ``item_sidecars`` rows (``item_id``, ``kind``, ``body``, ``updated_at``) of these
    items and kinds; a missing one is left out. One statement."""
    keys = _keys(item_ids, "item ids")
    wanted = sorted(set(kinds))
    if not keys or not wanted:
        return []
    return _rows(
        conn,
        select(
            item_sidecars.c.item_id,
            item_sidecars.c.kind,
            item_sidecars.c.body,
            item_sidecars.c.updated_at,
        )
        .where(item_sidecars.c.item_id.in_(keys), item_sidecars.c.kind.in_(wanted))
        .order_by(item_sidecars.c.item_id, item_sidecars.c.kind.collate("C")),
    )


def _feed_speaker_diagnostics(raw_feed_id: str, *columns: Any, viewer: Viewer) -> Any:
    """``columns`` over the served items of the source with this ``raw_feed_id`` joined to their
    ``speaker_diagnostics`` sidecars."""
    c = content_items
    return (
        select(*columns)
        .select_from(c)
        .join(sources, sources.c.source_id == c.c.source_id)
        .join(
            item_sidecars,
            and_(
                item_sidecars.c.item_id == c.c.item_id,
                item_sidecars.c.kind == "speaker_diagnostics",
            ),
        )
        .where(sources.c.raw_feed_id == raw_feed_id, _served(c, viewer))
    )


def feed_speaker_diagnostics(
    conn: Connection, raw_feed_id: str, *, viewer: Viewer
) -> list[dict[str, Any]]:
    """Each served item of the source with this ``raw_feed_id`` that has a
    ``speaker_diagnostics`` sidecar: its ``natural_id`` (the episode id) and the sidecar ``body``,
    by natural id. What Common's diarization reads from a feed's sibling episodes on rows. One
    statement."""
    c = content_items
    statement = _feed_speaker_diagnostics(
        raw_feed_id, c.c.natural_id, item_sidecars.c.body, viewer=viewer
    )
    return _rows(conn, statement.order_by(c.c.natural_id))


def feed_speaker_diagnostics_stamp(conn: Connection, raw_feed_id: str, *, viewer: Viewer) -> str:
    """A stamp of what :func:`feed_speaker_diagnostics` returns, reading no body: the md5 of each
    row's item and sidecar ``updated_at``, so it moves when one is rewritten (whatever its
    ``updated_at``: a sync that began first and committed last), added or removed. ``""`` for a
    feed with none. The key Common's feed cache reads per episode. One statement."""
    entry = func.concat(item_sidecars.c.item_id, ":", item_sidecars.c.updated_at)
    stamp = func.md5(func.string_agg(entry, aggregate_order_by(literal(","), entry)))
    found = conn.execute(
        _feed_speaker_diagnostics(raw_feed_id, stamp, viewer=viewer)
    ).scalar_one_or_none()
    return str(found or "")


def feed_served_episode_ids(conn: Connection, raw_feed_id: str, *, viewer: Viewer) -> list[str]:
    """The natural ids (episode ids) of the served items of the source with this
    ``raw_feed_id``, sorted: what a reprocess on rows checks the records on disk against. One
    statement."""
    c = content_items
    statement = (
        select(c.c.natural_id)
        .join(sources, sources.c.source_id == c.c.source_id)
        .where(sources.c.raw_feed_id == raw_feed_id, _served(c, viewer))
        .order_by(c.c.natural_id)
    )
    return [str(natural_id) for natural_id in conn.execute(statement).scalars()]


def revision(conn: Connection) -> int:
    """The corpus revision, bumped last in every content transaction: the cache token a reader
    keys on in place of file times (0 before the first write). One statement."""
    found = conn.execute(select(corpus_revision.c.revision)).scalar_one_or_none()
    return int(found or 0)


def corpus_table_sizes(conn: Connection) -> list[tuple[str, int]]:
    """Each corpus table's footprint in bytes, with its indexes and TOAST, largest first, then
    by name. A partitioned table holds nothing itself: it is the sum of its partitions, which are
    not listed apart. One statement."""
    sizes = conn.execute(
        text(
            "SELECT c.relname, CASE WHEN c.relkind = 'p' THEN (SELECT"
            " coalesce(sum(pg_total_relation_size(t.relid)), 0)"
            " FROM pg_partition_tree(c.oid) t WHERE t.isleaf)"
            " ELSE pg_total_relation_size(c.oid) END AS bytes FROM pg_class c"
            " JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = :schema AND c.relkind IN ('r', 'p') AND NOT c.relispartition"
            " ORDER BY bytes DESC, c.relname"
        ),
        {"schema": CORPUS_SCHEMA},
    ).all()
    return [(str(name), int(size)) for name, size in sizes]


def corpus_meta_values(conn: Connection, keys: Collection[str]) -> dict[str, dict[str, Any]]:
    """The ``corpus_meta`` rows of these keys (``interest_index``, ``corpus_manifest``,
    ``ad_signatures``, ...), key to ``value`` and ``updated_at``; a missing key is left out.
    ``updated_at`` is the reader's cache token for that document. One statement."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    rows = conn.execute(
        select(corpus_meta.c.key, corpus_meta.c.value, corpus_meta.c.updated_at).where(
            corpus_meta.c.key.in_(wanted)
        )
    ).mappings()
    return {r["key"]: {"value": r["value"], "updated_at": r["updated_at"]} for r in rows}


_ENRICHMENT = (
    enrichment_outputs.c.enricher_id,
    enrichment_builds.c.enricher_version,
    enrichment_builds.c.computed_at,
    enrichment_outputs.c.output,
)


def _published_outputs(scope: str) -> Any:
    return (
        select(*_ENRICHMENT)
        .select_from(
            enrichment_outputs.join(
                enrichment_builds, enrichment_builds.c.build_id == enrichment_outputs.c.build_id
            )
        )
        .where(enrichment_builds.c.state == "published", enrichment_outputs.c.scope == scope)
    )


def corpus_enrichments(
    conn: Connection, enricher_ids: Optional[Collection[str]] = None
) -> list[dict[str, Any]]:
    """The corpus output of each enricher's published build (``enricher_id``,
    ``enricher_version``, ``computed_at``, ``output``), of these enrichers or, with ``None``,
    of every one, by enricher id. The parts read per entity or per pair are not in ``output``:
    :func:`entity_enrichments`, :func:`entity_pairs_of`. One statement."""
    statement = _published_outputs("corpus").order_by(enrichment_outputs.c.enricher_id)
    if enricher_ids is not None:
        wanted = sorted(set(enricher_ids))
        if not wanted:
            return []
        statement = statement.where(enrichment_outputs.c.enricher_id.in_(wanted))
    return _rows(conn, statement)


def item_enrichments(
    conn: Connection, item_ids: Sequence[int], enricher_ids: Collection[str]
) -> list[dict[str, Any]]:
    """The per-item outputs (``insight_density``, ``insight_sentiment``, ...) of these items
    and enrichers from each enricher's published build: ``item_id`` with the columns of
    :func:`corpus_enrichments`, by item then enricher. One statement."""
    keys = _keys(item_ids, "item ids")
    wanted = sorted(set(enricher_ids))
    if not keys or not wanted:
        return []
    statement = (
        _published_outputs("episode")
        .add_columns(enrichment_outputs.c.item_id)
        .where(
            enrichment_outputs.c.item_id.in_(keys),
            enrichment_outputs.c.enricher_id.in_(wanted),
        )
        .order_by(enrichment_outputs.c.item_id, enrichment_outputs.c.enricher_id.collate("C"))
    )
    return _rows(conn, statement)


def entity_enrichments(
    conn: Connection, enricher_id: str, natural_ids: Optional[Sequence[str]]
) -> list[dict[str, Any]]:
    """One enricher's per-entity outputs (``person_web``'s person, ``org_web``'s org,
    ``temporal_velocity``'s topic) from its published build, read by canonical group (plan row 22,
    seam review H3: enrichers wrote some under an alias's written id). For these entities, each as
    ``natural_id`` (the id asked) with the columns of :func:`corpus_enrichments`: the output of the
    asked entity, else of its canonical, else of the group's member first by natural id. With
    ``None``, one row per canonical that has an output in its group, ``natural_id`` the
    canonical's, chosen the same way. An entity whose group has no output is left out. One
    statement."""
    asked, member = fk_free(entities).alias("asked"), fk_free(entities).alias("member")
    o = enrichment_outputs
    base = _published_outputs("entity").where(o.c.enricher_id == enricher_id)
    if natural_ids is None:
        canon = asked
        statement = (
            base.add_columns(canon.c.natural_id.label("natural_id"))
            .join(member, member.c.entity_id == o.c.entity_id)
            .join(canon, canon.c.entity_id == member.c.canonical_id)
            .ext(distinct_on(canon.c.natural_id.collate("C")))
            .order_by(
                canon.c.natural_id.collate("C"),
                (member.c.entity_id == canon.c.entity_id).desc(),
                member.c.natural_id.collate("C"),
            )
        )
        return _rows(conn, statement)
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    statement = (
        base.add_columns(asked.c.natural_id.label("natural_id"))
        .join(member, member.c.entity_id == o.c.entity_id)
        .join(asked, asked.c.canonical_id == member.c.canonical_id)
        .where(asked.c.natural_id.in_(keys))
        .ext(distinct_on(asked.c.natural_id.collate("C")))
        .order_by(
            asked.c.natural_id.collate("C"),
            (member.c.entity_id == asked.c.entity_id).desc(),
            (member.c.entity_id == asked.c.canonical_id).desc(),
            member.c.natural_id.collate("C"),
        )
    )
    return _rows(conn, statement)


def written_pairs(
    conn: Connection, enricher_id: str, natural_ids: Optional[Sequence[str]] = None
) -> list[dict[str, Any]]:
    """One enricher's pairs from its published build as it wrote them, in its order: ``a`` and
    ``b`` (written natural ids, in the written orientation), ``score`` and ``detail``, and the
    canonicals' natural ids ``canonical_a`` and ``canonical_b``. A pair is stored once with
    ``a < b`` by entity id; ``detail.swapped`` restores the orientation and is dropped here. The
    file-shaped envelope (``enrichment_envelopes``) reads this; a surface reads
    :func:`entity_pairs_of`. With ``natural_ids``, only the pairs that touch the canonical group
    of one of them. One statement."""
    a, b = fk_free(entities).alias("a"), fk_free(entities).alias("b")
    ca, cb = fk_free(entities).alias("ca"), fk_free(entities).alias("cb")
    statement = (
        select(
            a.c.natural_id.label("a"),
            b.c.natural_id.label("b"),
            ca.c.natural_id.label("canonical_a"),
            cb.c.natural_id.label("canonical_b"),
            entity_pairs.c.score,
            entity_pairs.c.detail,
        )
        .select_from(
            entity_pairs.join(
                enrichment_builds, enrichment_builds.c.build_id == entity_pairs.c.build_id
            )
            .join(a, a.c.entity_id == entity_pairs.c.a)
            .join(b, b.c.entity_id == entity_pairs.c.b)
            .join(ca, ca.c.entity_id == a.c.canonical_id)
            .join(cb, cb.c.entity_id == b.c.canonical_id)
        )
        .where(
            enrichment_builds.c.state == "published",
            entity_pairs.c.enricher_id == enricher_id,
        )
        .order_by(entity_pairs.c.position, a.c.natural_id.collate("C"), b.c.natural_id.collate("C"))
    )
    if natural_ids is not None:
        keys = _keys(natural_ids, "natural ids")
        if not keys:
            return []
        groups = select(entities.c.canonical_id).where(entities.c.natural_id.in_(keys))
        statement = statement.where(or_(ca.c.entity_id.in_(groups), cb.c.entity_id.in_(groups)))
    out = []
    for row in _rows(conn, statement):
        detail = dict(row["detail"] or {})
        if detail.pop("swapped", False):
            row["a"], row["b"] = row["b"], row["a"]
            row["canonical_a"], row["canonical_b"] = row["canonical_b"], row["canonical_a"]
        out.append({**row, "detail": detail})
    return out


def entity_pairs_of(
    conn: Connection, enricher_id: str, natural_ids: Optional[Sequence[str]] = None
) -> list[dict[str, Any]]:
    """One enricher's pairs from its published build by canonical group (plan row 22, seam
    review H3), all of them or those that touch the group of any of these entities, in the
    enricher's order: ``a`` and ``b`` (the canonicals' natural ids, in the written orientation),
    ``score`` and ``detail`` (the pair's other keys). Two canonicals are one pair, the first the
    enricher listed under any of their members' ids; a pair inside one group is none. One
    statement."""
    seen: set[frozenset[str]] = set()
    out = []
    for row in written_pairs(conn, enricher_id, natural_ids):
        x, y = row["canonical_a"], row["canonical_b"]
        if x == y or frozenset((x, y)) in seen:
            continue
        seen.add(frozenset((x, y)))
        out.append({"a": x, "b": y, "score": row["score"], "detail": row["detail"]})
    return out


#: The corpus outputs whose list rows a caller filters by entity: enricher id to the list's key
#: and the keys that name an entity in a row. Fixed here; no caller names a key.
CORPUS_LISTS = {"topic_consensus": ("consensus", ("person_a_id", "person_b_id"))}


def corpus_list_rows(
    conn: Connection, enricher_id: str, natural_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """The rows of one enricher's published corpus output list (:data:`CORPUS_LISTS`) that name
    any of these entities (written ids) under one of its entity keys, in the file's order, each as
    ``row``. Written ids, not canonicals: a caller that merges a person's members passes them all
    and turns each row. One statement."""
    if enricher_id not in CORPUS_LISTS:
        raise ValueError(f"{enricher_id!r} has no list read by entity")
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    list_key, id_keys = CORPUS_LISTS[enricher_id]
    listed = enrichment_outputs.c.output[list_key]
    array = case((func.jsonb_typeof(listed) == "array", listed), else_=literal([], JSONB))
    elements = (
        func.jsonb_array_elements(array)
        .table_valued(column("value", JSONB), with_ordinality="ordinality")
        .lateral("element")
    )
    statement = (
        _published_outputs("corpus")
        .with_only_columns(elements.c.value.label("row"))
        .join(elements, true())
        .where(
            enrichment_outputs.c.enricher_id == enricher_id,
            or_(*[elements.c.value[k].astext.in_(keys) for k in id_keys]),
        )
        .order_by(elements.c.ordinality)
    )
    return _rows(conn, statement)


#: The cluster kinds whose members are topics.
TOPIC_CLUSTER_KINDS = ("theme", "storyline", "super_theme")


def _published_build() -> Any:
    return (
        select(cluster_builds.c.build_id)
        .where(cluster_builds.c.state == "published")
        .scalar_subquery()
    )


def _clusters(
    conn: Connection, kind: str, chosen: Any, shown: bool = True, *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The published build's clusters of ``kind`` whose cluster id is in ``chosen`` (``None``:
    all), each with its members; ``shown`` applies the L3 read-time rules (plan row 30) that
    :func:`clusters_of_kind` documents. Two statements, three for shown themes and storylines."""
    if kind not in TOPIC_CLUSTER_KINDS:
        raise ValueError(f"{kind!r} is not one of {TOPIC_CLUSTER_KINDS}")
    if shown and kind == "super_theme":
        return []  # P3: not served until redesigned
    build = _published_build()
    own, parent = fk_free(cluster_ids).alias("own"), fk_free(cluster_ids).alias("parent")
    anchor, anchor_canon = fk_free(entities).alias("anchor"), fk_free(entities).alias(
        "anchor_canon"
    )
    child = fk_free(clusters).alias("child")
    children = (
        select(func.count())
        .where(child.c.build_id == clusters.c.build_id, child.c.parent_id == clusters.c.cluster_id)
        .scalar_subquery()
    )
    where = [clusters.c.build_id == build, clusters.c.kind == kind]
    if chosen is not None:
        where.append(clusters.c.cluster_id.in_(chosen))
    statement = (
        select(
            clusters.c.cluster_id,
            own.c.natural_id,
            clusters.c.label,
            # M2: the file stores 0 for a super theme; its children are its members.
            case(
                (
                    and_(
                        clusters.c.kind == "super_theme",
                        func.coalesce(clusters.c.member_count, 0) == 0,
                    ),
                    children,
                ),
                else_=clusters.c.member_count,
            ).label("member_count"),
            clusters.c.state,
            clusters.c.aliases,
            clusters.c.created_at,
            clusters.c.last_active_at,
            anchor.c.natural_id.label("anchor"),
            anchor.c.canonical_id.label("anchor_canonical"),
            _shown_label_of(anchor_canon).label("anchor_label"),
            parent.c.natural_id.label("parent"),
            clusters.c.detail,
            _proposals_from().label("proposals_from"),
        )
        .select_from(
            clusters.join(own, own.c.cluster_id == clusters.c.cluster_id)
            .outerjoin(parent, parent.c.cluster_id == clusters.c.parent_id)
            .outerjoin(anchor, anchor.c.entity_id == clusters.c.anchor_entity_id)
            .outerjoin(anchor_canon, anchor_canon.c.entity_id == anchor.c.canonical_id)
        )
        .where(and_(*where))
        # The file's order (the enricher's ranking), then the id for rows written before it.
        .order_by(clusters.c.position, own.c.natural_id.collate("C"))
    )
    found = _rows(conn, statement)
    if not viewer.sees_review:
        # An id spelling a name only unseen items carry is that name (database's ruling (a)).
        unnamed = clusters_named_for_unseen(conn, viewer=viewer)
        found = [row for row in found if row["natural_id"] not in unnamed]
    if not found:
        return []
    by_id = {row.pop("cluster_id"): row for row in found}
    canon = fk_free(entities).alias("canon")
    members = select(
        cluster_members.c.cluster_id,
        entities.c.natural_id.label("topic_id"),
        _shown_label_of(canon).label("label"),
        cluster_members.c.is_anchor,
        cluster_members.c.lift_to_cluster,
        cluster_members.c.strength,
        canon.c.entity_id.label("canonical"),
    ).select_from(
        cluster_members.join(entities, entities.c.entity_id == cluster_members.c.entity_id).join(
            canon, canon.c.entity_id == entities.c.canonical_id
        )
    )
    member_where = [
        cluster_members.c.build_id == build,
        cluster_members.c.cluster_id.in_(sorted(by_id)),
    ]
    if shown:
        member_where += [~entities.c.filler, ~canon.c.filler]  # M5
    rows = _rows(
        conn,
        members.where(*member_where).order_by(
            cluster_members.c.cluster_id,
            cluster_members.c.position.asc().nulls_last(),
            entities.c.natural_id.collate("C"),
        ),
    )
    for row in by_id.values():
        row["detail"] = dict(row["detail"] or {})
        row["member_items"] = row["detail"].pop("member_items", None) or {}
        row["members"] = []
        row["canonicals"] = []
    named_hidden, unserved, published = _named_items(conn, by_id.values())
    hidden = set() if viewer.sees_review else named_hidden
    for row in by_id.values():
        own = row["detail"].get("episode_ids")
        # An episode storyline's own episodes (CRFC-009), read before the detail is cut to the keys
        # a viewer is given; P4 serves them in an episodes build.
        row["own_episodes"] = (
            [(str(i), published.get(str(i))) for i in own if str(i) not in hidden | unserved]
            if isinstance(own, list)
            else None
        )
        # A news item that is not served is no viewer's: the admin's detail keeps its other keys.
        row["detail"] = _detail_without(
            row["detail"], hidden | unserved, all_keys=viewer.sees_review
        )
    for m in rows:
        cluster = by_id[m.pop("cluster_id")]
        lists = cluster["member_items"].get(m["topic_id"]) or {}
        gone = hidden | unserved
        m["episode_ids"] = [i for i in lists.get("episode_ids") or [] if i not in gone]
        m["news_item_ids"] = [i for i in lists.get("news_item_ids") or [] if i not in gone]
        cluster["canonicals"].append(m.pop("canonical"))
        cluster["members"].append(m)
    if shown:
        found = _shown_clusters(conn, kind, found, viewer=viewer)
    for row in found:
        for key in (
            "member_items",
            "canonicals",
            "anchor_canonical",
            "anchor_label",
            "own_episodes",
            "proposals_from",
        ):
            row.pop(key, None)
    return found


def _named_items(
    conn: Connection, found: Collection[dict[str, Any]]
) -> tuple[set[str], set[str], dict[str, Any]]:
    """Of the items the clusters' stored member lists name, ``(not public, not served, published
    at)``: the first are the ones whose audience is not public (RFC-138 §3), the second the ones
    whose row says they are not served now (every audience: :func:`_reach`'s rule), the third each
    one's ``published_at``. The lists are the enricher's, kept as written, so an item an operator
    rolled back (corpus_0050) or that became unusable since the build is in them until the next one.
    An id no item row has is kept, as before: the lists name the files' ids, and only a row can say
    an item is not served."""
    named = {
        str(i)
        for row in found
        for lists in row["member_items"].values()
        for key in ("episode_ids", "news_item_ids")
        for i in lists.get(key) or []
    }
    named |= {str(i) for row in found for i in _detail_item_ids(row["detail"])}
    if not named:
        return set(), set(), {}
    statement = select(
        content_items.c.natural_id,
        content_items.c.audience,
        _served(content_items, Viewer.ADMIN),
        content_items.c.published_at,
    ).where(content_items.c.natural_id == any_(literal(sorted(named), ARRAY(Text))))
    hidden: set[str] = set()
    unserved: set[str] = set()
    published: dict[str, Any] = {}
    for natural_id, audience, is_served, published_at in conn.execute(statement):
        if audience != "public":
            hidden.add(str(natural_id))
        if not is_served:
            unserved.add(str(natural_id))
        published[str(natural_id)] = published_at
    return hidden, unserved, published


def _detail_item_ids(detail: dict[str, Any]) -> list[str]:
    """The item ids a cluster's ``detail`` names: a theme's ``news_members``' ``news_item_ids``,
    a storyline's ``news_scores`` keys and an episode storyline's own ``episode_ids``."""
    news_members = detail.get("news_members") or []
    ids = [
        str(i) for m in news_members if isinstance(m, dict) for i in m.get("news_item_ids") or []
    ]
    own = detail.get("episode_ids")
    ids += [str(i) for i in own] if isinstance(own, list) else []
    return ids + [str(k) for k in (detail.get("news_scores") or {})]


#: The storylines document as the importer keys it in a build's ``stats``.
_STORYLINES_DOCUMENT = "enrichments/topic_theme_clusters.json"


def storylines_proposed_from(conn: Connection) -> str:
    """How the published build formed its storylines (CRFC-009): ``topics``, ``themes`` or
    ``episodes``; ``topics`` with no published build. One statement."""
    mode = conn.execute(
        select(cluster_builds.c.stats[_STORYLINES_DOCUMENT]["proposals_from"].astext).where(
            cluster_builds.c.build_id == _published_build()
        )
    ).scalar()
    return str(mode) if mode else "topics"


def _proposals_from() -> Any:
    """The published build's storyline mode, ``proposals_from`` (CRFC-009): ``topics`` when the
    document does not say, as the enricher writes it only when it is another."""
    return (
        select(
            func.coalesce(
                cluster_builds.c.stats[_STORYLINES_DOCUMENT]["proposals_from"].astext, "topics"
            )
        )
        .where(cluster_builds.c.build_id == clusters.c.build_id)
        .scalar_subquery()
    )


#: The detail keys a viewer who does not see review is given (database's ruling: the detail is
#: whatever the builder wrote, over every audience, so a new key is the admin's until listed here).
_DETAIL_SHOWN = ("news_members", "news_scores", "news_count")


def _detail_without(
    detail: dict[str, Any], hidden: set[str], *, all_keys: bool = False
) -> dict[str, Any]:
    """``detail`` naming none of ``hidden`` (RFC-138 §3, and the news items not served): for a
    viewer who does not see review its :data:`_DETAIL_SHOWN` keys, for one who does (``all_keys``)
    every key. A news member whose every article is hidden is dropped, its topic being that
    article's; ``news_count`` is the news scored, recounted."""
    out = dict(detail) if all_keys else {k: v for k, v in detail.items() if k in _DETAIL_SHOWN}
    if isinstance(detail.get("news_members"), list):
        kept = []
        for m in detail["news_members"]:
            if not isinstance(m, dict) or not m.get("news_item_ids"):
                kept.append(m)
                continue
            ids = [i for i in m["news_item_ids"] if str(i) not in hidden]
            if ids:
                kept.append({**m, "news_item_ids": ids})
        out["news_members"] = kept
    if isinstance(detail.get("news_scores"), dict):
        out["news_scores"] = {k: v for k, v in detail["news_scores"].items() if k not in hidden}
        if "news_count" in out:
            out["news_count"] = len(out["news_scores"])
    return out


def _news_topic_ids(row: dict[str, Any]) -> list[str]:
    """A theme's ``news_members`` topic ids (news-only topics that joined by meaning)."""
    news_members = row["detail"].get("news_members") or []
    return [m["topic_id"] for m in news_members if isinstance(m, dict) and m.get("topic_id")]


def _reach(
    conn: Connection,
    canonicals: Collection[int],
    news_topics: Collection[str],
    news: Collection[str],
    *,
    viewer: Viewer,
) -> tuple[dict[int, list[tuple[str, str, Any]]], dict[str, int], set[str], set[int]]:
    """In one statement: the served items ``viewer`` sees whose ``item_entities`` rows (any role)
    name a topic of each canonical's alias group, as ``(natural id, content type, published_at)``;
    the canonical of each news-only topic; which of ``news`` are served items ``viewer`` sees; and
    the canonicals only items ``viewer`` does not see reach (RFC-138 §3: a show in review's own
    topics). Every audience is read and the viewer's applied here, so that last costs nothing.
    The id lists are array parameters: some 4,500 expanded literals took 60-100 ms to compile and
    send for the themes on g66 (database's review R2.3)."""
    every = Viewer.ADMIN
    e, canon = fk_free(entities).alias("e"), fk_free(entities).alias("canon")
    news_topic = canon.c.natural_id == any_(literal(sorted(news_topics), ARRAY(Text)))
    reached = (
        select(
            e.c.canonical_id.label("canonical"),
            content_items.c.natural_id,
            item_entities.c.content_type,
            content_items.c.published_at,
            literal(None, Text).label("topic"),
            content_items.c.audience,
        )
        .select_from(
            item_entities.join(e, e.c.entity_id == item_entities.c.entity_id).join(
                content_items, content_items.c.item_id == item_entities.c.item_id
            )
        )
        .where(
            or_(
                e.c.canonical_id == any_(literal(sorted(canonicals), ARRAY(BigInteger))),
                e.c.canonical_id.in_(select(canon.c.canonical_id).where(news_topic)),
            ),
            _served(content_items, every),
        )
        .distinct()
    )
    topics = select(
        canon.c.canonical_id,
        literal(None, Text),
        literal(None, Text),
        literal(None, DateTime(timezone=True)),
        canon.c.natural_id,
        literal(None, Text),
    ).where(news_topic)
    scored = select(
        literal(None, BigInteger),
        content_items.c.natural_id,
        content_items.c.content_type,
        literal(None, DateTime(timezone=True)),
        literal(None, Text),
        content_items.c.audience,
    ).where(
        content_items.c.natural_id == any_(literal(sorted(news), ARRAY(Text))),
        _served(content_items, every),
    )
    by_canonical: dict[int, list[tuple[str, str, Any]]] = {}
    topic_canonical: dict[str, int] = {}
    served_news: set[str] = set()
    unseen: set[int] = set()
    for row in conn.execute(union_all(reached, topics, scored)).all():
        canonical, natural_id, content_type, published_at, topic, audience = row
        sees = viewer.sees_review or audience == "public"
        if topic is not None:
            topic_canonical[topic] = canonical
        elif canonical is None:
            if sees:
                served_news.add(natural_id)
        elif sees:
            by_canonical.setdefault(canonical, []).append((natural_id, content_type, published_at))
        else:
            unseen.add(canonical)
    return by_canonical, topic_canonical, served_news, unseen - set(by_canonical)


def _without_unseen(
    found: list[dict[str, Any]], kind: str, unseen: set[int]
) -> list[dict[str, Any]]:
    """The clusters without what only items the viewer does not see carry (RFC-138 §3: the build
    is made over every audience, and a show in review's topics are its own, labels too):
    - such a member is dropped; a cluster left with none, all of them such, is dropped;
    - an anchor that is such: a storyline is dropped (it is read through its anchor), a theme
      loses its anchor and takes its first member's label;
    - a label or an alias that is such a topic's label goes the same way.
    A member no served item reaches at all stays, as before."""
    kept: list[dict[str, Any]] = []
    for row in found:
        dropped = [m["label"] for m, c in zip(row["members"], row["canonicals"]) if c in unseen]
        pairs = [(m, c) for m, c in zip(row["members"], row["canonicals"]) if c not in unseen]
        row["members"] = [m for m, _ in pairs]
        row["canonicals"] = [c for _, c in pairs]
        if dropped and not row["members"]:
            continue
        if row["anchor_canonical"] in unseen:
            if kind == "storyline":
                continue
            dropped.append(row["anchor_label"])
            row["anchor"] = row["anchor_canonical"] = row["anchor_label"] = None
        names = {str(n).casefold() for n in dropped if n}
        if names:
            first = row["members"][0]["label"] if row["members"] else None
            if str(row["label"]).casefold() in names and first:
                row["label"] = first
            row["aliases"] = [a for a in row["aliases"] or [] if str(a).casefold() not in names]
        kept.append(row)
    return kept


def _news_scored(row: dict[str, Any]) -> list[str]:
    scores = row["detail"].get("news_scores") or {}
    return [k for k, _ in sorted(scores.items(), key=lambda kv: (-float(kv[1] or 0), kv[0]))]


def _shown_clusters(
    conn: Connection, kind: str, found: list[dict[str, Any]], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The L3 read-time rules over themes and storylines (plan row 30, operator 2026-12-02): M1,
    M4, M5's member count, P1, P2, P3's parent and P4, as :func:`clusters_of_kind` states them."""
    news_topics = {t for row in found for t in _news_topic_ids(row)} if kind == "theme" else set()
    scored = {k for row in found for k in _news_scored(row)} if kind == "storyline" else set()
    canonicals = {c for row in found for c in row["canonicals"]}
    canonicals |= {row["anchor_canonical"] for row in found if row["anchor_canonical"]}
    reach, topic_canonical, served_news, unseen = _reach(
        conn, canonicals, news_topics, scored, viewer=viewer
    )
    if unseen:
        found = _without_unseen(found, kind, unseen)

    def items(of: Collection[int], content_types: Collection[str]) -> set[str]:
        return {n for c in of for n, t, _ in reach.get(c, ()) if t in content_types}

    kept: list[dict[str, Any]] = []
    for row in found:
        if row["label"].startswith("topic:"):  # M1
            first = row["members"][0]["label"] if row["members"] else row["label"]
            row["label"] = row["anchor_label"] or first
        row["member_count"] = len(row["members"])  # M5 dropped the filler members
        mine = set(row["canonicals"])
        if kind == "theme":
            if len(mine) <= 1:  # M4
                continue
            news_of = mine | {
                topic_canonical[t] for t in _news_topic_ids(row) if t in topic_canonical
            }
            if len(items(mine, PODCAST_ONLY)) <= 1 and not items(news_of, ("news_article",)):
                continue  # P1
        else:
            row["parent"] = None  # P3
            row["news_item_ids"] = [k for k in _news_scored(row) if k in served_news]  # P2
            count: Counter[str] = Counter()
            when: dict[str, Any] = {}
            for c in mine - {row["anchor_canonical"]}:
                for n, t, at in reach.get(c, ()):
                    if t in PODCAST_ONLY:
                        count[n] += 1
                        when[n] = at
            anchored = set()
            for n, t, at in reach.get(row["anchor_canonical"], ()):
                if t in PODCAST_ONLY:
                    anchored.add(n)
                    when[n] = at
            episodes = anchored | {n for n, k in count.items() if k >= 2}  # P4
            if row["proposals_from"] == "episodes" and row["own_episodes"] is not None:
                # P4 for an episode storyline: its own episodes, the served ones.
                when = dict(row["own_episodes"])
                episodes = set(when)
            row["episode_ids"] = sorted(
                episodes, key=lambda n: (when[n] is None, _desc(when[n]), n)
            )
        kept.append(row)
    return kept


def _desc(at: Any) -> float:
    return -at.timestamp() if at is not None else 0.0


def clusters_of_kind(conn: Connection, kind: str, *, viewer: Viewer) -> list[dict[str, Any]]:
    """Every cluster of ``kind`` (``theme``, ``storyline``) a listener may see in the published
    cluster build, by natural id: ``natural_id`` (``tc:``, ``thc:``), ``label`` (the file's
    ``canonical_label``), ``member_count``, ``state``, ``aliases``, ``created_at``,
    ``last_active_at``, ``anchor`` (a theme's ``cil_alias_target_topic_id``, a storyline's anchor
    member, as topic natural ids), ``parent``, ``detail`` (the file's other keys: a theme's
    ``news_members``, a storyline's ``news_scores``) and ``members``: each member's ``topic_id``,
    ``label`` (:func:`shown_label`'s), ``is_anchor``, ``lift_to_cluster``, ``strength`` and the
    file's ``episode_ids`` and ``news_item_ids``, by topic id. No build published: no clusters.

    The L3 read-time rules (plan row 30, operator 2026-12-02), so every surface agrees. A topic's
    reach is the served items whose ``item_entities`` rows (any role) name a topic of its alias
    group (its canonical):

    - M5: a member whose topic or canonical is filler is dropped; ``member_count`` counts the rest.
    - M1: a label that is a raw ``topic:`` id is the anchor's shown label (the first member's).
    - M4: a theme whose members are one canonical topic is not returned.
    - P1: a theme whose members reach at most one served episode and whose members and
      ``news_members`` reach no served news is not returned.
    - P3: super themes (``super_theme``) are not returned, and a storyline's ``parent`` is null.
    - P2: a storyline's ``news_item_ids`` are its ``news_scores`` keys that are served items,
      highest score first.
    - P4: a storyline's ``episode_ids`` are the served episodes that reach its anchor or two of
      its member canonical topics, newest first; its voices and counts come from them.

    The graph's theme bubbles (``graph.groups_summary``, kind ``theme``) are the themes this
    returns for the viewer (database, 2026-12-13: they had shown 566 themes P1 hides on the walk
    corpus). Its storylines are not filtered by it, and its super themes stay as the bubbles'
    parents, structure rather than listener items.

    Four statements (two for super themes and none for them shown)."""
    return _clusters(conn, kind, None, viewer=viewer)


def clusters_as_built(conn: Connection, kind: str) -> list[dict[str, Any]]:
    """Every cluster of ``kind`` in the published build as it was built, shaped as
    :func:`clusters_of_kind`'s: none of the listener's read rules, so none is left out. For a build
    that reads its own previous build; never for a surface."""
    return _clusters(conn, kind, None, shown=False, viewer=Viewer.ADMIN)


def clusters_of_topics(
    conn: Connection, kind: str, topic_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The clusters of ``kind`` in the published build with any of these topics (written ids) as
    a member, shaped as :func:`clusters_of_kind`'s with all their members. Two statements, none
    for no topics."""
    keys = _keys(topic_ids, "topic ids")
    if not keys:
        return []
    chosen = (
        select(cluster_members.c.cluster_id)
        .join(entities, entities.c.entity_id == cluster_members.c.entity_id)
        .where(cluster_members.c.build_id == _published_build(), entities.c.natural_id.in_(keys))
    )
    return _clusters(conn, kind, chosen, viewer=viewer)


def clusters_by_ids(
    conn: Connection, kind: str, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """:func:`clusters_of_kind`'s clusters of these natural ids (``thc:``, ``tc:``), under the same
    read rules, each rule judged per cluster: a job's few clusters without the whole build (prod
    #46). Four statements for a viewer who sees review; seven for one who does not (the unseen
    clusters' naming, ``clusters_named_for_unseen``, and the not-public items); none for no ids.
    An unknown ``kind`` with no ids gives ``[]``, as :func:`clusters_of_topics` does."""
    keys = _keys(natural_ids, "cluster ids")
    if not keys:
        return []
    chosen = select(cluster_ids.c.cluster_id).where(cluster_ids.c.natural_id.in_(keys))
    return _clusters(conn, kind, chosen, viewer=viewer)


#: Cluster ids one page of :func:`cluster_kind_shown` judges.
SHOWN_PAGE = 50


def cluster_kind_shown(conn: Connection, kind: str, *, viewer: Viewer) -> bool:
    """Whether ``viewer`` is shown any cluster of ``kind`` in the published build: ``bool`` of
    :func:`clusters_of_kind`, without reading the build (prod #46). The read rules judge each
    cluster on its own, so pages of :data:`SHOWN_PAGE` ids, in id order, are judged until one
    shows a cluster: one statement for the ids, then a page's (:func:`clusters_by_ids`) each;
    none for ``super_theme``."""
    if kind not in TOPIC_CLUSTER_KINDS:
        raise ValueError(f"{kind!r} is not one of {TOPIC_CLUSTER_KINDS}")
    if kind == "super_theme":
        return False  # P3: never shown, whatever the build holds
    ids = list(
        conn.execute(
            select(cluster_ids.c.natural_id)
            .join(clusters, clusters.c.cluster_id == cluster_ids.c.cluster_id)
            .where(clusters.c.build_id == _published_build(), clusters.c.kind == kind)
            .order_by(cluster_ids.c.natural_id)
        ).scalars()
    )
    for start in range(0, len(ids), SHOWN_PAGE):
        if clusters_by_ids(conn, kind, ids[start : start + SHOWN_PAGE], viewer=viewer):
            return True
    return False


def cluster_id_history_of(conn: Connection, old_ids: Sequence[str]) -> list[dict[str, Any]]:
    """:func:`cluster_id_history`'s rows of these old ids. One statement, none for no ids."""
    keys = _keys(old_ids, "cluster ids")
    if not keys:
        return []
    return _rows(conn, _id_history().where(cluster_id_changes.c.old_natural_id.in_(keys)))


def _id_history() -> Any:
    return (
        select(
            cluster_id_changes.c.old_natural_id,
            cluster_id_changes.c.new_natural_id,
            cluster_id_changes.c.change,
        )
        .where(cluster_id_changes.c.build_id == _published_build())
        .order_by(cluster_id_changes.c.old_natural_id)
    )


def cluster_id_history(conn: Connection) -> list[dict[str, Any]]:
    """The published cluster build's id changes: ``old_natural_id``, ``new_natural_id`` (``None``
    when gone) and ``change`` (``successor`` or ``gone``), by old id. One statement."""
    return _rows(conn, _id_history())


# --- decisions made once (architecture review 2026-11-30, plan row 16) -------------------------


def umbrella(conn: Connection, content_types: Collection[str] = PODCAST_ONLY) -> set[int]:
    """The canonical entity ids of the topics that are umbrellas (D4.2): on at least
    :data:`UMBRELLA_SHARE` of the shown items of ``content_types`` (the catalog's, podcast
    episodes) that have a KG, and none below :data:`UMBRELLA_MIN_ITEMS` such items. The rule is
    ``projections.umbrella_rule``, which the projections build runs once and stores as
    ``entity_item_counts.umbrella``: the catalog's own types read that column of the published
    build (one statement); with no published build, or other types, the rule runs over
    ``item_nodes`` (two statements)."""
    if set(content_types) == set(PODCAST_ONLY):
        built = (
            select(projection_builds.c.build_id)
            .where(projection_builds.c.state == "published")
            .scalar_subquery()
        )
        if conn.execute(select(built)).scalar_one_or_none() is not None:
            rows = conn.execute(
                select(entity_item_counts.c.entity_id).where(
                    entity_item_counts.c.build_id == built, entity_item_counts.c.umbrella
                )
            ).all()
            return {int(entity_id) for (entity_id,) in rows}
    return umbrella_rule(conn, content_types, viewer=Viewer.PUBLIC)


def umbrella_natural_ids(
    conn: Connection, content_types: Collection[str] = PODCAST_ONLY
) -> set[str]:
    """The written ids (``topic:...``) of the umbrellas of :func:`umbrella`: each umbrella's
    canonical and every alias of it, for a surface that still holds written ids. Two statements,
    three with an umbrella."""
    ids = umbrella(conn, content_types)
    if not ids:
        return set()
    statement = select(entities.c.natural_id).where(entities.c.canonical_id.in_(sorted(ids)))
    return {natural_id for (natural_id,) in conn.execute(statement).all()}


def related_topics(
    conn: Connection, topic_id: str, limit: int = 20, *, exclude: Collection[int] = ()
) -> list[dict[str, Any]]:
    """The topics that share the most current insights with this topic (written id; its canonical
    is read), most first, then by natural id, each as ``natural_id`` (canonical),
    :func:`shown_label`
    ``label`` and ``weight`` (the distinct insights ABOUT both). The published projections build's
    ``topic_relations`` (kind ``shares_insight``): the rule ``relational_queries.related_topics``
    and the projection share, read one topic's list by ``topic_a``, never the table as symmetric.
    ``exclude`` is canonical entity ids to leave out before the cut (a surface's "Also about"
    leaves out :func:`umbrella`); the cut is the stored top 200 per topic. No published build or an
    unknown topic: none. One statement."""
    if not 1 <= limit <= MAX_PAGE:
        raise ValueError(f"limit {limit} is not between 1 and {MAX_PAGE}")
    built = (
        select(projection_builds.c.build_id)
        .where(projection_builds.c.state == "published")
        .scalar_subquery()
    )
    seed = select(entities.c.canonical_id).where(entities.c.natural_id == topic_id)
    other = fk_free(entities).alias("other")
    where = [
        topic_relations.c.build_id == built,
        topic_relations.c.kind == SHARES_INSIGHT,
        topic_relations.c.topic_a == seed.scalar_subquery(),
    ]
    if exclude:
        where.append(topic_relations.c.topic_b.not_in(sorted(set(exclude))))
    statement = (
        select(
            other.c.natural_id,
            _shown_label_of(other).label("label"),
            topic_relations.c.weight,
        )
        .select_from(topic_relations.join(other, other.c.entity_id == topic_relations.c.topic_b))
        .where(*where)
        .order_by(topic_relations.c.weight.desc(), other.c.natural_id)
        .limit(limit)
    )
    return _rows(conn, statement)


def person_group_members(
    conn: Connection, canonical_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """Each written member of the groups of these people (written ids; each resolves to its
    canonical), by canonical then member natural id: ``canonical`` (natural id), ``member``
    (natural id; the canonical is its own member), ``shown_label`` (the group's, the same for every
    member) and ``episode_count``, the distinct shown items ``item_entities`` carries under that
    written id. One statement, none for no ids."""
    keys = _keys(canonical_ids, "canonical ids")
    if not keys:
        return []
    seed, canon, member = (
        fk_free(entities).alias("seed"),
        fk_free(entities).alias("canon"),
        fk_free(entities).alias("member"),
    )
    counted = (
        select(func.count(distinct(item_entities.c.item_id)))
        .where(
            item_entities.c.entity_id == member.c.entity_id, _shown(item_entities.c.item_id, viewer)
        )
        .scalar_subquery()
    )
    statement = (
        select(
            canon.c.natural_id.label("canonical"),
            member.c.natural_id.label("member"),
            _shown_label_of(canon).label("shown_label"),
            counted.label("episode_count"),
        )
        .select_from(member.join(canon, canon.c.entity_id == member.c.canonical_id))
        .where(
            canon.c.type == "person",
            canon.c.entity_id.in_(
                select(seed.c.canonical_id).where(seed.c.natural_id.in_(keys)).scalar_subquery()
            ),
        )
        .order_by(canon.c.natural_id.collate("C"), member.c.natural_id.collate("C"))
    )
    return _rows(conn, statement)


def canonical_item_counts(
    conn: Connection,
    entity_type: str,
    content_types: Optional[Sequence[str]] = None,
    *,
    viewer: Viewer,
) -> dict[str, int]:
    """Per canonical entity of ``entity_type`` (natural id): the distinct served items whose
    ``item_entities`` rows (any role) name it or a member of its group, only of these
    ``content_types`` when given. A canonical no served item names is absent. What the MCP entity
    resolver ranks two canonicals sharing a name by (plan row 49). One statement."""
    member, canon = fk_free(entities).alias("member"), fk_free(entities).alias("canon")
    conditions = [canon.c.type == entity_type, _shown(item_entities.c.item_id, viewer)]
    if content_types is not None:
        conditions.append(item_entities.c.content_type.in_(sorted(set(content_types))))
    statement = (
        select(canon.c.natural_id, func.count(distinct(item_entities.c.item_id)))
        .select_from(
            item_entities.join(member, member.c.entity_id == item_entities.c.entity_id).join(
                canon, canon.c.entity_id == member.c.canonical_id
            )
        )
        .where(and_(*conditions))
        .group_by(canon.c.natural_id)
    )
    return {str(natural_id): int(count) for natural_id, count in conn.execute(statement)}


def _about_set(keys: list[str]) -> Any:
    """The ``(topic_id, insight_id)`` pairs of the insights ABOUT these topics (written ids): each
    resolves to its canonical, whose members' ABOUT mentions all count, once per canonical topic
    and insight."""
    m = fk_free(insight_mentions).alias("m")
    seed, member, canon = (
        fk_free(entities).alias("seed"),
        fk_free(entities).alias("member"),
        fk_free(entities).alias("canon"),
    )
    return (
        select(canon.c.natural_id.label("topic_id"), m.c.insight_id.label("insight_id"))
        .distinct()
        .select_from(
            m.join(member, member.c.entity_id == m.c.entity_id).join(
                canon, canon.c.entity_id == member.c.canonical_id
            )
        )
        .where(
            m.c.kind == "ABOUT",
            canon.c.entity_id.in_(
                select(seed.c.canonical_id).where(seed.c.natural_id.in_(keys)).scalar_subquery()
            ),
        )
        .subquery("about")
    )


def _about_asked(keys: list[str]) -> Any:
    """Per insight ABOUT these topics (written ids), ``about``: the asked ids whose canonical it
    is about, sorted by code point. The insights are :func:`_about_set`'s: an ABOUT mention's
    entity resolves to its canonical, and every asked id of that canonical names it."""
    m = fk_free(insight_mentions).alias("m")
    member, seed = fk_free(entities).alias("member"), fk_free(entities).alias("seed")
    pairs = (
        select(seed.c.natural_id.label("key"), m.c.insight_id.label("insight_id"))
        .distinct()
        .select_from(
            m.join(member, member.c.entity_id == m.c.entity_id).join(
                seed, seed.c.canonical_id == member.c.canonical_id
            )
        )
        .where(m.c.kind == "ABOUT", seed.c.natural_id.in_(keys))
        .subquery("pairs")
    )
    return (
        select(
            pairs.c.insight_id,
            func.array_agg(aggregate_order_by(pairs.c.key, pairs.c.key.collate("C"))).label(
                "about"
            ),
        )
        .group_by(pairs.c.insight_id)
        .subquery("about")
    )


def _canonical_of(natural_id: str) -> Any:
    """The canonical entity id of a written id, as a scalar subquery: null for an unknown id."""
    seed = fk_free(entities).alias("seed")
    return select(seed.c.canonical_id).where(seed.c.natural_id == natural_id).scalar_subquery()


def _spoken_by(i: Any, person_id: str) -> Any:
    """The insight ``i`` is attributed (:func:`~podcast_scraper.db.graph.first_speaker`, the one
    rule: its first current quote's speaker, canonicalised) to the canonical of this person's
    written id: the speaker filter of :func:`topic_insights` and :func:`person_brief`. An unknown
    id matches nothing."""
    return first_speaker(i) == _canonical_of(person_id)


def topic_insights(
    conn: Connection,
    topic_ids: Sequence[str],
    insight_types: Optional[Collection[str]] = None,
    limit: Optional[int] = None,
    speaker: Optional[str] = None,
    *,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """The insights ABOUT these topics (written ids; each resolves to every member of its
    canonical) that a surface may see (``graph.insight_shown``, D5.1), of ``insight_types`` when
    given, by topic then newest item first (``published_at`` descending, undated last), then
    ``rank``. One row per (canonical topic, insight): ``topic_id`` (the canonical's natural id),
    the item's ``item_natural_id`` and ``published_at``, the insight's :data:`INSIGHT_COLUMNS`
    (``rank``, ``salience``, ``position_hint``, ``grounded``, ``grounding_confidence``, ...) with
    ``type`` (its ``insight_type``) and its ``quotes`` in :func:`item_insights`'s shape; the first
    quote's speaker is the attribution (``topic_speakers``' rule).

    ABOUT here is the corpus's stored edge, which the GI writer sets as "the insight's episode
    carries this KG topic" (Common's topic alignment adds it for every KG topic of the episode,
    and 77 of 1.74M edges carry a confidence), not "the insight is about it": a topic's insights
    are the ones of the episodes that have the topic. One statement.

    ``limit`` keeps the first rows of that order (newest item first, then ``rank`` and insight
    id), none for ``None``. A topic on most of the corpus has an insight on most of its items
    (1,938 rows for the drill database's busiest), so a caller that serves such a topic passes
    a ``limit``, and one that must not serve an umbrella leaves it out itself (:func:`umbrella`);
    this intent does neither on its own.

    ``speaker`` (a person's written id) keeps an insight only if it is attributed to the person's
    canonical (:func:`_spoken_by`, ``graph.first_speaker``: its first current named quote's
    speaker); an unknown person has none."""
    if limit is not None and limit < 1:
        raise ValueError(f"limit {limit} is not at least 1")
    keys = _keys(topic_ids, "topic ids")
    if not keys:
        return []
    i = fk_free(insights).alias("i")
    about = _about_set(keys)
    where = [insight_shown(i, viewer=viewer)]
    if speaker is not None:
        where.append(_spoken_by(i, speaker))
    if insight_types is not None:
        wanted = sorted(set(insight_types))
        if not wanted:
            return []
        where.append(i.c.insight_type.in_(wanted))
    statement = (
        select(
            about.c.topic_id,
            content_items.c.natural_id.label("item_natural_id"),
            content_items.c.published_at,
            i.c.insight_type.label("type"),
            *_insight_columns(i, viewer=viewer),
        )
        .select_from(
            about.join(i, i.c.insight_id == about.c.insight_id).join(
                content_items, content_items.c.item_id == i.c.item_id
            )
        )
        .where(*where)
        .order_by(
            about.c.topic_id.collate("C"),
            content_items.c.published_at.desc().nulls_last(),
            i.c.item_id,
            i.c.rank,
            i.c.insight_id,
        )
    )
    if limit is not None:
        statement = statement.limit(limit)
    return _with_attribution(_rows(conn, statement))


def topic_perspective_takes(
    conn: Connection,
    topic_ids: Sequence[str],
    insight_types: Optional[Collection[str]] = None,
    *,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """The insights :func:`topic_insights` returns for these topics, each ONCE and in no order,
    with only what grouping them by speaker needs (Common's topic perspectives, database's review
    R1): the item's ``item_natural_id`` and ``has_gi`` (an insight of an item without GI has no
    GI node), the insight's ``insight_id``, ``natural_id``, ``item_id``, ``salience``,
    ``routing_tag`` and ``position_hint``, and ``quotes`` with only each quote's
    ``speaker_natural_id``, ``speaker`` and ``translated_from``, attributed as
    :func:`topic_insights`' are (``attributed``). No quote text, no mentions and no sort: a
    storyline's 8,440 (topic, insight) rows were packed into JSON and sorted on disk to be
    counted; the caller orders the insights itself and reads the whole rows of the ones it shows
    (:func:`insights_by_natural_id`). ``about`` names the asked ids each insight is about
    (:func:`_about_asked`), so a caller asking for many topics at once groups the takes per
    topic (database's review R10). One statement, read in FETCHes (:func:`_bulk_rows`): 96 topics'
    takes were 21 MB, and as one read a GIL-starved warm had it cancelled by the statement_timeout
    (rhx_clone_rebuild4, 2026-12-26)."""
    keys = _keys(topic_ids, "topic ids")
    if not keys:
        return []
    i = fk_free(insights).alias("i")
    about = _about_asked(keys)
    where = [insight_shown(i, viewer=viewer)]
    if insight_types is not None:
        wanted = sorted(set(insight_types))
        if not wanted:
            return []
        where.append(i.c.insight_type.in_(wanted))
    statement = (
        select(
            content_items.c.natural_id.label("item_natural_id"),
            content_items.c.has_gi,
            i.c.insight_id,
            i.c.natural_id,
            i.c.item_id,
            i.c.salience,
            i.c.routing_tag,
            cast(cast(i.c.position_hint, Text), Float(53)).label("position_hint"),
            _quotes_of(
                i, fields=("speaker_natural_id", "speaker", "translated_from"), viewer=viewer
            ).label("quotes"),
            about.c.about,
        )
        .select_from(
            i.join(about, about.c.insight_id == i.c.insight_id).join(
                content_items, content_items.c.item_id == i.c.item_id
            )
        )
        .where(*where)
    )
    return _with_attribution(_bulk_rows(conn, statement))


def insights_by_natural_id(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The rows :func:`item_insights` returns for these insights (natural ids), by item then
    ``rank``, without ``mentions``: the insights a page of :func:`topic_perspective_takes` shows
    (Common's topic perspectives, database's review R1), read alone rather than with every other
    insight of their items. ``attributed``, ``translated_from`` and ``surfaced`` are
    :func:`item_insights`'; ``surfaced`` is judged over the whole item (:func:`mark_surfaced`), so
    the items of any unattributed one are read once more for their insights' speakers. One
    statement, two when an insight is unattributed."""
    keys = _keys(natural_ids, "insight ids")
    if not keys:
        return []
    i = fk_free(insights).alias("i")
    statement = (
        select(*[c for c in _insight_columns(i, viewer=viewer) if c.name != "mentions"])
        .where(i.c.natural_id.in_(keys), insight_shown(i, viewer=viewer))
        .order_by(i.c.item_id, i.c.rank, i.c.insight_id)
    )
    rows = _with_attribution(_rows(conn, statement))
    loose = sorted({r["item_id"] for r in rows if not r["attributed"]})
    peers: list[dict[str, Any]] = []
    if loose:
        speakers = _quotes_of(
            i, fields=("speaker_natural_id", "speaker", "translated_from"), viewer=viewer
        )
        peers = _with_attribution(
            _rows(
                conn,
                select(i.c.item_id, i.c.routing_tag, speakers.label("quotes")).where(
                    i.c.item_id.in_(loose), insight_shown(i, viewer=viewer)
                ),
            )
        )
    mark_surfaced(peers + rows)
    return rows


def topic_perspective_leaders(conn: Connection, limit: int = 12) -> list[dict[str, Any]]:
    """The topics with more than one perspective (``topic_perspective_leaders`` of Common's CIL,
    the #1146 dashboard), from the published projections build's ``topic_speakers``: topics with
    at least two distinct canonical speakers, most speakers first, then most attributed insights,
    then natural id: ``natural_id``, :func:`shown_label` ``label``, ``speaker_count`` and
    ``insight_count`` (insights whose first quote a person spoke). A diarization voice is no
    speaker (``projections``' one placeholder test). No published build: none. One statement."""
    if not 1 <= limit <= MAX_PAGE:
        raise ValueError(f"limit {limit} is not between 1 and {MAX_PAGE}")
    built = (
        select(projection_builds.c.build_id)
        .where(projection_builds.c.state == "published")
        .scalar_subquery()
    )
    topic = fk_free(entities).alias("topic")
    speakers = func.count(topic_speakers.c.person_id)
    attributed = func.sum(topic_speakers.c.insights)
    statement = (
        select(
            topic.c.natural_id,
            _shown_label_of(topic).label("label"),
            speakers.label("speaker_count"),
            attributed.label("insight_count"),
        )
        .select_from(topic_speakers.join(topic, topic.c.entity_id == topic_speakers.c.topic_id))
        .where(topic_speakers.c.build_id == built)
        .group_by(topic.c.entity_id, topic.c.natural_id)
        .having(speakers >= 2)
        .order_by(speakers.desc(), attributed.desc(), topic.c.natural_id)
        .limit(limit)
    )
    return _rows(conn, statement)


def person_topics(
    conn: Connection, person_id: str, limit: int = 20, *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The topics a person engages, most-engaged first, then by natural id (``relational_queries.
    topics_of``: person STATES insight ABOUT topic): ``natural_id`` (canonical), :func:`shown_label`
    ``label`` and ``insights``, the distinct insights the person (every member of the written id's
    canonical) is attributed (``insight_attribution``) that are ABOUT the topic
    (``insight_mentions``), visible by ``graph.insight_shown``. ABOUT is the stored edge (see
    :func:`topic_insights`). One statement."""
    if not 1 <= limit <= MAX_PAGE:
        raise ValueError(f"limit {limit} is not between 1 and {MAX_PAGE}")
    a, i, m = (
        fk_free(insight_attribution).alias("a"),
        fk_free(insights).alias("i"),
        fk_free(insight_mentions).alias("m"),
    )
    member, canon = fk_free(entities).alias("member"), fk_free(entities).alias("canon")
    engaged = func.count(distinct(i.c.insight_id))
    statement = (
        select(
            canon.c.natural_id,
            _shown_label_of(canon).label("label"),
            engaged.label("insights"),
        )
        .select_from(
            a.join(i, i.c.insight_id == a.c.insight_id)
            .join(m, and_(m.c.insight_id == i.c.insight_id, m.c.kind == "ABOUT"))
            .join(member, member.c.entity_id == m.c.entity_id)
            .join(canon, canon.c.entity_id == member.c.canonical_id)
        )
        .where(
            a.c.person_id.in_(_members(person_id)),
            member.c.type == "topic",
            insight_shown(i, viewer=viewer),
        )
        .group_by(canon.c.entity_id, canon.c.natural_id)
        .order_by(engaged.desc(), canon.c.natural_id)
        .limit(limit)
    )
    return _rows(conn, statement)


def topic_arc(
    conn: Connection,
    topic_id: str,
    insight_types: Optional[Collection[str]] = None,
    *,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """The weekly shape of a topic's conversation (``topic_conversation_arc``), oldest week first:
    per ISO week of the item's UTC ``published_at`` (``"IYYY-Www"``), ``volume`` (the insights
    ABOUT the topic's canonical, :func:`topic_insights`' set, visible by ``graph.insight_shown``, of
    ``insight_types`` when given, on a dated item), their ``negative``, ``neutral`` and
    ``positive`` counts and ``avg_compound`` (rounded to 4).

    The sentiment of an insight is its entry (matched on the insight's natural id) in its item's
    ``insight_sentiment`` output of the published build; an insight with no entry, or a label that
    is none of the three, counts neutral with compound 0. An unknown topic has no weeks. One
    statement."""
    keys = _keys([topic_id], "topic ids")
    i = fk_free(insights).alias("i")
    about = _about_set(keys)
    where = [insight_shown(i, viewer=viewer), content_items.c.published_at.is_not(None)]
    if insight_types is not None:
        wanted = sorted(set(insight_types))
        if not wanted:
            return []
        where.append(i.c.insight_type.in_(wanted))
    o, b = fk_free(enrichment_outputs).alias("o"), fk_free(enrichment_builds).alias("b")
    entry = (
        select(
            func.jsonb_path_query_first(
                o.c.output,
                cast(literal("$.insights[*] ? (@.insight_id == $id)"), JSONPATH),
                func.jsonb_build_object("id", i.c.natural_id),
                type_=JSONB,
            ).label("entry")
        )
        .select_from(o.join(b, b.c.build_id == o.c.build_id))
        .where(
            b.c.state == "published",
            o.c.scope == "episode",
            o.c.enricher_id == "insight_sentiment",
            o.c.item_id == i.c.item_id,
        )
        .lateral("sentiment")
    )
    label = func.coalesce(entry.c.entry["label"].astext, "neutral")
    compound = func.coalesce(
        case(
            (
                func.jsonb_typeof(entry.c.entry["compound"]) == "number",
                cast(entry.c.entry["compound"].astext, Float(53)),
            ),
            else_=0.0,
        ),
        0.0,
    )
    week = func.to_char(
        func.timezone("UTC", content_items.c.published_at), literal_column("""'IYYY-"W"IW'""")
    )
    statement = (
        select(
            week.label("week"),
            func.count().label("volume"),
            func.count().filter(label == "negative").label("negative"),
            func.count().filter(label == "positive").label("positive"),
            func.sum(compound).label("total"),
        )
        .select_from(
            about.join(i, i.c.insight_id == about.c.insight_id)
            .join(content_items, content_items.c.item_id == i.c.item_id)
            .outerjoin(entry, true())
        )
        .where(*where)
        .group_by(week)
        .order_by(week)
    )
    out = []
    for row in conn.execute(statement).mappings():
        volume = row["volume"]
        out.append(
            {
                "week": row["week"],
                "volume": volume,
                "negative": row["negative"],
                "neutral": volume - row["negative"] - row["positive"],
                "positive": row["positive"],
                "avg_compound": round(row["total"] / volume, 4),
            }
        )
    return out


def person_brief(conn: Connection, person_id: str, *, viewer: Viewer) -> dict[str, Any]:
    """What a person said (``person_brief`` of Common's CIL), as three keys.

    - ``canonical``: the canonical's natural id of the written ``person_id``, ``None`` for an
      unknown one (which has no insights or quotes).
    - ``insights``: the insights ``graph.insight_shown`` shows that the person spoke
      (:func:`_spoken_by`, the rule :func:`topic_insights` takes ``speaker`` by), oldest item
      first (undated last), then ``rank``: :data:`INSIGHT_COLUMNS` with ``quotes``, ``mentions``
      and ``attributed`` as :func:`item_insights` has them, the item's ``item_natural_id`` and
      ``published_at``, and ``topics``, the insight's ABOUT topics as ``{natural_id, label}`` of
      the canonical (:func:`shown_label`'s label), once each.
    - ``quotes``: the current quotes (``graph.quote_shown``) whose speaker's canonical is the
      person's, with :func:`_quote_fields`' fields (``speaker`` is :func:`shown_label`'s) and the
      item's ``item_natural_id`` and ``published_at``, oldest item first, then in the transcript's
      order.

    Two statements."""
    i, seed, canonical = (
        fk_free(insights).alias("i"),
        fk_free(entities).alias("seed"),
        fk_free(entities).alias("canon"),
    )
    topic, member, about = (
        fk_free(entities).alias("topic"),
        fk_free(entities).alias("member"),
        fk_free(insight_mentions).alias("m"),
    )
    named = (
        select(topic.c.natural_id.label("natural_id"), _shown_label_of(topic).label("label"))
        .select_from(
            about.join(member, member.c.entity_id == about.c.entity_id).join(
                topic, topic.c.entity_id == member.c.canonical_id
            )
        )
        .where(
            about.c.insight_id == i.c.insight_id, about.c.kind == "ABOUT", member.c.type == "topic"
        )
        .distinct()
        .correlate(i)
        .subquery("named")
    )
    topics = (
        select(
            func.coalesce(
                func.jsonb_agg(
                    aggregate_order_by(
                        func.jsonb_build_object(
                            "natural_id", named.c.natural_id, "label", named.c.label
                        ),
                        named.c.natural_id,
                    )
                ),
                literal("[]").cast(JSONB),
            )
        )
        .select_from(named)
        .scalar_subquery()
    )
    # The insights one of the person's quotes supports, a superset of those first_speaker gives
    # them, so the rule runs on these alone: over every shown insight it ran 157,860 times for
    # one person's 46 (2.3 s, rehearsal loop 2, 2026-12-03).
    support, said, speaker = (
        fk_free(insight_support).alias("cs"),
        fk_free(evidence).alias("ce"),
        fk_free(entities).alias("csp"),
    )
    quoted = (
        select(support.c.insight_id)
        .select_from(
            support.join(said, said.c.evidence_id == support.c.evidence_id).join(
                speaker, speaker.c.entity_id == said.c.speaker_id
            )
        )
        .where(speaker.c.canonical_id == _canonical_of(person_id))
        .distinct()
        .subquery("quoted")
    )
    spoken = quoted.join(i, i.c.insight_id == quoted.c.insight_id).join(
        content_items, content_items.c.item_id == i.c.item_id
    )
    statement = (
        select(
            canonical.c.natural_id.label("canonical"),
            *_insight_columns(i, viewer=viewer),
            content_items.c.natural_id.label("item_natural_id"),
            content_items.c.published_at,
            topics.label("topics"),
        )
        .select_from(
            seed.join(canonical, canonical.c.entity_id == seed.c.canonical_id).outerjoin(
                spoken, and_(insight_shown(i, viewer=viewer), _spoken_by(i, person_id))
            )
        )
        .where(seed.c.natural_id == person_id)
        .order_by(
            content_items.c.published_at.asc().nulls_last(), i.c.item_id, i.c.rank, i.c.insight_id
        )
    )
    found = _rows(conn, statement)
    canonical_id = found[0]["canonical"] if found else None
    spoken_rows = [row for row in found if row["insight_id"] is not None]

    ev, spk, canon = (
        fk_free(evidence).alias("ev"),
        fk_free(entities).alias("spk"),
        fk_free(entities).alias("canon"),
    )
    quotes = (
        select(
            *[expr.label(name) for name, expr in _quote_fields(ev, canon)],
            content_items.c.natural_id.label("item_natural_id"),
            content_items.c.published_at,
        )
        .select_from(
            ev.join(spk, spk.c.entity_id == ev.c.speaker_id)
            .join(canon, canon.c.entity_id == spk.c.canonical_id)
            .join(content_items, content_items.c.item_id == ev.c.item_id)
        )
        .where(spk.c.canonical_id == _canonical_of(person_id), quote_shown(ev, viewer=viewer))
        .order_by(
            content_items.c.published_at.asc().nulls_last(),
            ev.c.item_id,
            ev.c.start_seq,
            ev.c.start_offset,
            ev.c.evidence_id,
        )
    )
    return {
        "canonical": canonical_id,
        "insights": _with_attribution(spoken_rows),
        "quotes": _rows(conn, quotes),
    }


def entity_episodes(
    conn: Connection,
    natural_id: str,
    content_types: Collection[str] = PODCAST_ONLY,
    limit: Optional[int] = None,
    *,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """The shown items (served, not withheld) of ``content_types`` that name this entity, newest
    first (undated last, then item id descending): ``item_id``, ``natural_id``, ``published_at``
    and ``total``, the count of all of them before ``limit``. The written id resolves to every
    member of its canonical (CRFC-005 §3.3): an item is listed once for the members it carries
    (``item_entities``) and the ones that host or guest it (``person_roles``). An unknown id has
    none. One statement."""
    if limit is not None and limit < 1:
        raise ValueError(f"limit {limit} is not at least 1")
    types = sorted(set(content_types))
    if not types:
        return []
    named = union_all(
        select(item_entities.c.item_id).where(item_entities.c.entity_id.in_(_members(natural_id))),
        select(person_roles.c.item_id).where(person_roles.c.person_id.in_(_members(natural_id))),
    )
    statement = (
        select(
            content_items.c.item_id,
            content_items.c.natural_id,
            content_items.c.published_at,
            func.count().over().label("total"),
        )
        .where(
            content_items.c.item_id.in_(named),
            _served(content_items, viewer),
            content_items.c.content_type.in_(types),
        )
        .order_by(content_items.c.published_at.desc().nulls_last(), content_items.c.item_id.desc())
    )
    if limit is not None:
        statement = statement.limit(limit)
    return _rows(conn, statement)


def item_identity_partition(
    conn: Connection, item_ids: Sequence[int], *, viewer: Viewer
) -> dict[int, dict[str, dict[str, int]]]:
    """Which layer holds each canonical entity of an item: per item and per type (``topic``,
    ``person``, ``org``, ``object``) the counts ``kg_only``, ``gi_only`` and ``both`` of its
    canonical entities. The rule is the rows' own, not the retired bridge.json's (operator,
    2026-11-30): a host or guest with no GI mention or quote is KG-only, since a role
    (``person_roles``) is not GI evidence. The KG holds the entities of its nodes (``item_nodes``);
    the GI holds the
    entities its current insights (``graph.insight_shown``) mention (``insight_mentions``, any kind)
    and the speakers of their current supporting quotes (``graph.quote_shown``). Every requested
    item is a key, with zeros when it holds nothing. One statement, none for no ids."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return {}
    kinds = sorted(KG_NODE_TYPES)
    n, w, c = (
        fk_free(item_nodes).alias("n"),
        fk_free(entities).alias("w"),
        fk_free(entities).alias("c"),
    )
    kg = (
        select(n.c.item_id, c.c.entity_id, c.c.type)
        .distinct()
        .select_from(
            n.join(w, w.c.entity_id == n.c.entity_id).join(c, c.c.entity_id == w.c.canonical_id)
        )
        .where(n.c.item_id.in_(keys), c.c.type.in_(kinds))
        .subquery("kg")
    )
    i, m, mw, mc = (
        fk_free(insights).alias("i"),
        fk_free(insight_mentions).alias("m"),
        fk_free(entities).alias("mw"),
        fk_free(entities).alias("mc"),
    )
    sup, ev, sw, sc = (
        fk_free(insight_support).alias("sup"),
        fk_free(evidence).alias("ev"),
        fk_free(entities).alias("sw"),
        fk_free(entities).alias("sc"),
    )
    mentioned = (
        select(i.c.item_id, mc.c.entity_id, mc.c.type)
        .select_from(
            i.join(m, m.c.insight_id == i.c.insight_id)
            .join(mw, mw.c.entity_id == m.c.entity_id)
            .join(mc, mc.c.entity_id == mw.c.canonical_id)
        )
        .where(i.c.item_id.in_(keys), insight_shown(i, viewer=viewer), mc.c.type.in_(kinds))
    )
    spoke = (
        select(i.c.item_id, sc.c.entity_id, sc.c.type)
        .select_from(
            i.join(sup, sup.c.insight_id == i.c.insight_id)
            .join(ev, ev.c.evidence_id == sup.c.evidence_id)
            .join(sw, sw.c.entity_id == ev.c.speaker_id)
            .join(sc, sc.c.entity_id == sw.c.canonical_id)
        )
        .where(
            i.c.item_id.in_(keys),
            insight_shown(i, viewer=viewer),
            quote_shown(ev, viewer=viewer),
            sc.c.type.in_(kinds),
        )
    )
    gi = union(mentioned, spoke).subquery("gi")
    item = func.coalesce(kg.c.item_id, gi.c.item_id)
    kind = func.coalesce(kg.c.type, gi.c.type)
    statement = (
        select(
            item.label("item_id"),
            kind.label("type"),
            func.count().filter(gi.c.entity_id.is_(None)).label("kg_only"),
            func.count().filter(kg.c.entity_id.is_(None)).label("gi_only"),
            func.count()
            .filter(and_(kg.c.entity_id.is_not(None), gi.c.entity_id.is_not(None)))
            .label("both"),
        )
        .select_from(
            kg.outerjoin(
                gi,
                and_(gi.c.item_id == kg.c.item_id, gi.c.entity_id == kg.c.entity_id),
                full=True,
            )
        )
        .group_by(item, kind)
    )
    out = {
        key: {kind: {"kg_only": 0, "gi_only": 0, "both": 0} for kind in KG_NODE_TYPES}
        for key in keys
    }
    for row in conn.execute(statement).mappings():
        out[row["item_id"]][row["type"]] = {
            name: row[name] for name in ("kg_only", "gi_only", "both")
        }
    return out


# --- trending: one owner, a rising flag and a ranked list (operator, 2026-11-30) ---------------

#: A topic is rising when its velocity is at least this and its total at least
#: :data:`RISING_MIN_TOTAL`: one gate for every surface (operator decision, 2026-11-30, D4.1; it
#: was the digest's and Studio's, the strictest of nine answers).
RISING_VELOCITY = 1.5
#: See :data:`RISING_VELOCITY` (operator decision, 2026-11-30).
RISING_MIN_TOTAL = 3
#: The calendar months ``total`` and the velocity's series cover (``temporal_velocity``'s window).
TREND_WINDOW_MONTHS = 12
#: The trailing months the velocity's mean covers, the last one included.
VELOCITY_MEAN_MONTHS = 6
#: Pseudo-count pulling a sparse velocity toward 1.0 (``temporal_velocity``, #1931).
VELOCITY_PRIOR_MENTIONS = 3.0
#: E-folding constant in weeks of the trend score's recency decay (``temporal_velocity``, #1931).
TREND_DECAY_WEEKS = 12.0
#: A topic with fewer mentions in the window has no trend and is not listed. Copied from the
#: enricher's ``_DEFAULT_MIN_TOTAL_MENTIONS`` (#1930), not an operator decision.
TREND_MIN_TOTAL = 2


def _velocity(series: list[int], last: int) -> float:
    """``temporal_velocity._velocity``: the count of month ``last`` over the mean of the six months
    ending there, shrunk toward 1.0 by ``total / (total + prior)``; 1.0 is flat."""
    lo = max(0, last - (VELOCITY_MEAN_MONTHS - 1))
    window = series[lo : last + 1]
    total = sum(window)
    mean = total / len(window)
    if mean == 0:
        return 0.0
    raw = series[last] / mean
    weight = total / (total + VELOCITY_PRIOR_MENTIONS)
    return round(1.0 + weight * (raw - 1.0), 4)


def trending(
    conn: Connection,
    kind: str = "topic",
    limit: Optional[int] = None,
    *,
    now: Optional[datetime] = None,
    content_types: Collection[str] = PODCAST_ONLY,
    viewer: Viewer,
) -> list[dict[str, Any]]:
    """The topics the corpus is talking about now, ranked by trend score, each with ``velocity``,
    ``total``, ``trend_score`` and ``rising`` (D4.1: one owner; every surface renders these).

    Reproduces ``temporal_velocity`` over the rows. A topic is mentioned in an item when the item's
    KG has a node for it (``item_nodes``, of the shown items with a KG of ``content_types``), on
    the item's UTC ``published_at``; the node is not filler (``entities.filler``, set at insert by
    ``kg.filters.is_filler_topic`` on the written id and the entity's label). A
    topic counts under its canonical id, an item once (the enricher counts the written ids of a
    topic apart).

    - ``total``: its items in the 12 calendar months ending with ``now``'s (UTC).
    - ``velocity``: the count of the last month over the mean of the 6 months ending there, shrunk
      toward 1.0 by ``total6 / (total6 + 3)``. The last month is the latest in the window in which
      any topic was mentioned, so a stale or partial current month does not zero every topic.
    - ``trend_score``: ``sum(items in a week * exp(-weeks before the corpus's newest KG item's week
      / 12)) * log1p(weeks with an item)`` over the topic's whole history, rounded to 4.
    - ``rising``: ``velocity >= RISING_VELOCITY and total >= RISING_MIN_TOTAL``.

    Topics with fewer than :data:`TREND_MIN_TOTAL` (2, copied from the enricher's floor) items in
    the window are not listed. Ranked by
    ``trend_score``, then ``velocity``, then natural id (``feed_signals``' order); ``limit`` takes
    the first. ``label`` is :func:`shown_label`'s. Four statements (and one per
    500 labels), one scan of the KG's topic nodes."""
    if kind != "topic":
        raise ValueError(f"trending is over topics, not {kind!r}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit {limit} is less than 1")
    types = sorted(set(content_types))
    if not types:
        return []
    at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    months: list[str] = []
    year, month = at.year, at.month
    for _ in range(TREND_WINDOW_MONTHS):
        months.append(f"{year:04d}-{month:02d}")
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
    months.reverse()
    slot = {key: n for n, key in enumerate(months)}

    with_kg = and_(
        _served(content_items, viewer),
        content_items.c.has_kg.is_(True),
        content_items.c.content_type.in_(types),
        content_items.c.published_at.is_not(None),
    )
    newest = conn.execute(
        select(func.max(content_items.c.published_at)).where(with_kg)
    ).scalar_one()
    if newest is None:
        return []
    newest_day = newest.astimezone(timezone.utc).date()
    newest_week = newest_day - timedelta(days=newest_day.weekday())

    member = fk_free(entities).alias("member")
    statement = (
        select(
            member.c.canonical_id,
            item_nodes.c.item_id,
            content_items.c.published_at,
        )
        .select_from(
            item_nodes.join(content_items, content_items.c.item_id == item_nodes.c.item_id).join(
                member, member.c.entity_id == item_nodes.c.entity_id
            )
        )
        .where(with_kg, member.c.type == "topic", ~member.c.filler)
    )
    monthly: dict[int, dict[int, set[int]]] = {}
    weekly: dict[int, dict[Any, set[int]]] = {}
    for canonical, item_id, published in conn.execute(statement):
        day = published.astimezone(timezone.utc).date()
        weekly.setdefault(canonical, {}).setdefault(day - timedelta(days=day.weekday()), set()).add(
            item_id
        )
        n = slot.get(f"{day.year:04d}-{day.month:02d}")
        if n is not None:
            monthly.setdefault(canonical, {}).setdefault(n, set()).add(item_id)

    active = {n for by_month in monthly.values() for n in by_month}
    last = max(active) if active else TREND_WINDOW_MONTHS - 1
    ranked: list[dict[str, Any]] = []
    for canonical, by_month in monthly.items():
        series = [len(by_month.get(n, ())) for n in range(TREND_WINDOW_MONTHS)]
        total = sum(series)
        if total < TREND_MIN_TOTAL:
            continue
        decayed, spread = 0.0, 0
        for week, items_ in weekly[canonical].items():
            spread += 1
            decayed += len(items_) * math.exp(-((newest_week - week).days // 7) / TREND_DECAY_WEEKS)
        velocity = _velocity(series, last)
        ranked.append(
            {
                "entity_id": canonical,
                "velocity": velocity,
                "total": total,
                "trend_score": round(decayed * math.log1p(spread), 4),
                "rising": velocity >= RISING_VELOCITY and total >= RISING_MIN_TOTAL,
            }
        )
    names = {
        eid: nid
        for eid, nid in conn.execute(
            select(entities.c.entity_id, entities.c.natural_id).where(
                entities.c.entity_id.in_([r["entity_id"] for r in ranked])
            )
        )
    }
    for row in ranked:
        row["natural_id"] = names[row["entity_id"]]
    ranked.sort(key=lambda r: (-r["trend_score"], -r["velocity"], r["natural_id"]))
    if limit is not None:
        ranked = ranked[:limit]
    labels: dict[int, str] = {}
    for start in range(0, len(ranked), MAX_KEYS):
        labels.update(shown_label(conn, [r["entity_id"] for r in ranked[start : start + MAX_KEYS]]))
    for row in ranked:
        row["label"] = labels[row.pop("entity_id")]
    return ranked


def served_news_items(conn: Connection, *, viewer: Viewer) -> list[dict[str, Any]]:
    """Every served news item (``content_type`` news_article, ``served`` > 0): ``item_id``,
    ``natural_id`` (the file's ``item_id``), ``title``, ``published_at``, ``language``,
    ``editorial_type``, ``type_attrs`` (``corpus_rows._news_type_attrs``), ``audience`` and
    ``source_natural_id`` (the file's ``source_id``), by natural id. What
    ``news_items.served_item`` reads, so a served news item is built from rows by the file path's
    own builder. One statement; :func:`served_news_items_of` is the keyed read."""
    return _rows(conn, _served_news(viewer))


def served_news_items_of(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """:func:`served_news_items`' rows of these natural ids (an item's file ``item_id``), by
    natural id: a cluster's few articles without every served item. One statement, none for no
    ids."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    return _rows(conn, _served_news(viewer).where(content_items.c.natural_id.in_(keys)))


def served_news_items_naming(
    conn: Connection, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """:func:`served_news_items`' rows of the items with a node of any id of these written ids'
    canonical groups (:func:`items_naming`'s join), by natural id: the news items a job's few
    entities are named by, without every served one. One statement, none for no ids, however
    many items name them."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    statement = _served_news(viewer).where(content_items.c.item_id.in_(_items_naming_groups(keys)))
    return _bulk_rows(conn, statement)


def _items_naming_groups(keys: list[str]) -> Any:
    """The ids of the items with a node of any id of these written ids' canonical groups."""
    asked, named = fk_free(entities).alias("asked"), fk_free(entities).alias("named")
    return (
        select(item_nodes.c.item_id)
        .join(named, named.c.entity_id == item_nodes.c.entity_id)
        .join(asked, asked.c.canonical_id == named.c.canonical_id)
        .where(asked.c.natural_id.in_(keys))
    )


def served_items_of_type(
    conn: Connection, content_type: str, natural_ids: Sequence[str], *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The served items of ``content_type`` among these natural ids, for ``viewer``: the columns
    :func:`served_news_items` reads. A search hit of a registered written type is
    built from them at read time (#2835 WP6c), so an item no longer served is no hit. One
    statement, none for no ids."""
    keys = _keys(natural_ids, "natural ids")
    if not keys:
        return []
    statement = (
        select(
            content_items.c.item_id,
            content_items.c.natural_id,
            content_items.c.content_type,
            content_items.c.title,
            content_items.c.published_at,
            content_items.c.language,
            content_items.c.type_attrs,
            content_items.c.audience,
            sources.c.natural_id.label("source_natural_id"),
        )
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .where(
            and_(
                content_items.c.content_type == content_type,
                content_items.c.natural_id.in_(keys),
                _served(content_items, viewer),
            )
        )
        .order_by(content_items.c.natural_id)
    )
    return _rows(conn, statement)


def _served_news(viewer: Viewer) -> Any:
    return (
        select(
            content_items.c.item_id,
            content_items.c.natural_id,
            content_items.c.title,
            content_items.c.published_at,
            content_items.c.language,
            content_items.c.editorial_type,
            content_items.c.type_attrs,
            content_items.c.audience,
            sources.c.natural_id.label("source_natural_id"),
        )
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .where(and_(content_items.c.content_type == "news_article", _served(content_items, viewer)))
        .order_by(content_items.c.natural_id)
    )


def newest_item_ingested_at(conn: Connection) -> Optional[datetime]:
    """When the newest item was processed: the largest ``content_items.ingested_at`` (its
    metadata's processing time), or None with no item. Served from rows, the enrichment staleness
    clock the files' newest GI/KG mtime was (database, 2026-11-30). After the cut-over the
    pipeline's writer (``corpus_writer.upsert_item``) is what moves it: it updates a reprocessed
    item's ``ingested_at``. The one-shot import (``importers.corpus_items``) refuses an item that
    differs from its row rather than updating it, its rule at the cut-over. One statement."""
    value: Optional[datetime] = conn.execute(
        select(func.max(content_items.c.ingested_at))
    ).scalar_one()
    return value


def newest_enrichment_run(conn: Connection) -> Optional[dict[str, Any]]:
    """The newest enrichment run (``db.enrichment_runs``): ``natural_id``, ``status``,
    ``finished_at`` and ``summary`` (the run summary), newest ``finished_at`` first; None with no
    run. One statement."""
    found = _rows(
        conn,
        select(
            enrichment_runs.c.natural_id,
            enrichment_runs.c.status,
            enrichment_runs.c.finished_at,
            enrichment_runs.c.summary,
        )
        .order_by(
            enrichment_runs.c.finished_at.desc().nulls_last(),
            enrichment_runs.c.created_at.desc(),
        )
        .limit(1),
    )
    return found[0] if found else None


def enrichment_runs_since(conn: Connection, cutoff: datetime) -> list[dict[str, Any]]:
    """The enrichment runs that finished at or after ``cutoff``: ``natural_id``, ``finished_at``
    and ``summary``, oldest first. One statement."""
    return _rows(
        conn,
        select(
            enrichment_runs.c.natural_id,
            enrichment_runs.c.finished_at,
            enrichment_runs.c.summary,
        )
        .where(enrichment_runs.c.finished_at >= cutoff)
        .order_by(enrichment_runs.c.finished_at, enrichment_runs.c.natural_id),
    )


def item_enricher_ids(conn: Connection, item_ids: Sequence[int]) -> list[dict[str, Any]]:
    """Which enrichers' published builds have a per-item output for these items: ``item_id`` and
    ``enricher_id``, by item then enricher; no output body (a listing's availability flags,
    :func:`item_enrichments` reads the outputs). One statement."""
    keys = _keys(item_ids, "item ids")
    if not keys:
        return []
    statement = (
        select(enrichment_outputs.c.item_id, enrichment_outputs.c.enricher_id)
        .select_from(
            enrichment_outputs.join(
                enrichment_builds, enrichment_builds.c.build_id == enrichment_outputs.c.build_id
            )
        )
        .where(
            enrichment_builds.c.state == "published",
            enrichment_outputs.c.scope == "episode",
            enrichment_outputs.c.item_id.in_(keys),
        )
        .order_by(enrichment_outputs.c.item_id, enrichment_outputs.c.enricher_id.collate("C"))
    )
    return _rows(conn, statement)


def ingestion_run_summaries(
    conn: Connection, limit: int, *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The newest ``limit`` ingestion runs that have a summary (``run.json``'s body):
    ``natural_id``, ``summary``, ``finished_at`` and ``raw_feed_id`` (the run's source's feed id,
    the catalog's ``feed_id``; None for a run with no source), newest ``finished_at`` first. One
    statement.

    A viewer who does not see review reads only the runs of public shows (RFC-138 §3; the fable
    advisor's router sweep, 2026-12-14): not a show in review's, and not a run with no source,
    whose summary can name any show's episodes."""
    statement = (
        select(
            ingestion_runs.c.natural_id,
            ingestion_runs.c.summary,
            ingestion_runs.c.finished_at,
            sources.c.raw_feed_id,
        )
        .select_from(
            ingestion_runs.outerjoin(sources, sources.c.source_id == ingestion_runs.c.source_id)
        )
        .where(ingestion_runs.c.summary.is_not(None), ingestion_runs.c.job_kind.is_(None))
        .order_by(
            ingestion_runs.c.finished_at.desc().nulls_last(), ingestion_runs.c.natural_id.desc()
        )
        .limit(limit)
    )
    if not viewer.sees_review:
        statement = statement.where(sources.c.audience == "public")
    return _rows(conn, statement)


def search_query_counts(conn: Connection, since: datetime) -> dict[str, int]:
    """Searches per UTC day (``YYYY-MM-DD``) from ``since`` on, from ``search_queries``; a day with
    none is absent. One statement."""
    day = func.to_char(func.timezone("UTC", search_queries.c.at), "YYYY-MM-DD")
    statement = (
        select(day.label("day"), func.count().label("n"))
        .where(search_queries.c.at >= since)
        .group_by(day)
    )
    return {str(d): int(n) for d, n in conn.execute(statement).all()}


def cluster_build_meta(conn: Connection, kind: str) -> Optional[dict[str, Any]]:
    """The published cluster build's document-level fields for the file ``kind``'s clusters are
    written from (``importers.corpus_groupings``): ``stats`` (the file's scalar keys: ``model``,
    ``threshold``, ``singletons``, ``fingerprint``, ``topic_count`` and the rest), ``inputs`` (its
    ``sha256``), ``registry_state`` (the storyline registry; ``{}`` for a theme or insight
    cluster) and ``built_at``. None with no published build, or one without that file. The raw
    clustering routes' doc-level keys (database, 2026-11-30). One statement."""
    from podcast_scraper.db.importers.corpus_groupings import (
        INSIGHT_CLUSTERS,
        STORYLINES,
        THEMES,
    )

    files = {
        "theme": THEMES,
        "storyline": STORYLINES,
        "super_theme": STORYLINES,
        "insight": INSIGHT_CLUSTERS,
    }
    if kind not in files:
        raise ValueError(f"{kind!r} is not one of {sorted(files)}")
    rel = files[kind]
    row = conn.execute(
        select(
            cluster_builds.c.inputs,
            cluster_builds.c.stats,
            cluster_builds.c.registry_state,
            cluster_builds.c.built_at,
        ).where(cluster_builds.c.state == "published")
    ).first()
    if row is None or rel not in (row.stats or {}):
        return None
    return {
        "stats": dict(row.stats[rel]),
        "inputs": dict((row.inputs or {}).get(rel) or {}),
        "registry_state": dict(row.registry_state or {}) if rel == STORYLINES else {},
        "built_at": row.built_at,
    }


def cluster_history(conn: Connection, kind: str, *, viewer: Viewer) -> list[dict[str, Any]]:
    """Every clustering run of ``kind`` (``storyline`` or ``theme``) from ``cluster_events``,
    oldest first, each the history line as written (``ts`` as epoch seconds, ``kind``, its counts
    and ``changes``): Common's ``clustering_history.read``. A backfill row (one per replayed month)
    at or after the first recorded run is dropped. One statement.

    A run's changes are by id and name over every storyline the build made, a show in review's
    too (RFC-138 §3; database's audit, leak 3): for a viewer who does not see review a change
    stays only when every id it names (``id``, ``into``) is one :func:`clusters_of_kind` serves
    that viewer, so one it cannot judge (gone, absorbed, older) is dropped."""
    from podcast_scraper.db.importers.corpus_groupings import HISTORY

    backfill = HISTORY[0].rsplit("/", 1)[-1]
    rows = conn.execute(
        select(cluster_events.c.at, cluster_events.c.changes, cluster_events.c.source)
        .where(cluster_events.c.kind == kind)
        .order_by(cluster_events.c.at, cluster_events.c.event_id)
    ).all()
    runs = [r for r in rows if r.source != backfill]
    first = runs[0].at if runs else None
    kept = [r for r in rows if r.source != backfill or first is None or r.at < first]
    out = [{"ts": r.at.timestamp(), "kind": kind, **dict(r.changes or {})} for r in kept]
    if viewer.sees_review or not out:
        return out
    served = {c["natural_id"] for c in clusters_of_kind(conn, kind, viewer=viewer)}

    def seen(change: Any) -> bool:
        ids = [change.get(k) for k in ("id", "into")] if isinstance(change, dict) else [None]
        return all(i in served for i in ids if i is not None) and ids[0] is not None

    for line in out:
        if isinstance(line.get("changes"), dict):
            line["changes"] = {
                k: [c for c in v if seen(c)] if isinstance(v, list) else v
                for k, v in line["changes"].items()
            }
    return out


#: The ``item_entities`` roles that make a topic one of an item's topics: the KG's ``mentions``,
#: ``contributes_to`` and GI's ``about`` (an insight's topic with no KG node).
TOPIC_PILL_ROLES = ("mentions", "contributes_to", "about")
#: The most topics an item shows (the digest, the library and the episode detail).
TOPIC_PILL_CAP = 5


def _themes_of_canonical() -> Any:
    """``(canonical_id, natural_id, position)`` of each published theme with two or more members
    that has a member whose canonical is ``canonical_id``: the cluster side of
    :func:`item_topic_pills` and :func:`items_with_cluster_topic`."""
    member = fk_free(entities).alias("member")
    return (
        select(
            member.c.canonical_id.label("canonical_id"),
            cluster_ids.c.natural_id.label("natural_id"),
            clusters.c.position.label("position"),
        )
        .select_from(
            cluster_members.join(
                clusters,
                and_(
                    clusters.c.build_id == cluster_members.c.build_id,
                    clusters.c.cluster_id == cluster_members.c.cluster_id,
                ),
            )
            .join(cluster_ids, cluster_ids.c.cluster_id == clusters.c.cluster_id)
            .join(member, member.c.entity_id == cluster_members.c.entity_id)
        )
        .where(
            clusters.c.build_id == _published_build(),
            clusters.c.kind == "theme",
            clusters.c.member_count >= 2,
        )
    )


def _cluster_of_canonical(conn: Connection, canonical_ids: set[int]) -> dict[int, str]:
    """Each canonical's first theme by position, for :func:`item_topic_pills`. One answer for
    everyone, the public's: no theme whose id spells an unseen name (ruling (a))."""
    themes = _themes_of_canonical().subquery()
    unnamed = sorted(clusters_named_for_unseen(conn, viewer=Viewer.PUBLIC))
    cluster_of: dict[int, str] = {}
    for canonical_id, natural_id in conn.execute(
        select(themes.c.canonical_id, themes.c.natural_id)
        .where(themes.c.canonical_id.in_(canonical_ids), themes.c.natural_id.not_in(unnamed))
        .order_by(themes.c.canonical_id, themes.c.position, themes.c.natural_id.collate("C"))
    ).all():
        cluster_of.setdefault(int(canonical_id), str(natural_id))
    return cluster_of


def item_topic_pills(
    conn: Connection,
    item_ids: Sequence[int],
    cap: int = TOPIC_PILL_CAP,
    *,
    themes: bool = True,
) -> dict[int, list[dict[str, Any]]]:
    """Each item's topics as the listener sees them (operator, 2026-11-30: one answer for an
    episode's topics; docs/wip/topic-pills-decision-20261130.md), ``item_id`` → at most ``cap``
    pills ``{topic_id, label, in_topic_cluster, topic_cluster_compound_id}``; an item with none is
    left out. Two statements, none for no items.

    - The topics are the item's ``item_entities`` rows of :data:`TOPIC_PILL_ROLES` on a topic,
      one per canonical: the pill's ``topic_id`` is the canonical's natural id, the id the graph
      serves, never an alias's; ``label`` is :func:`shown_label`'s.
    - Ordered by the item's KG node position (the lowest of the canonical's members on the item);
      a topic with no KG node on the item (GI's ``about`` alone) comes after, by label.
    - A topic is in a cluster when its canonical is the canonical of a member of a theme of the
      published cluster build: the topic's membership, not the episode's, so no member's
      ``episode_ids`` are read (database, 2026-11-30).
    - A theme with fewer than two members is not a cluster (a one-topic theme never showed).
    - A topic in two or more themes takes the first by ``clusters.position``, the file's order.
    - Clustered topics first, each block in the order above; then ``cap``.
    - ``themes=False`` (no installed extension provides groupings, ADR-168 decision 1): no topic
      is in a cluster and no theme is read, one statement.
    """
    keys = _keys(item_ids, "item ids")
    if not keys:
        return {}
    written = fk_free(entities).alias("written")
    canon = fk_free(entities).alias("canon")
    grouped = (
        select(
            item_entities.c.item_id,
            written.c.canonical_id,
            func.min(item_nodes.c.position).label("position"),
        )
        .select_from(
            item_entities.join(written, written.c.entity_id == item_entities.c.entity_id).outerjoin(
                item_nodes,
                and_(
                    item_nodes.c.item_id == item_entities.c.item_id,
                    item_nodes.c.entity_id == item_entities.c.entity_id,
                ),
            )
        )
        .where(
            item_entities.c.item_id.in_(keys),
            item_entities.c.role.in_(TOPIC_PILL_ROLES),
            written.c.type == "topic",
        )
        .group_by(item_entities.c.item_id, written.c.canonical_id)
        .subquery()
    )
    found = _rows(
        conn,
        select(
            grouped.c.item_id,
            grouped.c.canonical_id,
            grouped.c.position,
            canon.c.natural_id,
            _shown_label_of(canon).label("label"),
        ).join(canon, canon.c.entity_id == grouped.c.canonical_id),
    )
    if not found:
        return {}
    cluster_of = (
        _cluster_of_canonical(conn, {row["canonical_id"] for row in found}) if themes else {}
    )
    by_item: dict[int, list[dict[str, Any]]] = {}
    for row in found:
        by_item.setdefault(int(row["item_id"]), []).append(row)
    out: dict[int, list[dict[str, Any]]] = {}
    for item_id, topics in by_item.items():
        topics.sort(
            key=lambda r: (r["position"] is None, r["position"] or 0, r["label"], r["natural_id"])
        )
        pills = [
            {
                "topic_id": r["natural_id"],
                "label": r["label"],
                "in_topic_cluster": r["canonical_id"] in cluster_of,
                "topic_cluster_compound_id": cluster_of.get(r["canonical_id"]),
            }
            for r in topics
        ]
        pills.sort(key=lambda p: not p["in_topic_cluster"])
        out[item_id] = pills[:cap]
    return out


def items_with_cluster_topic(conn: Connection, *, viewer: Viewer) -> set[int]:
    """The served items with a topic in a cluster, by :func:`item_topic_pills`'s rule (the
    library's "clustered episodes only"): an EXISTS over the same theme join, so the filter and the
    pills agree on every item, whatever the cap; the pills' theme ids, the public's. One
    statement, after :func:`clusters_named_for_unseen`'s."""
    written = fk_free(entities).alias("written")
    themes = _themes_of_canonical().subquery()
    unnamed = sorted(clusters_named_for_unseen(conn, viewer=Viewer.PUBLIC))
    statement = (
        select(item_entities.c.item_id)
        .distinct()
        .join(written, written.c.entity_id == item_entities.c.entity_id)
        .join(content_items, content_items.c.item_id == item_entities.c.item_id)
        .where(
            item_entities.c.role.in_(TOPIC_PILL_ROLES),
            written.c.type == "topic",
            _served(content_items, viewer),
            select(themes.c.canonical_id)
            .where(
                themes.c.canonical_id == written.c.canonical_id,
                themes.c.natural_id.not_in(unnamed),
            )
            .exists(),
        )
    )
    return {int(item_id) for (item_id,) in conn.execute(statement).all()}


def topic_group_labels(conn: Connection) -> dict[str, list[str]]:
    """Each topic's written id to the labels of every topic in its canonical's group (itself
    included), sorted: a topic scope matched against a topic finds it by any of its group's
    spellings (search's topic filter served from rows; database, 2026-11-30: a topic is its
    canonical group). One statement."""
    member = fk_free(entities).alias("member")
    statement = (
        select(entities.c.natural_id, member.c.label)
        .join(member, member.c.canonical_id == entities.c.canonical_id)
        .where(entities.c.type == "topic", member.c.type == "topic")
    )
    out: dict[str, set[str]] = {}
    for natural_id, label in conn.execute(statement).all():
        if label:
            out.setdefault(natural_id, set()).add(label)
    return {natural_id: sorted(labels) for natural_id, labels in out.items()}


_ASSET = (assets.c.path, assets.c.content_type, assets.c.attrs)


def _asset(row: Any) -> dict[str, Any]:
    return {"path": row.path, "content_type": row.content_type, "attrs": row.attrs}


def owner_assets(
    conn: Connection, owner_kind: str, role: str, owner_ids: Collection[int]
) -> dict[int, dict[str, Any]]:
    """The ``assets`` row of each owner (``source``/``item`` id) in ``role``: owner id to
    ``path`` (relative to ``settings.assets_root()``), ``content_type`` and ``attrs``; an owner
    with none is left out. One statement."""
    wanted = sorted(set(owner_ids))
    if not wanted:
        return {}
    rows = conn.execute(
        select(assets.c.owner_id, *_ASSET).where(
            assets.c.owner_kind == owner_kind,
            assets.c.role == role,
            assets.c.owner_id.in_(wanted),
        )
    ).all()
    return {int(r.owner_id): _asset(r) for r in rows}


def entity_assets(
    conn: Connection, role: str, natural_ids: Collection[str]
) -> dict[str, dict[str, Any]]:
    """A person's ``photo`` or an org's ``logo`` by written id (``person:<slug>``,
    ``org:<slug>``), as :func:`owner_assets` gives it, with ``attrs`` the licence and artist the
    image is shown with. An id finds its canonical group's image: its own first, then the
    canonical's, then a member's by written id; keyed by the id asked for. An entity whose group
    has none is left out. ``path`` is a store path: ``corpus_assets.asset_file`` names its file.
    One statement."""
    wanted = sorted(set(natural_ids))
    if not wanted:
        return {}
    asked, member = fk_free(entities).alias("asked"), fk_free(entities).alias("member")
    rows = conn.execute(
        select(asked.c.natural_id, *_ASSET)
        .ext(distinct_on(asked.c.natural_id))
        .select_from(
            asked.join(member, member.c.canonical_id == asked.c.canonical_id).join(
                assets, assets.c.owner_id == member.c.entity_id
            )
        )
        .where(
            assets.c.owner_kind == "entity",
            assets.c.role == role,
            asked.c.natural_id.in_(wanted),
        )
        .order_by(
            asked.c.natural_id,
            (member.c.entity_id == asked.c.entity_id).desc(),
            (member.c.entity_id == member.c.canonical_id).desc(),
            member.c.natural_id,
        )
    ).all()
    return {r.natural_id: _asset(r) for r in rows}


def _topic_key_of(value: Any) -> Any:
    """``search.episode_gi.topic_key`` in SQL: lowercased, hyphens as spaces, whitespace runs as
    one space."""
    return func.lower(
        func.btrim(func.regexp_replace(func.replace(value, "-", " "), r"\s+", " ", "g"))
    )


def _topic_key_contains(value: Any, key: str) -> Any:
    """``strpos(_topic_key_of(value), key) > 0``, its regular expression run only where every word
    of ``key`` is in ``lower(value)``, which holds wherever the key does: ``_topic_key_of`` only
    turns hyphens and whitespace runs into one space, so a word of ``key`` (split on its spaces) is
    in ``lower(value)`` as written. The regular expression over every entity was 200-250 ms a scan
    on g66 (database's review R4, 2026-12-03)."""
    exact = func.strpos(_topic_key_of(value), key) > 0
    words = [word for word in key.split(" ") if word]
    if not words:
        return exact
    present = and_(*(func.strpos(func.lower(value), word) > 0 for word in words))
    return case((present, exact), else_=false())


def _speaker_canonicals(conn: Connection, key: str) -> set[str]:
    """The written ids of the person canonicals whose group (the canonical and every id joined to
    it, ``entity_id_map``'s members) has an id containing ``key``, lowercased: the people a speaker
    scope finds."""
    canon, member = fk_free(entities).alias("canon"), fk_free(entities).alias("member")
    in_group = (
        select(literal(1))
        .where(
            member.c.canonical_id == canon.c.entity_id,
            member.c.type == "person",
            func.strpos(func.lower(member.c.natural_id), key) > 0,
        )
        .exists()
    )
    statement = select(canon.c.natural_id).where(
        canon.c.type == "person", canon.c.canonical_id == canon.c.entity_id, in_group
    )
    return {natural_id for (natural_id,) in conn.execute(statement)}


def _topics_matching(key: str, column: str = "entity_id") -> Any:
    """The topics (``column`` of ``entities``) whose id, label or canonical group's label contains
    ``key``, all compared as ``topic_key``s: a group by its members' labels."""
    w, g = fk_free(entities).alias("w"), fk_free(entities).alias("g")
    groups = select(g.c.canonical_id).where(
        g.c.type == "topic", _topic_key_contains(g.c.label, key)
    )
    return select(w.c[column]).where(
        func.left(w.c.natural_id, 6) == "topic:",
        or_(
            _topic_key_contains(w.c.natural_id, key),
            _topic_key_contains(w.c.label, key),
            and_(w.c.type == "topic", w.c.canonical_id.in_(groups)),
        ),
    )


def _about_topic_matching(i: Any, key: str) -> Any:
    """Whether insight ``i`` is ABOUT a topic :func:`_topics_matching` finds. The matching topics
    are found once, over the entities, then joined to the mentions."""
    m = fk_free(insight_mentions).alias("m")
    return (
        select(literal(1))
        .where(
            m.c.insight_id == i.c.insight_id,
            m.c.kind == "ABOUT",
            m.c.entity_id.in_(_topics_matching(key)),
        )
        .exists()
    )


def topic_scope_canonicals(conn: Connection, topic_key: str) -> list[str]:
    """The canonical topics' natural ids of every group with a topic :func:`_topics_matching`
    finds for ``topic_key`` (``search.episode_gi.topic_key`` of the scope): the ``kg_topic`` index
    rows a topic scope can match, since the index names a topic by its canonical (plan row 22,
    M1), and the same topics :func:`insight_scope_matches` finds insights ABOUT. One
    statement."""
    canon = fk_free(entities).alias("canon")
    statement = (
        select(canon.c.natural_id)
        .where(canon.c.entity_id.in_(_topics_matching(topic_key, "canonical_id")))
        .order_by(canon.c.natural_id)
    )
    return [natural_id for (natural_id,) in conn.execute(statement)]


def _spoken_by_any(i: Any, canonicals: Collection[str]) -> Any:
    """Whether insight ``i`` is attributed (:func:`~podcast_scraper.db.graph.first_speaker`) to
    one of these canonical written ids, read from ``insight_attribution``, where the rule is stored
    and ``db check-corpus`` (``attribution_is_first_speaker``) holds it for every shown insight: the
    people's insights are an index range, where :func:`first_speaker` per insight read every served
    insight's quotes (2.5 s for one person on the prod snapshot)."""
    a, canon = fk_free(insight_attribution).alias("a"), fk_free(entities).alias("canon")
    return i.c.insight_id.in_(
        select(a.c.insight_id)
        .join(canon, canon.c.entity_id == a.c.person_id)
        .where(canon.c.natural_id == any_(literal(sorted(canonicals), ARRAY(Text))))
    )


#: The most canonicals a speaker or topic scope may match. On the prod snapshot (plan row 38) a
#: name matched up to 708 people ("jo") and topic=ai 4,516 topics; speaker=a matched 11,545 people
#: and topic=a 34,062 topics, whose insights read in 2.9 s and 4.6 s, at the 5 s statement timeout.
MAX_SCOPE_CANONICALS = 10_000


class ScopeTooBroad(ValueError):
    """A speaker or topic scope matched more canonicals than :data:`MAX_SCOPE_CANONICALS`: the
    client's to narrow (the API's 400)."""

    def __init__(self, scope: str, key: str, matched: int):
        super().__init__(
            f"the {scope} filter {key!r} matches {matched} canonical entities, more than "
            f"{MAX_SCOPE_CANONICALS}: narrow it"
        )
        self.scope, self.key, self.matched = scope, key, matched


def _check_scope(scope: str, key: str, matched: int) -> None:
    if matched > MAX_SCOPE_CANONICALS:
        raise ScopeTooBroad(scope, key, matched)


def insight_scope_matches(
    conn: Connection,
    *,
    speaker_key: Optional[str] = None,
    topic_key: Optional[str] = None,
    viewer: Viewer,
) -> set[tuple[str, str]]:
    """``(item natural id, insight natural id)`` of every insight search shows in a speaker or
    topic scope (both given: both hold), over the items search serves GI for
    (:func:`gi_content_types`, served): the insights of :func:`item_insights`
    (``graph.insight_shown``) that are ``attributed`` (:func:`_attribute`, on the same quote
    speakers) and

    - for ``speaker_key`` (lowercased by the caller, a substring): have a supporting quote whose
      speaker's canonical group (the canonical's id and every id joined to it) has an id
      containing it, as ``search.episode_gi.speaker_ids`` reads them;
    - for ``topic_key`` (``search.episode_gi.topic_key`` of the scope, a substring): are ABOUT a
      topic whose id, label or canonical group's label contains it, hyphen- and
      whitespace-insensitively (:func:`_topic_key_of`).

    Search builds GI only for the items this returns, not for the whole corpus. A scope matching
    more canonicals than :data:`MAX_SCOPE_CANONICALS` raises :class:`ScopeTooBroad` before the
    insights are read. Two statements for a speaker or a topic scope, three for both; none for
    neither."""
    if speaker_key is None and topic_key is None:
        return set()
    canonicals: set[str] = set()
    i, c = fk_free(insights).alias("i"), fk_free(content_items).alias("c")
    where = []
    if speaker_key is not None:
        canonicals = _speaker_canonicals(conn, speaker_key)
        _check_scope("speaker", speaker_key, len(canonicals))
        if not canonicals:
            return set()
        where.append(_spoken_by_any(i, canonicals))
    if topic_key is not None:
        groups = _topics_matching(topic_key, "canonical_id").subquery("groups")
        matched = conn.execute(select(func.count(distinct(groups.c.canonical_id)))).scalar_one()
        _check_scope("topic", topic_key, int(matched))
        if not matched:
            return set()
        where.append(_about_topic_matching(i, topic_key))
    quotes_of = _quotes_of(i, ("speaker_natural_id", "speaker"), viewer=viewer)
    if speaker_key is None:
        # An insight with a stored attribution has a named quote (graph.first_speaker, which
        # ``db check-corpus`` holds for every shown insight), so it is attributed unless routed
        # ``connect``: its quotes are not read. They were 2.3 s of 2.6 s for topic=ai on g66
        # (database's review R7).
        named = (
            select(literal(1)).where(insight_attribution.c.insight_id == i.c.insight_id).exists()
        )
        quotes_of = case((named, null()), else_=quotes_of)
    statement = (
        select(
            c.c.natural_id.label("item"),
            i.c.natural_id.label("insight"),
            i.c.surfaceable,
            i.c.routing_tag,
            quotes_of.label("quotes"),
        )
        .select_from(i.join(c, c.c.item_id == i.c.item_id))
        .where(
            insight_shown(i, viewer=viewer),
            c.c.has_gi,
            _served(c, viewer),
            c.c.content_type.in_(gi_content_types()),
            i.c.routing_tag.is_distinct_from("connect"),
            *where,
        )
    )
    out: set[tuple[str, str]] = set()
    for item, insight, surfaceable, routing_tag, quotes in conn.execute(statement):
        if quotes is None and speaker_key is None:
            out.add((str(item), str(insight)))
            continue
        row = {"surfaceable": surfaceable, "routing_tag": routing_tag, "quotes": quotes}
        _attribute(row)
        if not row["attributed"]:
            continue
        # Judged after _attribute, which drops a raw diarization label's speaker.
        if speaker_key is not None and not any(
            q["speaker_natural_id"] in canonicals for q in quotes
        ):
            continue
        out.add((str(item), str(insight)))
    return out


def shown_quote_speakers(conn: Connection, *, viewer: Viewer) -> dict[str, str]:
    """Each speaker a shown quote of a shown insight names, over the items with GI that search
    serves (:func:`gi_content_types`, served): the canonical's id and :func:`shown_label`, or ""
    with none. These are the Person nodes ``gi_artifacts_from_rows`` gives a ``SPOKEN_BY`` edge
    (a raw diarization label is no speaker, :func:`_attribute`), read without the GI: the corpus
    graph's host facts ask only who speaks. One statement."""
    i, c = fk_free(insights).alias("i"), fk_free(content_items).alias("c")
    ev, sup = fk_free(evidence).alias("ev"), fk_free(insight_support).alias("sup")
    spk, canon = fk_free(entities).alias("spk"), fk_free(entities).alias("canon")
    statement = (
        select(canon.c.natural_id, _shown_label_of(canon))
        .distinct()
        .select_from(
            i.join(c, c.c.item_id == i.c.item_id)
            .join(sup, sup.c.insight_id == i.c.insight_id)
            .join(ev, ev.c.evidence_id == sup.c.evidence_id)
            .join(spk, spk.c.entity_id == ev.c.speaker_id)
            .join(canon, canon.c.entity_id == spk.c.canonical_id)
        )
        .where(
            insight_shown(i, viewer=viewer),
            quote_shown(ev, viewer=viewer),
            c.c.has_gi,
            _served(c, viewer),
            c.c.content_type.in_(gi_content_types()),
        )
    )
    return {
        str(natural_id): label or ""
        for natural_id, label in conn.execute(statement)
        if not is_raw_speaker_label(label)
    }


def speaker_sources(conn: Connection) -> dict[str, frozenset[int]]:
    """:func:`shown_quote_speakers` over every served item whoever views it (``Viewer.ADMIN``),
    each speaker with the sources (shows) they speak in: the host facts decide a host's demotion
    per viewer from it, a show in review counting only for a viewer who sees it. One statement."""
    from podcast_scraper.db.viewer import Viewer

    i, c = fk_free(insights).alias("i"), fk_free(content_items).alias("c")
    ev, sup = fk_free(evidence).alias("ev"), fk_free(insight_support).alias("sup")
    spk, canon = fk_free(entities).alias("spk"), fk_free(entities).alias("canon")
    statement = (
        select(canon.c.natural_id, _shown_label_of(canon), c.c.source_id)
        .distinct()
        .select_from(
            i.join(c, c.c.item_id == i.c.item_id)
            .join(sup, sup.c.insight_id == i.c.insight_id)
            .join(ev, ev.c.evidence_id == sup.c.evidence_id)
            .join(spk, spk.c.entity_id == ev.c.speaker_id)
            .join(canon, canon.c.entity_id == spk.c.canonical_id)
        )
        .where(
            insight_shown(i, viewer=Viewer.ADMIN),
            quote_shown(ev, viewer=Viewer.ADMIN),
            c.c.has_gi,
            _served(c, Viewer.ADMIN),
            c.c.content_type.in_(gi_content_types()),
            c.c.source_id.is_not(None),
        )
    )
    found: dict[str, set[int]] = {}
    for natural_id, label, source_id in conn.execute(statement):
        if not is_raw_speaker_label(label):
            found.setdefault(str(natural_id), set()).add(int(source_id))
    return {speaker: frozenset(sources) for speaker, sources in found.items()}


def visible_sources(conn: Connection, *, viewer: Viewer) -> frozenset[int]:
    """The sources (shows) with a served item ``viewer`` may see."""
    c = fk_free(content_items).alias("c")
    statement = (
        select(c.c.source_id).distinct().where(_served(c, viewer), c.c.source_id.is_not(None))
    )
    return frozenset(int(s) for s in conn.execute(statement).scalars())


#: ``scope_items``'s second hops: the entities the seed insights mention (``mentions``: the
#: insights of ``insight_ids`` and of the items of ``item_natural_ids``), or the topics of the
#: insights the seed people's quotes support (``spoken_topics``).
SECOND_HOPS = ("mentions", "spoken_topics")


def _naming(members: Any) -> list[Any]:
    """The items that name any entity of ``members``: a KG link (``item_entities``), a role
    (``person_roles``), an insight's mention (``insight_mentions``) or a quote's speaker
    (``evidence``). Each holds pairs no other one does (on the prod snapshot, 829 bylines, 197
    speakers and 138 hosts have no ``item_entities`` row)."""
    return [
        select(item_entities.c.item_id).where(item_entities.c.entity_id.in_(members)),
        select(person_roles.c.item_id).where(person_roles.c.person_id.in_(members)),
        select(insight_mentions.c.item_id).where(insight_mentions.c.entity_id.in_(members)),
        select(evidence.c.item_id).where(evidence.c.speaker_id.in_(members)),
    ]


def _group_members(entity_ids: Any) -> Any:
    """The entities in the canonical groups of ``entity_ids`` (a select of entity ids)."""
    seeds = select(entities.c.canonical_id).where(entities.c.entity_id.in_(entity_ids))
    return select(entities.c.entity_id).where(entities.c.canonical_id.in_(seeds))


def scope_items(
    conn: Connection,
    *,
    entity_ids: Collection[str] = (),
    insight_ids: Collection[str] = (),
    source_ids: Collection[str] = (),
    item_natural_ids: Collection[str] = (),
    second_hop: Optional[str] = None,
    content_types: Collection[str],
    limit: int,
    gi_types: Collection[str] = (),
    viewer: Viewer,
) -> tuple[list[int], bool]:
    """The served items of ``content_types``, and those of ``gi_types`` with GI, that a graph of
    these subjects reads, at most ``limit``, and whether more exist. The seeds: the items naming
    the canonical groups of ``entity_ids`` (:func:`_naming`), the items of the insights
    ``insight_ids``, of the sources ``source_ids`` and the items ``item_natural_ids``. A
    ``second_hop`` (:data:`SECOND_HOPS`) adds the items naming the groups of the entities it
    reaches from the seeds. Seeds first, then newest first (``published_at``, then item id), so
    the cap never drops a seed for a second-hop item. One statement."""
    if second_hop is not None and second_hop not in SECOND_HOPS:
        raise ValueError(f"unknown second hop: {second_hop!r}")
    entity_keys = sorted({str(n) for n in entity_ids})
    insight_keys = sorted({str(n) for n in insight_ids})
    source_keys = sorted({str(n) for n in source_ids})
    item_keys = sorted({str(n) for n in item_natural_ids})
    if not (entity_keys or insight_keys or source_keys or item_keys):
        return [], False
    c = content_items
    members = _group_members(
        select(entities.c.entity_id).where(entities.c.natural_id.in_(entity_keys))
    )
    seed_insights = select(insights.c.insight_id).where(
        or_(
            insights.c.natural_id.in_(insight_keys),
            insights.c.item_id.in_(select(c.c.item_id).where(c.c.natural_id.in_(item_keys))),
        )
    )
    seeds = union(
        *_naming(members),
        select(insights.c.item_id).where(insights.c.natural_id.in_(insight_keys)),
        select(c.c.item_id)
        .join(sources, sources.c.source_id == c.c.source_id)
        .where(sources.c.natural_id.in_(source_keys)),
        select(c.c.item_id).where(c.c.natural_id.in_(item_keys)),
    ).subquery("seeds")
    naming: Any = select(seeds.c.item_id)
    if second_hop == "mentions":
        hubs = select(insight_mentions.c.entity_id).where(
            insight_mentions.c.insight_id.in_(seed_insights)
        )
        naming = union(naming, *_naming(_group_members(hubs)))
    elif second_hop == "spoken_topics":
        spoken = (
            select(insight_support.c.insight_id)
            .join(evidence, evidence.c.evidence_id == insight_support.c.evidence_id)
            .where(evidence.c.speaker_id.in_(members))
        )
        hubs = select(insight_mentions.c.entity_id).where(
            insight_mentions.c.kind == "ABOUT", insight_mentions.c.insight_id.in_(spoken)
        )
        naming = union(naming, *_naming(_group_members(hubs)))
    is_seed = c.c.item_id.in_(select(seeds.c.item_id))
    rows = conn.execute(
        select(c.c.item_id)
        .where(
            c.c.item_id.in_(naming),
            _served(c, viewer),
            or_(
                c.c.content_type.in_(sorted(content_types)),
                and_(c.c.has_gi, c.c.content_type.in_(sorted(gi_types))),
            ),
        )
        .order_by(
            case((is_seed, 0), else_=1),
            c.c.published_at.desc().nulls_last(),
            c.c.item_id.desc(),
        )
        .limit(limit + 1)
    ).scalars()
    found = [int(i) for i in rows]
    return found[:limit], len(found) > limit


def undecided_canonicals(conn: Connection) -> set[str]:
    """The written ids of the canonical entities whose cluster in the published identity build has
    an undecided display: no ``display_evidence`` (``{}``, the identity writer's marker), which
    :func:`shown_label` ignores the ``display_name`` of. Every scope; none with no published build.
    One statement."""
    cluster, canon = fk_free(identity_clusters).alias("cluster"), fk_free(entities).alias("canon")
    published = (
        select(identity_builds.c.build_id)
        .where(identity_builds.c.state == "published")
        .scalar_subquery()
    )
    statement = (
        select(canon.c.natural_id)
        .join(cluster, cluster.c.canonical_id == canon.c.entity_id)
        .where(
            cluster.c.build_id == published,
            cluster.c.display_evidence == cast(literal("{}"), JSONB),
        )
    )
    from podcast_scraper.db.engines import bulk_rows

    return {natural_id for (natural_id,) in bulk_rows(conn, statement)}
