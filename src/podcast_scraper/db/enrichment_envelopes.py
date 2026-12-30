"""A corpus-scope enricher's envelope reassembled from its published build's rows.

The import (``importers.corpus_enrichments``) keeps an envelope's ``data`` as the corpus row, less
the parts read per entity or per pair, which are rows of their own with their list position. This
reads them back into the envelope's shape: per-entity records and pairs in file order, each
pair in its written orientation, its entity ids through ``entities``.

Not reassembled, as no row holds them: the run's own fields (``duration_ms``, ``retry_count``,
``records_written``, ``error``, ``circuit_state``, ``derived``, ``schema_version``), which belong
to the run, not the output; and an element the import refused (one naming an entity the corpus has
no row for). ``computed_at`` is the same instant, in one format.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import and_, select
from sqlalchemy.engine import Connection

from podcast_scraper.db.graph import of_no_dataset
from podcast_scraper.db.importers.corpus_enrichments import PAIRS, PER_ENTITY
from podcast_scraper.db.intents import written_pairs
from podcast_scraper.db.schema import enrichment_builds, enrichment_outputs, entities


def _per_entity(conn: Connection, build_id: int, key: str) -> List[Dict[str, Any]]:
    o = enrichment_outputs
    rows = conn.execute(
        select(entities.c.natural_id, o.c.output)
        .select_from(o.join(entities, entities.c.entity_id == o.c.entity_id))
        .where(
            o.c.build_id == build_id,
            o.c.scope == "entity",
            of_no_dataset(entities.c.entity_id),
            of_no_dataset(entities.c.canonical_id),
        )
        .order_by(o.c.position.asc().nulls_last(), o.c.entity_id)
    )
    return [{key: natural_id, **dict(output or {})} for natural_id, output in rows]


def _pairs(conn: Connection, enricher_id: str) -> List[Dict[str, Any]]:
    a_key, b_key, score_key = PAIRS[enricher_id]
    out = []
    for row in written_pairs(conn, enricher_id):
        score = float(row["score"])
        pair: Dict[str, Any] = {
            a_key: row["a"],
            b_key: row["b"],
            score_key: int(score) if score.is_integer() else score,
        }
        pair.update(row["detail"])
        out.append(pair)
    return out


def corpus_envelope(conn: Connection, enricher_id: str) -> Optional[Dict[str, Any]]:
    """The envelope of ``enricher_id``'s published build, or None when it has none."""
    b = enrichment_builds
    build = conn.execute(
        select(b.c.build_id, b.c.enricher_version, b.c.computed_at).where(
            and_(b.c.enricher_id == enricher_id, b.c.state == "published")
        )
    ).first()
    if build is None:
        return None
    corpus_row = conn.execute(
        select(enrichment_outputs.c.output).where(
            enrichment_outputs.c.build_id == build.build_id,
            enrichment_outputs.c.scope == "corpus",
        )
    ).scalar_one_or_none()
    data: Dict[str, Any] = dict(corpus_row or {})
    if enricher_id in PER_ENTITY:
        listed, key = PER_ENTITY[enricher_id]
        data[listed] = _per_entity(conn, build.build_id, key)
    if enricher_id in PAIRS:
        data["pairs"] = _pairs(conn, enricher_id)
    computed = build.computed_at
    return {
        "enricher_id": enricher_id,
        "enricher_version": build.enricher_version,
        "computed_at": computed.isoformat() if computed is not None else None,
        "status": "ok",
        "data": data,
    }


def corpus_enricher_ids(conn: Connection) -> List[str]:
    """The enrichers whose published build has a corpus output, by id."""
    o, b = enrichment_outputs, enrichment_builds
    return list(
        conn.execute(
            select(o.c.enricher_id)
            .distinct()
            .select_from(o.join(b, b.c.build_id == o.c.build_id))
            .where(b.c.state == "published", o.c.scope == "corpus")
            .order_by(o.c.enricher_id)
        ).scalars()
    )


def episode_envelope(conn: Connection, item_id: int, enricher_id: str) -> Optional[Dict[str, Any]]:
    """The episode-scope envelope of ``enricher_id`` for one item from its published build (the
    import keeps the file's ``data`` as the output), or None when it has none. ``computed_at`` is
    the build's: the newest of its envelopes', not this item's own."""
    from podcast_scraper.db.intents import item_enrichments

    found = item_enrichments(conn, [item_id], [enricher_id])
    if not found:
        return None
    row = found[0]
    computed = row["computed_at"]
    return {
        "enricher_id": enricher_id,
        "enricher_version": row["enricher_version"],
        "computed_at": computed.isoformat() if computed is not None else None,
        "status": "ok",
        "data": row["output"],
    }
