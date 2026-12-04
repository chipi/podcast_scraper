"""The nightly's inputs from corpus rows (plan row 24, item 7), under ``corpus_served_from_rows``.

A bundle is a served item with a metadata path: it carries the item's id, and its GI, KG and
bridge paths are ``None``; its ``metadata_path`` is where the files run would have read the
metadata, under the corpus root given, and is used only as the place its episode outputs are
written. The loaders read each document by the item's id: the KG and GI as ``artifacts_from_rows``
builds them, the bridge as its ``item_sidecars`` row holds it, and of the metadata only what an
enricher reads (``tests/integration/enrichment/test_loaders_over_rows.py`` lists it).

What the files run read back from its own outputs comes from rows too: the published build and,
beside it, the input fingerprints its episode envelopes were stamped with (``corpus_meta``
``enrichment_inputs:<id>``, keyed by item natural id, written in the publish's transaction, or
by ``db seed-enrichment-inputs`` for a build imported from files); a corpus enricher's previous
output; the delta cursors and the derivation manifest (``corpus_meta``).
"""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy import and_, select

from podcast_scraper.enrichment.protocol import EpisodeArtifactBundle


def _connection() -> Any:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    return read_connection(corpus_ro_engine())


@contextmanager
def _using(conn: Any) -> Iterator[Any]:
    """``conn`` when given (the seed reads in its own transaction), else a read connection."""
    with nullcontext(conn) if conn is not None else _connection() as used:
        yield used


def bundles_from_rows(corpus_root: Path, conn: Any = None) -> list[EpisodeArtifactBundle]:
    """One bundle per served item with a ``metadata_relative_path``, in path order; read on
    ``conn`` when given."""
    from podcast_scraper.db.intents import _served
    from podcast_scraper.db.schema import content_items

    relpath = content_items.c.type_attrs["metadata_relative_path"].astext
    with _using(conn) as conn:
        rows = conn.execute(
            select(content_items.c.item_id, content_items.c.external_item_id, relpath)
            .where(and_(_served(content_items), relpath.is_not(None)))
            .order_by(relpath)
        ).all()
    out = []
    for item_id, external_id, rel in rows:
        meta = Path(corpus_root) / str(rel)
        stem = meta.name[: -len(".metadata.json")] if meta.name.endswith(".metadata.json") else ""
        out.append(
            EpisodeArtifactBundle(
                metadata_path=meta,
                gi_path=None,
                kg_path=None,
                bridge_path=None,
                episode_id=str(external_id or stem),
                stem=stem or meta.stem,
                item_id=int(item_id),
            )
        )
    return out


def kg_doc(item_id: int, conn: Any = None) -> dict[str, Any]:
    """The item's KG as ``artifacts_from_rows`` builds it; ``{}`` when it has none."""
    from podcast_scraper.db.artifacts_from_rows import kg_from_rows

    with _using(conn) as conn:
        return kg_from_rows(conn, item_id) or {}


def gi_doc(item_id: int, conn: Any = None) -> dict[str, Any]:
    """The item's GI as ``artifacts_from_rows`` builds it for the enrichers, every current
    insight grounded or not, as the file holds them (plan row 31); ``{}`` when it has none.
    The nightly's enrichers (``_loaders``), the input fingerprint (``staleness``) and the delta
    hash (``corpus_delta``) all read this one document."""
    from podcast_scraper.db.artifacts_from_rows import gi_from_rows

    with _using(conn) as conn:
        return gi_from_rows(conn, item_id, shown_only=False) or {}


def bridge_doc(item_id: int) -> dict[str, Any]:
    """The item's bridge as its ``item_sidecars`` row holds it; ``{}`` when it has none."""
    from podcast_scraper.db.schema import item_sidecars

    with _connection() as conn:
        body = conn.execute(
            select(item_sidecars.c.body).where(
                item_sidecars.c.item_id == item_id, item_sidecars.c.kind == "bridge"
            )
        ).scalar_one_or_none()
    return body if isinstance(body, dict) else {}


def metadata_doc(item_id: int) -> dict[str, Any]:
    """The metadata an enricher reads: the episode's id, published instant (UTC, ISO 8601; the
    import keeps the instant, not the string the file wrote) and duration."""
    from podcast_scraper.db.schema import content_items

    c = content_items.c
    with _connection() as conn:
        row = conn.execute(
            select(c.external_item_id, c.published_at, c.duration_s).where(c.item_id == item_id)
        ).first()
    if row is None:
        return {}
    episode: dict[str, Any] = {"episode_id": row.external_item_id}
    if row.published_at is not None:
        episode["published_date"] = row.published_at.isoformat()
    if row.duration_s is not None:
        episode["duration_seconds"] = row.duration_s
    return {"episode": episode}


def canonical(doc: Any) -> bytes:
    """A document's canonical JSON (sorted keys, no spaces): what its fingerprint hashes."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


@dataclass(frozen=True)
class Previous:
    """What the published build of an enricher holds for one episode: the build, the inputs map
    beside it (``None`` when the stored one names another build), the episode's envelope, and the
    item's natural id, which keys the map."""

    build_id: Optional[int]
    inputs: Optional[dict[str, Any]]
    envelope: Optional[dict[str, Any]]
    natural_id: Optional[str] = None


def previous(enricher_id: str, item_id: int) -> Previous:
    """The published build of ``enricher_id``, its inputs map and the item's envelope, read in one
    transaction, so the map and the build are the ones published together."""
    from podcast_scraper.db.enrichment_envelopes import episode_envelope
    from podcast_scraper.db.enrichment_rows import inputs_key
    from podcast_scraper.db.schema import content_items, corpus_meta, enrichment_builds

    b = enrichment_builds.c
    with _connection() as conn:
        build_id = conn.execute(
            select(b.build_id).where(b.enricher_id == enricher_id, b.state == "published")
        ).scalar_one_or_none()
        if build_id is None:
            return Previous(None, None, None)
        stored = conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == inputs_key(enricher_id))
        ).scalar_one_or_none()
        envelope = episode_envelope(conn, item_id, enricher_id)
        natural_id = conn.execute(
            select(content_items.c.natural_id).where(content_items.c.item_id == item_id)
        ).scalar_one_or_none()
    inputs = stored if isinstance(stored, dict) and stored.get("build_id") == build_id else None
    return Previous(int(build_id), inputs, envelope, natural_id)


def corpus_previous(enricher_id: str) -> Optional[dict[str, Any]]:
    """A corpus-scope enricher's published envelope, its previous output."""
    from podcast_scraper.db.enrichment_envelopes import corpus_envelope

    with _connection() as conn:
        return corpus_envelope(conn, enricher_id)


def meta_value(key: str) -> Any:
    """The ``corpus_meta`` value of ``key``, or ``None``."""
    from podcast_scraper.db.schema import corpus_meta

    with _connection() as conn:
        return conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == key)
        ).scalar_one_or_none()


def put_meta(key: str, value: Any) -> None:
    """Write ``key``'s ``corpus_meta`` value in its own transaction, on the pipeline engine."""
    from sqlalchemy import func
    from sqlalchemy.dialects.postgresql import insert

    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.schema import corpus_meta

    statement = insert(corpus_meta).values(key=key, value=value)
    with pipeline_rw_engine().begin() as conn:
        conn.execute(
            statement.on_conflict_do_update(
                index_elements=[corpus_meta.c.key],
                set_={"value": statement.excluded.value, "updated_at": func.now()},
            )
        )
