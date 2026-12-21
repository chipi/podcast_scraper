"""The nightly's inputs from corpus rows (plan row 24, item 7), under ``corpus_served_from_rows``.

A bundle is a served item with a metadata path: it carries the item's id, and its GI, KG and
bridge paths are ``None``; its ``metadata_path`` is where the files run would have read the
metadata, under the corpus root given, and is used only as the place its episode outputs are
written. The loaders read each document by the item's id: the KG and GI as ``artifacts_from_rows``
builds them, fifty items at a time, the GI without the quote text no enricher reads
(:func:`enricher_gi`, :func:`enricher_kg`); the bridge as its ``item_sidecars`` row holds it; and
of the metadata only what an enricher reads (``tests/integration/enrichment/
test_loaders_over_rows.py`` lists it). The input fingerprints hash the whole documents
(:func:`gi_doc`, :func:`kg_doc`).

What the files run read back from its own outputs comes from rows too: the published build and,
beside it, the input fingerprints its episode envelopes were stamped with (``corpus_meta``
``enrichment_inputs:<id>``, keyed by item natural id, written in the publish's transaction, or
by ``db seed-enrichment-inputs`` for a build imported from files); a corpus enricher's previous
output; the delta cursors and the derivation manifest (``corpus_meta``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from sqlalchemy import and_, select
from sqlalchemy.exc import OperationalError

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.protocol import EpisodeArtifactBundle


def _connection() -> Any:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    return read_connection(corpus_ro_engine())


@contextmanager
def _using(conn: Any) -> Iterator[Any]:
    """``conn`` when given (the seed reads in its own transaction), else a read connection."""
    with nullcontext(conn) if conn is not None else _connection() as used:
        yield used


def bundles_from_rows(
    corpus_root: Path, conn: Any = None, *, viewer: Viewer
) -> list[EpisodeArtifactBundle]:
    """One bundle per served item with a ``metadata_relative_path``, in path order, carrying the
    item's audience (a corpus-wide enricher reads the public ones, ``aggregate_inputs``); read on
    ``conn`` when given. ``viewer`` is whose served items: the enrichment run reads them all."""
    from podcast_scraper.db.intents import _served
    from podcast_scraper.db.schema import content_items

    relpath = content_items.c.type_attrs["metadata_relative_path"].astext
    with _using(conn) as conn:
        rows = conn.execute(
            select(
                content_items.c.item_id,
                content_items.c.external_item_id,
                relpath,
                content_items.c.audience,
            )
            .where(and_(_served(content_items, viewer), relpath.is_not(None)))
            .order_by(relpath)
        ).all()
    out = []
    for item_id, external_id, rel, audience in rows:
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
                audience=str(audience),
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
        # The enrichers read every served item, as corpus_checks does (RFC-138 §3.1).
        return gi_from_rows(conn, item_id, viewer=Viewer.ADMIN, shown_only=False) or {}


def full_docs(item_ids: list[int]) -> dict[int, tuple[dict[str, Any], dict[str, Any]]]:
    """Each item's :func:`gi_doc` and :func:`kg_doc`, built together: what the fingerprints
    hash, for a scan's batch (``executor._StalenessScan.prefetch``)."""
    from podcast_scraper.db.artifacts_from_rows import (
        gi_artifacts_from_rows,
        kg_artifacts_from_rows,
    )

    with _connection() as conn:
        gis = gi_artifacts_from_rows(conn, item_ids, viewer=Viewer.ADMIN, shown_only=False)
        kgs = kg_artifacts_from_rows(conn, item_ids)
    return {int(i): (gis.get(i) or {}, kgs.get(i) or {}) for i in item_ids}


#: Items an enricher's read builds at once (batch 3 item 11). One pass over the 3,842 items of the
#: rehearsal copy: 46.6 s an item at a time, 25.2 s fifty at a time, its slowest GI batch 508 ms
#: against corpus_ro's 5 s statement timeout (docs/wip/item11/measure_loaders.out).
WINDOW = 50
#: How long a built window serves: a walk reads its fifty in well under this; a window a stopped
#: walk left behind is not read by a later run.
WINDOW_MAX_AGE_S = 30.0

logger = logging.getLogger(__name__)


@dataclass
class _Window:
    built_at: float
    docs: dict[int, dict[str, Any]] = field(default_factory=dict)


@dataclass
class _Order:
    read_at: float
    position: dict[int, int]
    ids: list[int]


_walker = threading.local()
_order_lock = threading.Lock()
_order: Optional[_Order] = None


def enricher_gi(item_id: int) -> dict[str, Any]:
    """The item's GI as the enrichers read it (``artifacts_from_rows.
    gi_enricher_artifacts_from_rows``: no quote text or character span); ``{}`` when it has none.
    Built with the items after it in the served order (:func:`_windowed`)."""
    from podcast_scraper.db.artifacts_from_rows import gi_enricher_artifacts_from_rows

    return _windowed("gi", item_id, gi_enricher_artifacts_from_rows)


def enricher_kg(item_id: int) -> dict[str, Any]:
    """The item's KG as :func:`kg_doc` builds it, with the items after it in the served order
    (:func:`_windowed`); ``{}`` when it has none."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows

    return _windowed("kg", item_id, kg_artifacts_from_rows)


def _windowed(
    kind: str, item_id: int, build: Callable[[Any, list[int]], dict[int, dict[str, Any]]]
) -> dict[str, Any]:
    """``item_id``'s document from the calling thread's window of ``kind``, else built with the
    next :data:`WINDOW` items in :func:`bundles_from_rows`' order, which every enricher walks.
    A document is served once from a window: a second read of the item builds afresh. The window
    is the thread's own, so walks on other threads at other places do not evict it. A batch the
    statement timeout cancels is built an item at a time."""
    now = time.monotonic()
    window: Optional[_Window] = getattr(_walker, kind, None)
    if window is not None and now - window.built_at < WINDOW_MAX_AGE_S and item_id in window.docs:
        return window.docs.pop(item_id)
    order = _served_order(item_id)
    at = order.position.get(item_id)
    keys = [item_id] if at is None else order.ids[at : at + WINDOW]
    try:
        with _connection() as conn:
            docs = build(conn, keys)
    except OperationalError as exc:
        logger.warning(
            "enrichment rows: a %s batch of %d failed (%s); building item %d alone",
            kind,
            len(keys),
            type(exc.orig).__name__ if exc.orig is not None else type(exc).__name__,
            item_id,
        )
        keys = [item_id]
        with _connection() as conn:
            docs = build(conn, keys)
    # Every key built has its entry: an item without the document is ``{}``, not a miss.
    built = {k: docs.get(k) or {} for k in keys}
    doc = built.pop(item_id)
    setattr(_walker, kind, _Window(now, built))
    return doc


def _served_order(item_id: int) -> _Order:
    """The served item ids in :func:`bundles_from_rows`' order, read once per process and again
    when older than :data:`WINDOW_MAX_AGE_S` or without ``item_id``."""
    global _order
    with _order_lock:
        now = time.monotonic()
        if (
            _order is None
            or now - _order.read_at >= WINDOW_MAX_AGE_S
            or item_id not in _order.position
        ):
            ids = [
                int(b.item_id)
                for b in bundles_from_rows(Path("."), viewer=Viewer.ADMIN)
                if b.item_id is not None
            ]
            _order = _Order(now, {i: n for n, i in enumerate(ids)}, ids)
        return _order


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
class Published:
    """What the published build of an episode enricher holds, read once for a whole staleness
    scan: the build and its enricher version, the inputs map beside it (``None`` when the stored
    one names another build), and the natural id of each item the build has an output for, which
    keys the map. Read per item, the 354 KB map of a 3,611-item corpus cost 10 ms an item on the
    loop thread (rh6 run 9ce83fef, 2026-12-07)."""

    build_id: Optional[int]
    enricher_version: Optional[str] = None
    inputs: Optional[dict[str, Any]] = None
    with_output: Optional[dict[int, str]] = None

    def envelope(self, item_id: int) -> Optional[dict[str, Any]]:
        """The item's previous envelope as the staleness gate reads it (its version and status;
        the output itself is not read), or None when the build has no output for it."""
        if self.with_output is None or item_id not in self.with_output:
            return None
        return {"enricher_version": self.enricher_version, "status": "ok"}

    def recorded(self, item_id: int) -> Any:
        """The fingerprint entry the map records for the item, or None."""
        natural_id = (self.with_output or {}).get(item_id)
        return ((self.inputs or {}).get("fingerprints") or {}).get(natural_id)


def published(enricher_id: str) -> Published:
    """The published build of ``enricher_id``, its inputs map and the items it has an episode
    output for, read in one transaction, so the map and the build are the ones published
    together."""
    from podcast_scraper.db.enrichment_rows import inputs_key
    from podcast_scraper.db.schema import (
        content_items,
        corpus_meta,
        enrichment_builds,
        enrichment_outputs,
    )

    b, o, c = enrichment_builds.c, enrichment_outputs.c, content_items.c
    with _connection() as conn:
        build = conn.execute(
            select(b.build_id, b.enricher_version).where(
                b.enricher_id == enricher_id, b.state == "published"
            )
        ).first()
        if build is None:
            return Published(None)
        stored = conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == inputs_key(enricher_id))
        ).scalar_one_or_none()
        rows = conn.execute(
            select(c.item_id, c.natural_id)
            .join(enrichment_outputs, o.item_id == c.item_id)
            .where(o.build_id == build.build_id, o.scope == "episode")
        ).all()
    inputs = (
        stored if isinstance(stored, dict) and stored.get("build_id") == build.build_id else None
    )
    return Published(
        int(build.build_id),
        build.enricher_version,
        inputs,
        {int(item_id): natural_id for item_id, natural_id in rows},
    )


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
