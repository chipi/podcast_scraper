"""An enricher's outputs onto the corpus rows after its run (tracker w-public, w-common split).

Every enricher's envelope, Common's included, is written by ``enrichment.executor``; after one
enricher's run there, :func:`publish_after_run` publishes that enricher's outputs as a new
enrichment build (``importers.corpus_enrichments.publish_enrichments``). A build holds the whole
enricher: the staleness gate skips unchanged episodes, so a build of only the episodes this run
touched would drop the rest.

After ``topic_theme_clusters`` (its envelope holds the storylines and super-themes) the groupings
are published too (``importers.corpus_groupings.publish_groupings``: every grouping family as one
build), and then the projections (``db.projections``), so ``cluster_reach`` counts the build just
published. Leases: ``corpus`` shared, then ``build:enrichment:<id>`` exclusive, and
``build:groupings`` exclusive for the groupings (w-leases).

A failure is logged and counted; it raises only with ``PODCAST_CORPUS_WRITE_STRICT`` set, as the
row writer (``corpus_writer``) does.

The corpus dir holds only operator files: no envelope is read or written there and there is no
pending file. The executor hands the run's envelopes over as :class:`RunOutputs`, and the new build
is those plus, for each served episode the run did not re-run, the published build's output. A
publish that fails leaves the published build and its inputs map as they were, so the next run
re-runs the same episodes.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from sqlalchemy import func, select
from sqlalchemy.engine import Connection

from podcast_scraper.db import leases
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.viewer import Viewer

logger = logging.getLogger(__name__)

#: The enricher whose envelope holds the storylines and super-themes.
GROUPINGS_ENRICHER = "topic_theme_clusters"
GROUPINGS_RESOURCE = leases.build_resource("groupings")

#: How each :func:`publish_after_run` ended, since the process started.
OUTCOMES: collections.Counter[str] = collections.Counter()


def enricher_resource(enricher_id: str) -> str:
    """The lease resource of one enricher's build."""
    return leases.build_resource(f"enrichment:{enricher_id}")


def served_metadata_relpaths(conn: Connection) -> list[str]:
    """Every served item's metadata file, relative to the corpus root (``type_attrs``'
    ``metadata_relative_path``, the field the catalog reads)."""
    relpath = content_items.c.type_attrs["metadata_relative_path"].astext
    rows = conn.execute(
        select(relpath).where(content_items.c.served > 0, relpath.is_not(None)).order_by(relpath)
    )
    return [str(row[0]) for row in rows]


@dataclass(frozen=True)
class RunOutputs:
    """One enricher's envelopes of a run over rows, keyed as the files would be (relative to the
    corpus root), and the file name its episode outputs take (its manifest's ``writes``). After
    ``topic_theme_clusters``, ``groupings`` is the clustering run's documents; without them no
    cluster build is published and the published one stays."""

    writes: str
    envelopes: Mapping[str, Any]
    groupings: Optional[Any] = None


def handed_groupings(run: RunOutputs) -> Optional[Any]:
    """The groupings ``run`` hands the publish, its storylines under the run's envelope.

    ``topic_theme_clusters`` hands its storylines over bare (no ``enricher_id``), so the cluster
    build kept no envelope and every reader of it saw a run with no status and no version
    (batch 4 item 67). Storylines already in an envelope, or a run with none, are left as they are.
    """
    from podcast_scraper.db.importers.corpus_groupings import STORYLINES

    groupings = run.groupings
    if groupings is None:
        return None
    doc = groupings.payloads.get(STORYLINES)
    envelope = run.envelopes.get(STORYLINES)
    if not isinstance(doc, dict) or "enricher_id" in doc:
        return groupings
    if not isinstance(envelope, dict) or "enricher_id" not in envelope:
        return groupings
    wrapped = {**{k: v for k, v in envelope.items() if k != "data"}, "data": doc}
    return dataclasses.replace(groupings, payloads={**groupings.payloads, STORYLINES: wrapped})


class AssetNotRegistered(RuntimeError):
    """An asset entry of an envelope that cannot be registered; it fails the publish."""


def inputs_key(enricher_id: str) -> str:
    """The ``corpus_meta`` key of the inputs ``enricher_id``'s published build was derived from."""
    return f"enrichment_inputs:{enricher_id}"


def _write_inputs(conn: Connection, enricher_id: str, build_id: int, outputs: Any) -> None:
    """Record, beside the build just published, the input fingerprint each of its episode
    envelopes was stamped with, keyed by the item's natural id: the staleness gate's previous
    inputs when the corpus dir does not keep the files. The value names its build, so a map
    written for another build is never read as this one's."""
    from podcast_scraper.db.importers.corpus_enrichments import _episode_item, _scope, CORPUS

    fingerprints = {}
    for relpath, env in sorted(outputs.envelopes.items()):
        if _scope(relpath) == CORPUS or not isinstance(env, dict):
            continue
        item = _episode_item(env.get("data"))
        if (
            item is not None
            and env.get("enricher_id") == enricher_id
            and env.get("status") == "ok"
            and isinstance(env.get("input_fingerprint"), str)
        ):
            fingerprints[item] = {
                "input_fingerprint": env["input_fingerprint"],
                "enricher_version": env.get("enricher_version"),
                "schema_version": env.get("schema_version"),
            }
    _put_inputs(conn, enricher_id, {"build_id": build_id, "fingerprints": fingerprints})


def _put_inputs(conn: Connection, enricher_id: str, value: dict[str, Any]) -> None:
    _put_meta(conn, inputs_key(enricher_id), value)


def _put_meta(conn: Connection, key: str, value: dict[str, Any]) -> None:
    from sqlalchemy.dialects.postgresql import insert

    from podcast_scraper.db.schema import corpus_meta

    statement = insert(corpus_meta).values(key=key, value=value)
    conn.execute(
        statement.on_conflict_do_update(
            index_elements=[corpus_meta.c.key],
            set_={"value": statement.excluded.value, "updated_at": func.now()},
        )
    )


def _register_assets(conn: Connection, enricher_id: str, outputs: Any) -> tuple[int, int]:
    """Register the files ``enricher_id``'s envelopes list under ``assets`` (``EnricherResult``'s)
    as ``corpus.assets`` rows, in the publish's transaction: they land with the build or not at
    all. An entry that cannot be registered (no assets root, no stored file, no owner row, a path
    outside the stores, a malformed entry) raises :class:`AssetNotRegistered`, which fails the
    publish: the envelope names a file the build would serve and the corpus does not hold. An
    entry with ``"removed": true`` (a refresh turned the image into a skip) deletes its row
    instead, keeping the file; one naming no row removes nothing. Returns how many were
    registered and removed."""
    from podcast_scraper.db.importers.corpus_assets import (
        AssetsRootUnset,
        deregister_stored_file,
        register_stored_file,
    )

    registered = removed = 0
    for relpath, env in sorted(outputs.envelopes.items()):
        if not isinstance(env, dict) or env.get("enricher_id") != enricher_id:
            continue
        if env.get("status") != "ok" or not isinstance(env.get("assets"), list):
            continue
        for entry in env["assets"]:
            try:
                if not isinstance(entry, dict):
                    raise TypeError(f"an asset entry is not a map: {entry!r}")
                if entry.get("removed") is True:
                    removed += deregister_stored_file(
                        conn, str(entry["owner_kind"]), str(entry["owner"]), str(entry["role"])
                    )
                    continue
                register_stored_file(
                    conn,
                    str(entry["owner_kind"]),
                    str(entry["owner"]),
                    str(entry["role"]),
                    str(entry["path"]),
                    entry.get("attrs") if isinstance(entry.get("attrs"), dict) else None,
                )
            except (
                AssetsRootUnset,
                FileNotFoundError,
                LookupError,
                TypeError,
                ValueError,
                KeyError,
            ) as exc:
                raise AssetNotRegistered(
                    f"{enricher_id} lists an asset in {relpath} that cannot be registered"
                    f" ({entry.get('path') if isinstance(entry, dict) else entry}): {exc}"
                ) from exc
            registered += 1
    return registered, removed


def _carried(conn: Connection, enricher_id: str, run: RunOutputs) -> dict[str, Any]:
    """The published build's episode outputs of ``enricher_id`` for the served items ``run`` has
    no envelope for, as envelopes keyed as the files would be, each with the fingerprint the
    build's inputs map records for its item: the episodes the run's staleness gate skipped."""
    from sqlalchemy import and_

    from podcast_scraper.db.importers.corpus_enrichments import _episode_item, _scope, CORPUS
    from podcast_scraper.db.schema import corpus_meta, enrichment_builds, enrichment_outputs

    ran = {
        _episode_item(env.get("data"))
        for relpath, env in run.envelopes.items()
        if _scope(relpath) != CORPUS and isinstance(env, dict)
    }
    b, o, c = enrichment_builds.c, enrichment_outputs.c, content_items.c
    build = conn.execute(
        select(b.build_id, b.enricher_version, b.computed_at).where(
            b.enricher_id == enricher_id, b.state == "published"
        )
    ).first()
    if build is None:
        return {}
    stored = conn.execute(
        select(corpus_meta.c.value).where(corpus_meta.c.key == inputs_key(enricher_id))
    ).scalar_one_or_none()
    recorded = (
        stored.get("fingerprints") or {}
        if isinstance(stored, dict) and stored.get("build_id") == build.build_id
        else {}
    )
    relpath = c.type_attrs["metadata_relative_path"].astext
    rows = conn.execute(
        select(c.natural_id, relpath, o.output)
        .join(content_items, c.item_id == o.item_id)
        .where(and_(o.build_id == build.build_id, o.scope == "episode", c.served > 0))
        .order_by(c.natural_id)
    ).all()
    computed = build.computed_at.isoformat() if build.computed_at is not None else None
    carried: dict[str, Any] = {}
    for natural_id, meta, output in rows:
        if natural_id in ran:
            continue
        # The key only places the envelope in episode scope; the item is its data's id.
        parent, _, stem = str(meta or "").removesuffix(_METADATA_SUFFIX).rpartition("/")
        if parent and stem and str(meta).endswith(_METADATA_SUFFIX):
            key = f"{parent}/enrichments/{stem}.{run.writes}"
        else:
            key = f"items/{natural_id}/enrichments/{run.writes}"
        envelope = {
            "enricher_id": enricher_id,
            "enricher_version": build.enricher_version,
            "computed_at": computed,
            "status": "ok",
            "data": output,
        }
        entry = recorded.get(natural_id)
        if isinstance(entry, dict):
            envelope.update(
                {k: entry[k] for k in ("input_fingerprint", "schema_version") if k in entry}
            )
        carried[key] = envelope
    return carried


_METADATA_SUFFIX = ".metadata.json"


def _publish(enricher_id: str, run: RunOutputs) -> int:
    """Publish in one transaction under the leases; the builds written. The build is the run's
    envelopes and :func:`_carried`."""
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.importers.corpus_enrichments import EnricherOutputs, publish_enrichments
    from podcast_scraper.db.importers.corpus_groupings import publish_groupings

    groupings = enricher_id == GROUPINGS_ENRICHER
    wanted = [
        leases.LeaseRequest(leases.CORPUS, leases.SHARED),
        leases.LeaseRequest(enricher_resource(enricher_id), leases.EXCLUSIVE),
    ]
    if groupings:
        wanted.append(leases.LeaseRequest(GROUPINGS_RESOURCE, leases.EXCLUSIVE))
    holder = f"enrichment:{uuid.uuid4().hex[:12]}:{enricher_id}"
    # One checkout for the leases, the publish and the release: a wait for a second connection
    # would count against the leases' TTL, and a publish holding two could starve a pool its
    # executor sized for one each (docs/wip/ENRICHMENT-PUBLISH-POOL.md).
    with pipeline_rw_engine().connect() as conn:
        with conn.begin():
            taken = leases.acquire_on(conn, wanted, holder)
        try:
            with conn.begin():
                leases.heartbeat(conn, holder, taken)
                envelopes = {**_carried(conn, enricher_id, run), **run.envelopes}
                outputs = EnricherOutputs(envelopes=envelopes)
                # One bump, last (rule 7): the enrichments' own would hold the revision's row
                # through the groupings' writes (prod 2026-12-10: a bump waited 34.3 s on it).
                written = publish_enrichments(conn, outputs, enricher_id, bump=False)
                published = written.build_id is not None
                if written.build_id is not None:
                    _write_inputs(conn, enricher_id, written.build_id, outputs)
                    registered, removed = _register_assets(conn, enricher_id, outputs)
                    logger.info(
                        "enrichment rows: %s assets: %d registered, %d removed",
                        enricher_id,
                        registered,
                        removed,
                    )
                logger.info("enrichment rows: %s published %s", enricher_id, written)
                # The groupings are only ever the run's: a run that hands none leaves the published
                # cluster build (every theme) as it is.
                if groupings and written.builds:
                    handed = handed_groupings(run)
                    if handed is not None:
                        groupings_written = publish_groupings(
                            conn, handed, carry_over=True, bump=False
                        )
                        logger.info("groupings rows: published %s", groupings_written)
                        published = published or groupings_written.build_id is not None
                if published:
                    from podcast_scraper.upgrade.rows import bump_corpus_revision

                    bump_corpus_revision(conn)
        finally:
            with conn.begin():
                leases.release_on(conn, holder)
    return written.builds


def publish_after_run(
    corpus_root: Path, enricher_id: str, *, run: Optional[RunOutputs] = None
) -> str:
    """Publish ``enricher_id``'s outputs from ``run`` as its new build (and, after the groupings'
    enricher, the groupings); returns and counts the outcome. The projections are built once, at
    the run's end (``enrichment.cli.run_cli``), after the identity build too.

    - ``published``: a build was written.
    - ``nothing_to_publish``: no readable ``ok`` output, or no ``run``.
    - ``lease_refused`` and ``failed``: nothing was published; the inputs map of the published
      build already makes the next run re-run what did not land.
    - ``not_configured``: no pipeline database URL.
    """
    from podcast_scraper.db import corpus_writer
    from podcast_scraper.db.settings import pipeline_is_configured

    if not pipeline_is_configured():
        OUTCOMES["not_configured"] += 1
        return "not_configured"
    if run is None:
        OUTCOMES["nothing_to_publish"] += 1
        return "nothing_to_publish"
    try:
        builds = _publish(enricher_id, run)
    except leases.LeaseRefused:
        OUTCOMES["lease_refused"] += 1
        return "lease_refused"
    except Exception as exc:  # noqa: BLE001 - the next run publishes again
        logger.warning("enrichment rows: %s failed: %s", enricher_id, exc)
        OUTCOMES["failed"] += 1
        if corpus_writer._strict():
            raise corpus_writer.SyncFailed(f"enrichment rows for {enricher_id}: {exc}") from exc
        return "failed"
    outcome = "published" if builds else "nothing_to_publish"
    OUTCOMES[outcome] += 1
    return outcome


__all__ = [
    "enricher_resource",
    "GROUPINGS_ENRICHER",
    "GROUPINGS_RESOURCE",
    "OUTCOMES",
    "publish_after_run",
]


@dataclass(frozen=True)
class InputsSeeded:
    """What :func:`seed_enrichment_inputs` wrote: the entries by enricher, for each map it
    overwrote the build that map named, and the episodes of each delta cursor it wrote."""

    written: dict[str, int]
    overwritten: dict[str, Any]
    cursors: dict[str, int] = field(default_factory=dict)


#: The enrichers whose delta cursor the seed writes: the entity enrichers, which carry their
#: published rows forward by entity id, so a delta pass derives what a full pass derives and
#: fetches only the entities it has not seen. Without a cursor the first nightly over rows is a
#: full pass of every episode (database, 2026-12-03: full_pass=3610 for both).
CURSOR_SEEDED = ("person_web", "org_web")


def seed_enrichment_inputs(
    conn: Connection, *, schema_version: str = "1.0", replace: bool = False
) -> InputsSeeded:
    """Write the inputs map of each published build with episode outputs whose map is absent or
    names another build (a build imported from files): for each of its items, the fingerprint
    ``staleness.item_input_fingerprint`` computes from the rows, as the staleness gate does, with
    the build's enricher version and ``schema_version`` (the executor's
    ``enricher_schema_version``). So the first run over rows re-runs only the episodes whose
    inputs changed. Run it once, after the last step that changes the GI or KG rows: the
    fingerprint covers both. An item with neither gets the fingerprint of that empty input.

    A map already written for the published build is left, as re-seeding it would mark a real
    input change current; ``replace`` overwrites it too, for a cut-over retry after an earlier
    seed (database, 2026-12-02: 0066 re-keys topic ids inside the KG)."""
    from podcast_scraper.db.schema import corpus_meta, enrichment_builds, enrichment_outputs
    from podcast_scraper.enrichment.staleness import item_input_fingerprint

    b, o, c = enrichment_builds.c, enrichment_outputs.c, content_items.c
    builds = conn.execute(
        select(b.enricher_id, b.build_id, b.enricher_version)
        .where(b.state == "published")
        .order_by(b.enricher_id)
    ).all()
    seeded = InputsSeeded({}, {})
    for enricher_id, build_id, version in builds:
        stored = conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == inputs_key(enricher_id))
        ).scalar_one_or_none()
        if isinstance(stored, dict) and stored.get("build_id") == build_id and not replace:
            continue
        items = conn.execute(
            select(c.item_id, c.natural_id)
            .join(enrichment_outputs, o.item_id == c.item_id)
            .where(o.build_id == build_id, o.scope == "episode")
            .order_by(c.natural_id)
        ).all()
        if not items:
            continue
        fingerprints = {}
        for item_id, natural_id in items:
            fingerprints[str(natural_id)] = {
                "input_fingerprint": item_input_fingerprint(int(item_id), conn),
                "enricher_version": version,
                "schema_version": schema_version,
            }
        _put_inputs(conn, enricher_id, {"build_id": build_id, "fingerprints": fingerprints})
        seeded.written[enricher_id] = len(fingerprints)
        if stored is not None:
            seeded.overwritten[enricher_id] = (
                stored.get("build_id") if isinstance(stored, dict) else None
            )
        logger.info(
            "enrichment rows: seeded the inputs of %s: %d items", enricher_id, len(fingerprints)
        )
    _seed_cursors(conn, seeded, replace=replace)
    return seeded


def _seed_cursors(conn: Connection, seeded: InputsSeeded, *, replace: bool) -> None:
    """Write the delta cursor of each :data:`CURSOR_SEEDED` enricher with a published build and
    no cursor (or any, with ``replace``): the fingerprints the executor computes over the public
    served episodes (``aggregate_inputs``, RFC-138 §4), at the build's enricher version, as if
    its run had consumed them."""
    from podcast_scraper.corpus_delta import fingerprint_bundles, FINGERPRINT_SCHEMA_VERSION
    from podcast_scraper.db.schema import corpus_meta, enrichment_builds
    from podcast_scraper.enrichment.executor import EnrichmentExecutor
    from podcast_scraper.enrichment.protocol import aggregate_inputs
    from podcast_scraper.enrichment.rows_inputs import bundles_from_rows

    b = enrichment_builds.c
    fingerprints: Optional[dict[str, str]] = None
    for enricher_id in CURSOR_SEEDED:
        version = conn.execute(
            select(b.enricher_version).where(b.enricher_id == enricher_id, b.state == "published")
        ).scalar_one_or_none()
        if version is None:
            continue
        key = EnrichmentExecutor._cursor_key(enricher_id)
        stored = conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == key)
        ).scalar_one_or_none()
        if stored is not None and not replace:
            continue
        if fingerprints is None:
            public = aggregate_inputs(bundles_from_rows(Path("."), conn, viewer=Viewer.ADMIN)) or []
            fingerprints = fingerprint_bundles(public, conn)
        cursor = {
            "schema": EnrichmentExecutor._CURSOR_SCHEMA_VERSION,
            "fp_schema": FINGERPRINT_SCHEMA_VERSION,
            "enricher_version": version,
            "fingerprints": fingerprints,
        }
        _put_meta(conn, key, cursor)
        seeded.cursors[enricher_id] = len(fingerprints)
        logger.info(
            "enrichment rows: seeded the delta cursor of %s: %d episodes",
            enricher_id,
            len(fingerprints),
        )
