"""The enrichers' output files as one published ``enrichment_builds`` build per enricher (CRFC-005
§3.6, §3.7; tracker s-importer-enrich).

Every enricher writes an envelope (``enricher_id``, ``enricher_version``, ``computed_at``,
``status``, ``data``): corpus-scope ones under ``enrichments/``, episode-scope ones beside each
item's metadata under ``metadata/enrichments/<stem>.<enricher>.json``. An envelope's ``data`` is
written whole as an ``enrichment_outputs`` row, except for the parts read per entity or per pair:

- ``person_web``, ``org_web`` and ``temporal_velocity``: one ``entity`` row per person,
  organisation or topic, the rest as the corpus row (``temporal_velocity``'s velocities and trend
  scores are the enricher's own; ``entity_weeks`` counts weeks but does not hold them);
- ``guest_coappearance`` and ``topic_cooccurrence_corpus`` (symmetric, once with ``a < b``):
  ``entity_pairs`` rows, the rest as the corpus row.

Each list element keeps its index (``position``) and holds only what no column holds: a pair's
entity ids are ``a`` and ``b`` (``swapped`` when stored the other way round) and its count is
``score``; a per-entity record's id is its ``entity_id``. ``db.enrichment_envelopes`` reassembles
the envelope from them.

``topic_similarity``'s output is not imported (:data:`NOT_IMPORTED`): no surface reads it
(operator, 2026-11-30). The enricher still runs and writes its file.

An episode-scope output is read only beside the metadata the item import selected (the newest run
per episode), and written under the item its ``data`` names. A row naming an item or entity the
corpus has no row for is refused and counted per file, never guessed. An envelope whose status is
not ``ok`` is refused. Not read here: ``topic_theme_clusters`` (``importers.corpus_groupings``),
the run summary, the registry
copies, the ``*.delta_cursor.json`` and ``*.vectors_cache.json`` files, and the raw page and image
directories.

The writers take :class:`EnricherOutputs`, the envelopes keyed as the files are (plan row 24): an
enricher run hands its own, and :func:`read_enrichments` (import-corpus's adapter, and the nightly
publish's after a run on files) reads them from a corpus. A key directly under ``enrichments/`` is
a corpus output; any other is an episode's.
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Optional

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import (
    content_items,
    enrichment_builds,
    enrichment_outputs,
    entities,
    entity_pairs,
)

CORPUS, EPISODE, ENTITY = "corpus", "episode", "entity"
NOT_OUTPUTS = {
    "topic_theme_clusters.json",
    "run_summary.json",
    "storyline_registry.json",
    "storyline_registry.seed.json",
}
PER_ENTITY = {
    "person_web": ("persons", "person_id"),
    "org_web": ("orgs", "org_id"),
    "temporal_velocity": ("topics", "topic_id"),
}
_SUFFIX = ".metadata.json"
#: Enrichers whose output no surface reads, so it is not imported (operator, 2026-11-30).
NOT_IMPORTED = frozenset({"topic_similarity"})
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass
class EnrichmentsWritten:
    """What :func:`import_enrichments` wrote and refused."""

    builds: int = 0
    outputs: collections.Counter[str] = field(default_factory=collections.Counter)
    pairs: collections.Counter[str] = field(default_factory=collections.Counter)
    refused: list[tuple[str, str]] = field(default_factory=list)
    #: The build :func:`publish_enrichments` published, when it published one.
    build_id: Optional[int] = None


@dataclass
class EnricherOutputs:
    """Enricher envelopes keyed as the files are: ``enrichments/<file>`` for a corpus output, the
    episode's ``<metadata dir>/enrichments/<stem>.<enricher>.json`` for an episode's, each the
    parsed envelope. ``refused`` is what reading them refused (:func:`read_enrichments`)."""

    envelopes: Mapping[str, Any] = field(default_factory=dict)
    refused: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class _Envelope:
    relpath: str
    enricher_id: str
    version: Optional[str]
    computed_at: Optional[datetime]
    data: Any


def _read(relpath: str, doc: Any, written: EnrichmentsWritten) -> Optional[_Envelope]:
    if not isinstance(doc, dict) or not isinstance(doc.get("enricher_id"), str):
        written.refused.append((relpath, "not an enricher output"))
        return None
    if doc.get("status") != "ok":
        written.refused.append((relpath, f"status {doc.get('status')!r}"))
        return None
    computed = doc.get("computed_at")
    return _Envelope(
        relpath=relpath,
        enricher_id=doc["enricher_id"],
        version=str(doc["enricher_version"]) if doc.get("enricher_version") is not None else None,
        computed_at=(
            datetime.fromisoformat(computed.replace("Z", "+00:00"))
            if isinstance(computed, str) and computed
            else None
        ),
        data=doc.get("data"),
    )


def _corpus_files(root: Path) -> list[Path]:
    return [
        p
        for p in sorted((root / "enrichments").glob("*.json"))
        if p.name not in NOT_OUTPUTS
        and not p.name.endswith((".delta_cursor.json", ".vectors_cache.json"))
    ]


def _episode_files(root: Path, metadata_relpaths: Iterable[str]) -> list[Path]:
    found = []
    for relpath in sorted(set(metadata_relpaths)):
        meta = root / relpath
        if not meta.name.endswith(_SUFFIX):
            continue
        stem = meta.name[: -len(_SUFFIX)]
        found.extend(sorted((meta.parent / "enrichments").glob(f"{stem}.*.json")))
    return found


def read_enrichments(corpus_root: Path, metadata_relpaths: Iterable[str]) -> EnricherOutputs:
    """The enricher output files under ``corpus_root`` as :class:`EnricherOutputs`: the corpus
    ones, and the episodes' beside ``metadata_relpaths``. An unreadable file is refused."""
    root = Path(corpus_root)
    envelopes: dict[str, Any] = {}
    refused: list[tuple[str, str]] = []
    for path in _corpus_files(root) + _episode_files(root, metadata_relpaths):
        relpath = path.relative_to(root).as_posix()
        try:
            envelopes[relpath] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            refused.append((relpath, f"unreadable: {exc}"))
    return EnricherOutputs(envelopes=envelopes, refused=refused)


def _scope(relpath: str) -> str:
    return CORPUS if PurePosixPath(relpath).parent == PurePosixPath("enrichments") else EPISODE


def _lookup(conn: Connection, column: Any, pk: Any, keys: Iterable[str]) -> dict[str, int]:
    wanted = sorted(set(keys))
    found: dict[str, int] = {}
    for start in range(0, len(wanted), 5000):
        chunk = wanted[start : start + 5000]
        found.update(conn.execute(select(column, pk).where(column.in_(chunk))).all())
    return found


def _entity_ids(conn: Connection, keys: Iterable[str]) -> dict[str, int]:
    return _lookup(conn, entities.c.natural_id, entities.c.entity_id, keys)


def _missing(written: EnrichmentsWritten, relpath: str, what: str, missing: list[str]) -> None:
    if missing:
        written.refused.append(
            (
                relpath,
                f"{len(missing)} rows name {what} the corpus has no row for, e.g. {missing[0]}",
            )
        )


#: A paired enricher's pair keys: its two entity ids and the measure in ``entity_pairs.score``
#: (double precision, so a lift is kept exactly).
PAIRS = {
    "guest_coappearance": ("person_a_id", "person_b_id", "episode_count"),
    "topic_cooccurrence_corpus": ("topic_a_id", "topic_b_id", "lift"),
}


def _pairs(
    env: _Envelope,
) -> tuple[list[tuple[int, str, str, float, dict[str, Any]]], dict[str, Any]]:
    """The envelope's pairs as ``(position, a, b, score, detail)``, natural ids as written, and
    the rest of its data. ``detail`` holds the pair's keys no column holds (corpus_0024: one fact
    in one place); a pair with no score is left out, as ``score`` cannot be NULL."""
    data = env.data if isinstance(env.data, dict) else {}
    if env.enricher_id not in PAIRS:
        return [], data
    a_key, b_key, score_key = PAIRS[env.enricher_id]
    dropped = {a_key, b_key, score_key}
    pairs = [
        (
            position,
            p[a_key],
            p[b_key],
            float(p[score_key]),
            {k: v for k, v in p.items() if k not in dropped},
        )
        for position, p in enumerate(data.get("pairs") or [])
        if isinstance(p, dict) and p.get(score_key) is not None
    ]
    return pairs, {k: v for k, v in data.items() if k != "pairs"}


def _write_pairs(
    conn: Connection, build_id: int, env: _Envelope, written: EnrichmentsWritten
) -> dict[str, Any]:
    pairs, rest = _pairs(env)
    if not pairs:
        return rest
    ids = _entity_ids(conn, [n for _, a, b, _, _ in pairs for n in (a, b)])
    rows: dict[tuple[int, int], dict[str, Any]] = {}
    missing: list[str] = []
    for position, a, b, score, detail in pairs:
        ia, ib = ids.get(a), ids.get(b)
        if ia is None or ib is None:
            missing.append(a if ia is None else b)
            continue
        if ia == ib:
            continue
        if ia > ib:
            # Stored once with a < b; the written orientation is restored on reading.
            ia, ib, detail = ib, ia, {**detail, "swapped": True}
        rows.setdefault(
            (ia, ib),
            dict(
                build_id=build_id,
                enricher_id=env.enricher_id,
                a=ia,
                b=ib,
                score=score,
                detail=detail,
                position=position,
            ),
        )
    _missing(written, env.relpath, "an entity", missing)
    for start in range(0, len(rows), 5000):
        conn.execute(insert(entity_pairs), list(rows.values())[start : start + 5000])
    written.pairs[env.enricher_id] += len(rows)
    return rest


def _write_entities(
    conn: Connection, build_id: int, env: _Envelope, written: EnrichmentsWritten
) -> dict[str, Any]:
    data = env.data if isinstance(env.data, dict) else {}
    listed, key = PER_ENTITY[env.enricher_id]
    records = [
        (position, r)
        for position, r in enumerate(data.get(listed) or [])
        if isinstance(r, dict) and isinstance(r.get(key), str)
    ]
    ids = _entity_ids(conn, [r[key] for _, r in records])
    rows: dict[int, dict[str, Any]] = {}
    missing = []
    for position, r in records:
        entity_id = ids.get(r[key])
        if entity_id is None:
            missing.append(r[key])
            continue
        rows.setdefault(
            entity_id,
            dict(
                build_id=build_id,
                enricher_id=env.enricher_id,
                scope=ENTITY,
                item_id=None,
                entity_id=entity_id,
                # The entity's id is the row's entity_id: not kept twice.
                output={k: v for k, v in r.items() if k != key},
                position=position,
            ),
        )
    _missing(written, env.relpath, "an entity", missing)
    if rows:
        conn.execute(insert(enrichment_outputs), list(rows.values()))
        written.outputs[ENTITY] += len(rows)
    return {k: v for k, v in data.items() if k != listed}


def _build(conn: Connection, enricher_id: str, envs: list[_Envelope], state: str) -> int:
    newest = max(envs, key=lambda e: e.computed_at or _EPOCH)
    build_id: int = conn.execute(
        insert(enrichment_builds)
        .values(
            enricher_id=enricher_id,
            enricher_version=newest.version,
            computed_at=newest.computed_at,
            state=state,
            published_at=func.now() if state == "published" else None,
        )
        .returning(enrichment_builds.c.build_id)
    ).scalar_one()
    return build_id


def _episode_item(data: Any) -> Optional[str]:
    if not isinstance(data, dict):
        return None
    for key in ("episode_id", "item_id"):
        if isinstance(data.get(key), str) and data[key]:
            return str(data[key])
    return None


def _envelopes(
    conn: Connection, outputs: EnricherOutputs, written: EnrichmentsWritten
) -> tuple[dict[str, list[tuple[str, _Envelope]]], dict[str, int]]:
    by_enricher: dict[str, list[tuple[str, _Envelope]]] = collections.defaultdict(list)
    for relpath, doc in outputs.envelopes.items():
        env = _read(relpath, doc, written)
        if env is not None and env.enricher_id not in NOT_IMPORTED:
            by_enricher[env.enricher_id].append((_scope(relpath), env))
    episode_keys = [
        k
        for envs in by_enricher.values()
        for s, e in envs
        if s == EPISODE
        for k in [_episode_item(e.data)]
        if k
    ]
    items = _lookup(conn, content_items.c.natural_id, content_items.c.item_id, episode_keys)
    return by_enricher, items


def _write_enricher(
    conn: Connection,
    enricher_id: str,
    envs: list[tuple[str, _Envelope]],
    items: dict[str, int],
    written: EnrichmentsWritten,
    state: str,
) -> int:
    build_id = _build(conn, enricher_id, [e for _, e in envs], state)
    written.builds += 1
    rows: dict[tuple[str, Optional[int]], dict[str, Any]] = {}
    missing: list[str] = []
    for scope, env in envs:
        if scope == CORPUS:
            data: Any = env.data
            if enricher_id in PER_ENTITY:
                data = _write_entities(conn, build_id, env, written)
            else:
                data = _write_pairs(conn, build_id, env, written)
            key: tuple[str, Optional[int]] = (CORPUS, None)
            if key in rows:
                written.refused.append((env.relpath, "a second corpus output of this enricher"))
                continue
            rows[key] = dict(scope=CORPUS, item_id=None, output=data)
            continue
        natural_id = _episode_item(env.data)
        item_id = items.get(natural_id) if natural_id else None
        if item_id is None:
            missing.append(natural_id or env.relpath)
            continue
        if (EPISODE, item_id) in rows:
            written.refused.append((env.relpath, "a second output of this enricher for its item"))
            continue
        rows[(EPISODE, item_id)] = dict(scope=EPISODE, item_id=item_id, output=env.data)
    _missing(written, f"{enricher_id} episode outputs", "an item", missing)
    values = [
        dict(build_id=build_id, enricher_id=enricher_id, entity_id=None, **r) for r in rows.values()
    ]
    for start in range(0, len(values), 2000):
        conn.execute(insert(enrichment_outputs), values[start : start + 2000])
    for r in rows.values():
        written.outputs[r["scope"]] += 1
    return build_id


def import_enrichments(
    conn: Connection, corpus_root: Path, metadata_relpaths: Iterable[str]
) -> EnrichmentsWritten:
    """Write the enricher outputs under ``corpus_root``; ``metadata_relpaths`` are the metadata
    files the item import selected. An enricher with a published build is left as it is (a second
    import). The files are read by :func:`read_enrichments`."""
    outputs = read_enrichments(corpus_root, metadata_relpaths)
    written = EnrichmentsWritten(refused=list(outputs.refused))
    by_enricher, items = _envelopes(conn, outputs, written)
    published = set(
        conn.execute(
            select(enrichment_builds.c.enricher_id).where(enrichment_builds.c.state == "published")
        ).scalars()
    )
    for enricher_id in sorted(set(by_enricher) - published):
        _write_enricher(conn, enricher_id, by_enricher[enricher_id], items, written, "published")
    return written


def publish_enrichments(
    conn: Connection, outputs: EnricherOutputs, enricher_id: str, *, bump: bool = True
) -> EnrichmentsWritten:
    """After one enricher's run: write its envelopes in ``outputs`` as a new build, publish it in
    place of its published one (now ``retired``), and delete its retired builds but the newest, so
    undo can publish the previous build. Other enrichers' envelopes are read and not written.
    Nothing is published when the enricher has no ``ok`` envelope. Call it in the run's
    transaction; ``bump`` False when that transaction writes more after it and bumps the corpus
    revision last itself (rule 7: a bump holds the revision's row until the commit)."""
    written = EnrichmentsWritten(refused=list(outputs.refused))
    by_enricher, items = _envelopes(conn, outputs, written)
    if enricher_id not in by_enricher:
        return written
    build_id = _write_enricher(conn, enricher_id, by_enricher[enricher_id], items, written, "built")
    builds = enrichment_builds.c
    mine = builds.enricher_id == enricher_id
    conn.execute(
        update(enrichment_builds).where(mine, builds.state == "published").values(state="retired")
    )
    conn.execute(
        update(enrichment_builds)
        .where(builds.build_id == build_id)
        .values(state="published", published_at=func.now())
    )
    written.build_id = build_id
    newest_retired = (
        select(func.max(builds.build_id)).where(mine, builds.state == "retired").scalar_subquery()
    )
    conn.execute(
        delete(enrichment_builds).where(
            mine, builds.state == "retired", builds.build_id < newest_retired
        )
    )
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    if bump:
        # What is served changed: a reader cached on the catalog token must see it (rule 7).
        bump_corpus_revision(conn)
    return written
