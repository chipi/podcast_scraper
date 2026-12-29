"""The clustering's files as one published ``cluster_builds`` build (CRFC-005 §3.7; tracker
s-importer-enrich).

The files, as the clustering writes them today:

- ``search/topic_clusters.json``: themes (``tc:``), each a set of topics;
- ``enrichments/topic_theme_clusters.json``: storylines (``thc:``), each under a super-theme
  (``sth:``) written on the storyline, and the storyline registry;
- ``search/insight_clusters.json``: insight clusters (``ic:``), each a set of insights;
- ``enrichments/clustering_history.jsonl`` and its ``.backfill.jsonl``: one line per clustering
  run's changes.

A group's durable id is allocated once per natural id in ``cluster_ids``. A member is written by
its row: a topic by ``entities.natural_id``, an insight by ``insights.natural_id``. A member the
corpus has no row for is refused and counted per file, never guessed, so this runs after the KG and
GI imports. A topic member's ``episode_ids`` and ``news_item_ids`` are kept in its cluster's
``detail["member_items"]``: a storyline's news lists come from scored matches no row keeps. The
insight clusters' episode lists and copied quotes are not stored: ``insight_support`` gives them.
A missing file writes no group of its kind. Over rows a clustering step publishes only the kinds it
computed (:func:`publish_groupings` with ``carry_over``): a document absent from its payload is a
kind it did not recompute, so the new build copies that kind from the published build.

``storyline_registry.json`` (a copy of the registry) is not read. A pending history seed,
``storyline_registry.seed.json`` (one whose id is not the published registry's ``seeded_from``),
is imported as a ``cluster_registry_seeds`` row (``db.cluster_seeds``); a taken one is in the
build already.

The writers take a :class:`Groupings`, the documents keyed as the files are (plan row 24): a
clustering run hands its own, and :func:`read_groupings` (import-corpus's adapter, and the
nightly publish's after a run on files) reads them from a corpus. A build's ``inputs`` hold each
document's sha256 over its canonical JSON, so a document gives one hash whichever way it came.
"""

from __future__ import annotations

import collections
import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from sqlalchemy import delete, distinct, func, insert, literal, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.db.graph import insight_shown
from podcast_scraper.db.schema import (
    canonical_insight_id_history,
    canonical_insight_ids,
    canonical_insight_members,
    canonical_insights,
    cluster_builds,
    cluster_events,
    cluster_id_history,
    cluster_ids,
    cluster_members,
    clusters,
    content_items,
    entities,
    insight_attribution,
    insights,
)
from podcast_scraper.db.viewer import Viewer

THEMES = "search/topic_clusters.json"
STORYLINES = "enrichments/topic_theme_clusters.json"
INSIGHT_CLUSTERS = "search/insight_clusters.json"
HISTORY = ("enrichments/clustering_history.backfill.jsonl", "enrichments/clustering_history.jsonl")
SEED = "enrichments/storyline_registry.seed.json"
#: Common's canonical insights (CRFC-007 §3.4, plan row 27): a payload key only, no file holds
#: it, so :func:`read_groupings` never reads it.
CANONICAL = "canonical"

_KINDS = {"tc:": "theme", "thc:": "storyline", "sth:": "super_theme", "ic:": "insight"}
# The kinds each document holds: a storyline's super-theme is written on it, so the two travel
# together.
DOCUMENT_KINDS = {
    THEMES: ("theme",),
    STORYLINES: ("storyline", "super_theme"),
    INSIGHT_CLUSTERS: ("insight",),
    CANONICAL: ("canonical",),
}
_STORYLINE_KEYS = {
    "members",
    "canonical_label",
    "graph_compound_parent_id",
    "member_count",
    "state",
    "aliases",
    "created_at",
    "last_active_at",
    "super_theme_id",
    "super_theme_label",
    "super_theme_is_long_tail",
    "cluster_type",
}
_THEME_KEYS = {
    "members",
    "canonical_label",
    "graph_compound_parent_id",
    "member_count",
    "cil_alias_target_topic_id",
}
# ``canonical_insight`` is the group's ``label`` and ``episode_count`` a count over its members
# (corpus_0027), so neither is kept in ``detail``.
_INSIGHT_KEYS = {
    "members",
    "cluster_id",
    "canonical_insight",
    "member_count",
    "episode_ids",
    "episode_count",
}


@dataclass
class GroupingsWritten:
    """What :func:`import_groupings` wrote and refused."""

    build_id: Optional[int] = None
    groups: collections.Counter[str] = field(default_factory=collections.Counter)
    members: int = 0
    history: int = 0
    events: int = 0
    refused: list[tuple[str, str]] = field(default_factory=list)
    carried: collections.Counter[str] = field(default_factory=collections.Counter)
    seeds: int = 0
    #: Canonical insights' members and id history written (``groups["canonical"]`` counts the
    #: canonicals).
    canonical_members: int = 0
    canonical_history: int = 0
    #: The seed :func:`publish_groupings` took for the build (``Groupings.seed_id``), or None.
    seed_taken: Optional[str] = None


@dataclass
class Groupings:
    """A clustering run's documents, keyed as the files are: ``payloads`` by :data:`THEMES`,
    :data:`STORYLINES` and :data:`INSIGHT_CLUSTERS` (each the parsed file, a bare document or an
    enricher envelope) and by :data:`CANONICAL` (Common's canonical insights, a payload only),
    ``history`` by the :data:`HISTORY` files, each its parsed lines in order.
    A ``None`` line is passed over (a blank or unreadable line of a file, so a line's position is
    its line number). ``refused`` is what reading them refused (:func:`read_groupings`).
    ``seed_id`` is the registry seed the storyline run took into its registry
    (``cluster_seeds.pending_seed``), which the publish takes for its build."""

    payloads: Mapping[str, Any] = field(default_factory=dict)
    history: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    refused: list[tuple[str, str]] = field(default_factory=list)
    seed_id: Optional[str] = None


def read_groupings(corpus_root: Path) -> Groupings:
    """The clustering files under ``corpus_root`` as :class:`Groupings`; a missing file is left
    out, an unreadable file or line is refused."""
    root = Path(corpus_root)
    payloads: dict[str, Any] = {}
    history: dict[str, list[Any]] = {}
    refused: list[tuple[str, str]] = []
    for relpath in (THEMES, STORYLINES, INSIGHT_CLUSTERS):
        path = root / relpath
        if not path.is_file():
            continue
        try:
            payloads[relpath] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            refused.append((relpath, f"unreadable: {exc}"))
    for relpath in HISTORY:
        path = root / relpath
        if not path.is_file():
            continue
        lines: list[Any] = []
        for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = None
            if raw.strip():
                try:
                    line = json.loads(raw)
                except ValueError as exc:
                    refused.append((f"{relpath}:{n}", f"unreadable: {exc}"))
            lines.append(line)
        history[relpath] = lines
    return Groupings(payloads=payloads, history=history, refused=refused)


def kind_of(natural_id: str) -> Optional[str]:
    """The group kind a natural id's prefix names, else ``None``."""
    for prefix, kind in _KINDS.items():
        if natural_id.startswith(prefix):
            return kind
    return None


def _instant(value: Any) -> Optional[datetime]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, str) and value.strip():
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    return None


def _read(
    groupings: Groupings, relpath: str, written: GroupingsWritten, key: str = "clusters"
) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    """The payload's document (its ``key`` a list), and its enricher envelope's scalars
    (``status``, ``computed_at``, ``enricher_version`` and the rest, no ``data``; empty for a bare
    document), which ``/enrichment/stats`` judges the enricher by (database, 2026-11-30)."""
    if relpath not in groupings.payloads:
        return None, {}
    doc = groupings.payloads[relpath]
    envelope: dict[str, Any] = {}
    if isinstance(doc, dict) and "enricher_id" in doc:
        envelope = _scalars({k: v for k, v in doc.items() if k != "data"})
        doc = doc.get("data")
    if not isinstance(doc, dict) or not isinstance(doc.get(key), list):
        written.refused.append((relpath, f"holds no {key} list"))
        return None, {}
    return doc, envelope


def _scalars(doc: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if isinstance(v, (str, int, float, bool)) or v is None}


def _sha256(doc: Any) -> str:
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _ids_by_natural(conn: Connection, table: Any, natural_ids: Iterable[str]) -> dict[str, int]:
    keys = sorted(set(natural_ids))
    found: dict[str, int] = {}
    pk = table.c.entity_id if table is entities else table.c.insight_id
    for start in range(0, len(keys), 5000):
        chunk = keys[start : start + 5000]
        found.update(
            conn.execute(select(table.c.natural_id, pk).where(table.c.natural_id.in_(chunk))).all()
        )
    return found


class _Writer:
    def __init__(self, conn: Connection, build_id: int, written: GroupingsWritten) -> None:
        self.conn = conn
        self.build_id = build_id
        self.written = written
        self.cluster_of: dict[str, int] = {}

    def group_id(self, natural_id: str, kind: str) -> int:
        if natural_id not in self.cluster_of:
            self.conn.execute(
                pg_insert(cluster_ids)
                .values(kind=kind, natural_id=natural_id)
                .on_conflict_do_nothing(index_elements=["natural_id"])
            )
            self.cluster_of[natural_id] = self.conn.execute(
                select(cluster_ids.c.cluster_id).where(cluster_ids.c.natural_id == natural_id)
            ).scalar_one()
        return self.cluster_of[natural_id]

    def group(self, natural_id: str, kind: str, label: str, **columns: Any) -> int:
        cluster_id = self.group_id(natural_id, kind)
        self.conn.execute(
            insert(clusters).values(
                build_id=self.build_id, cluster_id=cluster_id, kind=kind, label=label, **columns
            )
        )
        self.written.groups[kind] += 1
        return cluster_id

    def members(self, cluster_id: int, rows: list[dict[str, Any]]) -> None:
        # A group's member_count is len(rows), given to group(): the members written, not the
        # file's count, which also counts members with no row (5,443 on drill 0059, 2026-11-30).
        if rows:
            self.conn.execute(
                insert(cluster_members),
                [dict(build_id=self.build_id, cluster_id=cluster_id, **r) for r in rows],
            )
            self.written.members += len(rows)


def _refuse_missing(written: GroupingsWritten, relpath: str, what: str, missing: list[str]) -> None:
    if missing:
        written.refused.append(
            (
                relpath,
                f"{len(missing)} members name a {what} the corpus has no row for,"
                f" e.g. {missing[0]}",
            )
        )


def _topic_rows(
    members: Iterable[Any], topic_ids: Mapping[str, int], missing: list[str]
) -> list[dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for position, m in enumerate(members):
        if not isinstance(m, dict) or not isinstance(m.get("topic_id"), str):
            continue
        entity_id = topic_ids.get(m["topic_id"])
        if entity_id is None:
            missing.append(m["topic_id"])
            continue
        strength = m.get("strength", m.get("similarity_to_centroid"))
        rows.setdefault(
            entity_id,
            dict(
                entity_id=entity_id,
                insight_id=None,
                strength=strength,
                lift_to_cluster=m.get("lift_to_cluster"),
                is_anchor=bool(m.get("anchor")),
                position=position,
            ),
        )
    return list(rows.values())


def _member_items(
    members: Iterable[Any], topic_ids: Mapping[str, int]
) -> dict[str, dict[str, list[str]]]:
    """Each topic member's ``episode_ids`` and ``news_item_ids`` as the file lists them, kept in
    the cluster's ``detail["member_items"]`` by topic id, empty lists left out. The storyline's
    news lists come from scored matches no row keeps, so they cannot be rebuilt from rows. A
    topic with no row is left out, as :func:`_topic_rows` leaves it out of the members: one rule
    for a group's topics (plan row 20)."""
    kept: dict[str, dict[str, list[str]]] = {}
    for m in members:
        if not isinstance(m, dict) or not isinstance(m.get("topic_id"), str):
            continue
        if m["topic_id"] not in topic_ids:
            continue
        lists = {
            key: [str(v) for v in m[key]]
            for key in ("episode_ids", "news_item_ids")
            if isinstance(m.get(key), list) and m[key]
        }
        if lists:
            kept.setdefault(m["topic_id"], lists)
    return kept


def _themes(w: _Writer, doc: Mapping[str, Any], topic_ids: Mapping[str, int]) -> None:
    missing: list[str] = []
    for position, c in enumerate(doc["clusters"]):
        natural_id = c.get("graph_compound_parent_id")
        if not isinstance(natural_id, str) or kind_of(natural_id) != "theme":
            w.written.refused.append((THEMES, f"a cluster has no tc: id: {natural_id!r}"))
            continue
        anchor = c.get("cil_alias_target_topic_id")
        rows = _topic_rows(c.get("members") or [], topic_ids, missing)
        cluster_id = w.group(
            natural_id,
            "theme",
            str(c.get("canonical_label") or natural_id),
            position=position,
            member_count=len(rows),
            anchor_entity_id=topic_ids.get(anchor) if isinstance(anchor, str) else None,
            detail={
                **{k: v for k, v in c.items() if k not in _THEME_KEYS},
                "member_items": _member_items(c.get("members") or [], topic_ids),
            },
        )
        w.members(cluster_id, rows)
    _refuse_missing(w.written, THEMES, "topic", missing)


def _storylines(w: _Writer, doc: Mapping[str, Any], topic_ids: Mapping[str, int]) -> None:
    missing: list[str] = []
    supers = 0
    for c in doc["clusters"]:
        sth = c.get("super_theme_id")
        if isinstance(sth, str) and kind_of(sth) == "super_theme" and sth not in w.cluster_of:
            w.group(
                sth,
                "super_theme",
                str(c.get("super_theme_label") or sth),
                position=supers,
                # A super-theme's children are storylines (parent_id), not member rows.
                member_count=0,
                detail={"long_tail": bool(c.get("super_theme_is_long_tail"))},
            )
            supers += 1
    for position, c in enumerate(doc["clusters"]):
        natural_id = c.get("graph_compound_parent_id")
        if not isinstance(natural_id, str) or kind_of(natural_id) != "storyline":
            w.written.refused.append((STORYLINES, f"a cluster has no thc: id: {natural_id!r}"))
            continue
        sth = c.get("super_theme_id")
        anchors = [m for m in c.get("members") or [] if isinstance(m, dict) and m.get("anchor")]
        anchor = anchors[0].get("topic_id") if anchors else None
        rows = _topic_rows(c.get("members") or [], topic_ids, missing)
        cluster_id = w.group(
            natural_id,
            "storyline",
            str(c.get("canonical_label") or natural_id),
            position=position,
            parent_id=w.cluster_of.get(sth) if isinstance(sth, str) else None,
            member_count=len(rows),
            anchor_entity_id=topic_ids.get(anchor) if isinstance(anchor, str) else None,
            state=c.get("state") if c.get("state") in ("active", "quiet") else None,
            aliases=[str(a) for a in c.get("aliases") or []],
            created_at=_instant(c.get("created_at")),
            last_active_at=_instant(c.get("last_active_at")),
            detail={
                **{k: v for k, v in c.items() if k not in _STORYLINE_KEYS},
                "member_items": _member_items(c.get("members") or [], topic_ids),
            },
        )
        w.members(cluster_id, rows)
    _refuse_missing(w.written, STORYLINES, "topic", missing)


def _insight_clusters(w: _Writer, doc: Mapping[str, Any], insight_ids: Mapping[str, int]) -> None:
    missing: list[str] = []
    for position, c in enumerate(doc["clusters"]):
        natural_id = c.get("cluster_id")
        if not isinstance(natural_id, str) or kind_of(natural_id) != "insight":
            w.written.refused.append((INSIGHT_CLUSTERS, f"a cluster has no ic: id: {natural_id!r}"))
            continue
        rows: dict[int, dict[str, Any]] = {}
        unresolved: list[str] = []
        for member_position, m in enumerate(c.get("members") or []):
            if not isinstance(m, dict) or not isinstance(m.get("insight_id"), str):
                continue
            insight_id = insight_ids.get(m["insight_id"])
            if insight_id is None:
                unresolved.append(m["insight_id"])
                continue
            rows.setdefault(
                insight_id,
                dict(
                    entity_id=None,
                    insight_id=insight_id,
                    strength=m.get("similarity_to_centroid"),
                    lift_to_cluster=None,
                    is_anchor=False,
                    position=member_position,
                ),
            )
        missing.extend(unresolved)
        if not rows:
            # A cluster none of whose members has a row is no group (database's review R8: 429 of
            # snapshot-prod-20261128's were written with member_count 0): refused by name.
            w.written.refused.append(
                (
                    INSIGHT_CLUSTERS,
                    f"{natural_id} has no member the corpus has a row for: {', '.join(unresolved)}",
                )
            )
            continue
        cluster_id = w.group(
            natural_id,
            "insight",
            str(c.get("canonical_insight") or natural_id),
            position=position,
            member_count=len(rows),
            detail={k: v for k, v in c.items() if k not in _INSIGHT_KEYS},
        )
        w.members(cluster_id, list(rows.values()))
    _refuse_missing(w.written, INSIGHT_CLUSTERS, "insight", missing)


def _history(w: _Writer, relpath: str, doc: Mapping[str, Any]) -> None:
    history = doc.get("id_history")
    if not isinstance(history, dict):
        return
    rows: dict[str, dict[str, Any]] = {}
    for old, new in (history.get("successors") or {}).items():
        if isinstance(old, str) and isinstance(new, str) and new:
            rows[old] = dict(old_natural_id=old, new_natural_id=new, change="successor")
    for old in history.get("gone") or []:
        if isinstance(old, str) and old not in rows:
            rows[old] = dict(old_natural_id=old, new_natural_id=None, change="gone")
    if rows:
        w.conn.execute(
            pg_insert(cluster_id_history)
            .values([dict(build_id=w.build_id, **r) for r in rows.values()])
            .on_conflict_do_nothing(index_elements=["build_id", "old_natural_id"])
        )
        w.written.history += len(rows)


class CanonicalConflict(ValueError):
    """The canonical document puts one insight in two canonicals: the document is refused whole
    and the transaction rolls back, as no one of the two can be chosen."""


def _uuid(value: Any) -> Optional[str]:
    try:
        return str(uuid.UUID(value)) if isinstance(value, str) else None
    except ValueError:
        return None


def _similarity(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _served_insights(conn: Connection, insight_ids: Iterable[int]) -> set[int]:
    keys = sorted(set(insight_ids))
    served: set[int] = set()
    for start in range(0, len(keys), 5000):
        chunk = keys[start : start + 5000]
        served.update(
            conn.execute(
                select(insights.c.insight_id).where(
                    insights.c.insight_id.in_(chunk),
                    # Internal import: every served insight, as corpus_checks reads (RFC-138 §3.1).
                    insight_shown(insights, viewer=Viewer.ADMIN),
                )
            ).scalars()
        )
    return served


def _canonicals(w: _Writer, doc: Mapping[str, Any]) -> None:
    """Write the canonical document (plan row 27). A member that is not a served insight
    (:func:`graph.insight_shown`) is left out and counted; a canonical left with fewer than two
    members, or whose representative is not one of them, is refused; an insight in two canonicals
    raises :class:`CanonicalConflict`. The counts are computed over the members written, never
    taken from the payload."""
    written = w.written
    entries: list[tuple[str, Mapping[str, Any], dict[str, Optional[float]]]] = []
    canonical_of: dict[str, str] = {}
    for c in doc["canonicals"]:
        natural_id = _uuid(c.get("id")) if isinstance(c, dict) else None
        if natural_id is None or any(natural_id == e[0] for e in entries):
            what = c.get("id") if isinstance(c, dict) else c
            written.refused.append(
                (CANONICAL, f"a canonical has no UUID id or a repeated one: {what!r}")
            )
            continue
        members: dict[str, Optional[float]] = {}
        for m in c.get("members") or []:
            if not isinstance(m, dict) or not isinstance(m.get("insight"), str):
                continue
            key = m["insight"]
            if canonical_of.setdefault(key, natural_id) != natural_id:
                raise CanonicalConflict(
                    f"{key} is in canonicals {canonical_of[key]} and {natural_id}:"
                    " the canonical document is refused"
                )
            members.setdefault(key, _similarity(m.get("similarity")))
        entries.append((natural_id, c, members))
    insight_ids = _ids_by_natural(w.conn, insights, canonical_of)
    served = _served_insights(w.conn, insight_ids.values())
    unserved = [k for k in canonical_of if insight_ids.get(k) not in served]
    kept: list[tuple[str, Mapping[str, Any], dict[int, Optional[float]]]] = []
    small: list[str] = []
    unrepresented: list[str] = []
    for natural_id, c, members in entries:
        rows = {insight_ids[k]: sim for k, sim in members.items() if insight_ids.get(k) in served}
        if len(rows) < 2:
            small.append(natural_id)
        elif insight_ids.get(str(c.get("representative")), -1) not in rows:
            unrepresented.append(natural_id)
        else:
            kept.append((natural_id, c, rows))
    if unserved:
        written.refused.append(
            (CANONICAL, f"{len(unserved)} members are not served insights, e.g. {unserved[0]}")
        )
    if small:
        written.refused.append(
            (CANONICAL, f"{len(small)} canonicals keep fewer than 2 members, e.g. {small[0]}")
        )
    if unrepresented:
        written.refused.append(
            (
                CANONICAL,
                f"{len(unrepresented)} canonicals' representative is not a kept member,"
                f" e.g. {unrepresented[0]}",
            )
        )
    if kept:
        w.conn.execute(
            pg_insert(canonical_insight_ids)
            .values([dict(natural_id=n) for n, _c, _rows in kept])
            .on_conflict_do_nothing(index_elements=["natural_id"])
        )
        ids = {
            str(n): int(i)
            for n, i in w.conn.execute(
                select(
                    canonical_insight_ids.c.natural_id, canonical_insight_ids.c.canonical_insight_id
                ).where(canonical_insight_ids.c.natural_id.in_([n for n, _c, _rows in kept]))
            ).all()
        }
        w.conn.execute(
            insert(canonical_insights),
            [
                dict(
                    build_id=w.build_id,
                    canonical_insight_id=ids[n],
                    representative_insight_id=insight_ids[c["representative"]],
                    insight_type=(
                        c.get("insight_type") if isinstance(c.get("insight_type"), str) else None
                    ),
                    member_count=len(rows),
                    item_count=0,
                    speaker_count=0,
                    publisher_count=0,
                )
                for n, c, rows in kept
            ],
        )
        members_rows = [
            dict(build_id=w.build_id, insight_id=i, canonical_insight_id=ids[n], similarity=sim)
            for n, _c, rows in kept
            for i, sim in rows.items()
        ]
        w.conn.execute(insert(canonical_insight_members), members_rows)
        _canonical_counts(w.conn, w.build_id)
        written.groups["canonical"] += len(kept)
        written.canonical_members += len(members_rows)
    _canonical_history(w, doc)


def _canonical_counts(conn: Connection, build_id: int) -> None:
    """Set each canonical's counts of ``build_id`` from its members, in one statement."""
    m, i, a, ci = canonical_insight_members.c, insights.c, insight_attribution.c, content_items.c
    counts = (
        select(
            m.canonical_insight_id.label("cid"),
            func.count(distinct(m.insight_id)).label("n_members"),
            func.count(distinct(i.item_id)).label("n_items"),
            func.count(distinct(a.person_id)).label("n_speakers"),
            func.count(distinct(ci.source_id)).label("n_publishers"),
            func.min(ci.published_at).label("n_first"),
            func.max(ci.published_at).label("n_last"),
        )
        .select_from(
            canonical_insight_members.join(insights, i.insight_id == m.insight_id)
            .join(content_items, ci.item_id == i.item_id)
            .outerjoin(insight_attribution, a.insight_id == m.insight_id)
        )
        .where(m.build_id == build_id)
        .group_by(m.canonical_insight_id)
        .subquery()
    )
    k = canonical_insights.c
    conn.execute(
        update(canonical_insights)
        .where(k.build_id == build_id, k.canonical_insight_id == counts.c.cid)
        .values(
            member_count=counts.c.n_members,
            item_count=counts.c.n_items,
            speaker_count=counts.c.n_speakers,
            publisher_count=counts.c.n_publishers,
            first_published_at=counts.c.n_first,
            last_published_at=counts.c.n_last,
        )
    )


def _canonical_history(w: _Writer, doc: Mapping[str, Any]) -> None:
    """The document's merges and splits, then the published build's history, so an id retired
    two builds ago still resolves through its chain."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    bad = 0
    for h in doc.get("history") or []:
        old = _uuid(h.get("old_id")) if isinstance(h, dict) else None
        new = _uuid(h.get("new_id")) if isinstance(h, dict) else None
        kind = h.get("kind") if isinstance(h, dict) else None
        if old is None or new is None or old == new or kind not in ("merge", "split"):
            bad += 1
            continue
        rows[(old, new)] = dict(build_id=w.build_id, old_id=old, new_id=new, kind=kind)
    if bad:
        w.written.refused.append(
            (CANONICAL, f"{bad} history lines name no old and new UUID or no merge or split kind")
        )
    h = canonical_insight_id_history
    if rows:
        w.written.canonical_history += len(
            w.conn.execute(
                pg_insert(h)
                .values(list(rows.values()))
                .on_conflict_do_nothing()
                .returning(h.c.kind)
            ).all()
        )
    published = (
        select(cluster_builds.c.build_id)
        .where(cluster_builds.c.state == "published")
        .scalar_subquery()
    )
    w.written.canonical_history += len(
        w.conn.execute(
            pg_insert(h)
            .from_select(
                ["build_id", "old_id", "new_id", "kind"],
                select(literal(w.build_id), h.c.old_id, h.c.new_id, h.c.kind).where(
                    h.c.build_id == published
                ),
            )
            .on_conflict_do_nothing()
            .returning(h.c.kind)
        ).all()
    )


def _event_kind(line: Mapping[str, Any]) -> Optional[str]:
    if isinstance(line.get("kind"), str) and line["kind"]:
        return str(line["kind"])
    for changed in (line.get("changes") or {}).values():
        for change in changed if isinstance(changed, list) else []:
            kind = kind_of(change.get("id", "")) if isinstance(change, dict) else None
            if kind is not None:
                return kind
    return None


def _events(conn: Connection, groupings: Groupings, written: GroupingsWritten) -> None:
    for relpath in HISTORY:
        if relpath not in groupings.history:
            continue
        rows = []
        for n, line in enumerate(groupings.history[relpath], start=1):
            if line is None:
                continue
            try:
                at = _instant(line.get("ts")) if isinstance(line, dict) else None
            except ValueError as exc:
                written.refused.append((f"{relpath}:{n}", f"unreadable: {exc}"))
                continue
            kind = _event_kind(line) if isinstance(line, dict) else None
            if at is None or kind is None:
                written.refused.append((f"{relpath}:{n}", "the line names no time or no kind"))
                continue
            changes = {k: v for k, v in line.items() if k not in ("ts", "kind")}
            rows.append(dict(at=at, kind=kind, changes=changes, source=Path(relpath).name))
        source = Path(relpath).name
        latest = conn.execute(
            select(func.max(cluster_events.c.at)).where(cluster_events.c.source == source)
        ).scalar_one()
        rows = [r for r in rows if latest is None or r["at"] > latest]
        if rows:
            conn.execute(insert(cluster_events), rows)
            written.events += len(rows)


def _write_build(
    conn: Connection, groupings: Groupings, written: GroupingsWritten, state: str
) -> None:
    read = {rel: _read(groupings, rel, written) for rel in (THEMES, STORYLINES, INSIGHT_CLUSTERS)}
    read[CANONICAL] = _read(groupings, CANONICAL, written, key="canonicals")
    present = {rel: doc for rel, (doc, _envelope) in read.items() if doc is not None}
    if present:
        topics = [
            m.get("topic_id")
            for rel in (THEMES, STORYLINES)
            for c in (present.get(rel) or {}).get("clusters", [])
            for m in c.get("members") or []
            if isinstance(m, dict)
        ] + [
            c.get("cil_alias_target_topic_id")
            for c in (present.get(THEMES) or {}).get("clusters", [])
        ]
        topic_ids = _ids_by_natural(conn, entities, [t for t in topics if isinstance(t, str)])
        insight_keys = [
            m.get("insight_id")
            for c in (present.get(INSIGHT_CLUSTERS) or {}).get("clusters", [])
            for m in c.get("members") or []
            if isinstance(m, dict)
        ]
        insight_ids = _ids_by_natural(
            conn, insights, [i for i in insight_keys if isinstance(i, str)]
        )
        storylines = present.get(STORYLINES) or {}
        registry = storylines.get("registry")
        stats = {
            rel: _scalars({k: v for k, v in doc.items() if k != "registry"})
            for rel, doc in present.items()
        }
        # The storyline registry's health, which /corpus/clustering/health serves: one object, kept
        # whole. Its ``vanished`` list is a snapshot of that run's health, never looked up by id.
        health = storylines.get("registry_health")
        if STORYLINES in present and isinstance(health, dict):
            stats[STORYLINES]["registry_health"] = health
        for rel in present:
            if read[rel][1]:
                stats[rel]["envelope"] = read[rel][1]
        build_id = conn.execute(
            insert(cluster_builds)
            .values(
                rule_version="files",
                inputs={rel: {"sha256": _sha256(groupings.payloads[rel])} for rel in present},
                registry_state=registry if isinstance(registry, dict) else {},
                stats=stats,
                state=state,
                published_at=func.now() if state == "published" else None,
            )
            .returning(cluster_builds.c.build_id)
        ).scalar_one()
        written.build_id = build_id
        w = _Writer(conn, build_id, written)
        if THEMES in present:
            _themes(w, present[THEMES], topic_ids)
        if STORYLINES in present:
            _storylines(w, present[STORYLINES], topic_ids)
        if INSIGHT_CLUSTERS in present:
            _insight_clusters(w, present[INSIGHT_CLUSTERS], insight_ids)
        if CANONICAL in present:
            _canonicals(w, present[CANONICAL])
        for rel, doc in present.items():
            _history(w, rel, doc)


class EmptiedKind(ValueError):
    """A payload's document holds no group of a kind the published build has groups of."""


def _refuse_emptied(
    conn: Connection, written: GroupingsWritten, allow_empty_kinds: frozenset[str]
) -> None:
    """Raise :class:`EmptiedKind` when a document of the new build holds no group of a kind the
    published build has: an empty document comes from a failure upstream (an empty index, a
    reader that returned nothing) far more often than from a corpus with no themes, and publishing
    it would wipe the kind (3,480 themes on dry0066). The raise rolls the transaction back."""
    builds = cluster_builds.c
    published = conn.execute(
        select(builds.build_id).where(builds.state == "published")
    ).scalar_one_or_none()
    if published is None or written.build_id is None:
        return
    held = (
        conn.execute(select(builds.inputs).where(builds.build_id == written.build_id)).scalar_one()
        or {}
    )
    counts: dict[str, int] = dict(
        conn.execute(
            select(clusters.c.kind, func.count())
            .where(clusters.c.build_id == published)
            .group_by(clusters.c.kind)
        ).all()
    )
    if CANONICAL in held:
        counts["canonical"] = conn.execute(
            select(func.count()).where(canonical_insights.c.build_id == published)
        ).scalar_one()
    for rel in held:
        for kind in DOCUMENT_KINDS.get(rel, ()):
            if counts.get(kind) and not written.groups[kind] and kind not in allow_empty_kinds:
                raise EmptiedKind(
                    f"{rel} holds no {kind} group and the published build {published} has"
                    f" {counts[kind]}: refused (pass allow_empty_kinds to empty it)"
                )


def _carry(conn: Connection, written: GroupingsWritten) -> None:
    """Copy into the new build every kind its documents did not hold, from the published build:
    the groups (same durable ids, labels, state and detail), their members, their id history,
    and the build's inputs, stats and registry of the absent documents."""
    builds = cluster_builds.c
    published = conn.execute(
        select(builds.build_id, builds.inputs, builds.stats, builds.registry_state).where(
            builds.state == "published"
        )
    ).first()
    if published is None or written.build_id is None:
        return
    new = written.build_id
    held = conn.execute(select(builds.inputs).where(builds.build_id == new)).scalar_one() or {}
    absent = [rel for rel in DOCUMENT_KINDS if rel not in held]
    kinds = [kind for rel in absent for kind in DOCUMENT_KINDS[rel]]
    if not kinds:
        return
    old = published.build_id
    if CANONICAL in absent:
        _carry_canonicals(conn, old, written)
    kinds = [kind for kind in kinds if kind != "canonical"]
    copied = [c.name for c in clusters.c if c.name != "build_id"]
    conn.execute(
        insert(clusters).from_select(
            ["build_id", *copied],
            select(literal(new), *[clusters.c[n] for n in copied]).where(
                clusters.c.build_id == old, clusters.c.kind.in_(kinds)
            ),
        )
    )
    for kind, count in conn.execute(
        select(clusters.c.kind, func.count())
        .where(clusters.c.build_id == new, clusters.c.kind.in_(kinds))
        .group_by(clusters.c.kind)
    ).all():
        written.carried[kind] += int(count)
    m = cluster_members.c
    members = [c.name for c in cluster_members.c if c.name not in ("build_id", "member_id")]
    written.carried["members"] += conn.execute(
        insert(cluster_members).from_select(
            ["build_id", *members],
            select(literal(new), *[m[n] for n in members])
            .select_from(
                cluster_members.join(
                    clusters,
                    (clusters.c.build_id == m.build_id) & (clusters.c.cluster_id == m.cluster_id),
                )
            )
            .where(m.build_id == old, clusters.c.kind.in_(kinds))
            .order_by(m.member_id),
        )
    ).rowcount
    h = cluster_id_history.c
    history = [
        dict(
            build_id=new,
            old_natural_id=r.old_natural_id,
            new_natural_id=r.new_natural_id,
            change=r.change,
        )
        for r in conn.execute(
            select(h.old_natural_id, h.new_natural_id, h.change).where(h.build_id == old)
        ).all()
        if kind_of(r.old_natural_id) in kinds
    ]
    if history:
        conn.execute(
            pg_insert(cluster_id_history)
            .values(history)
            .on_conflict_do_nothing(index_elements=["build_id", "old_natural_id"])
        )
        written.carried["history"] += len(history)
    inputs, stats = dict(published.inputs or {}), dict(published.stats or {})
    values: dict[str, Any] = {
        "inputs": {**held, **{rel: inputs[rel] for rel in absent if rel in inputs}},
        "stats": {
            **{rel: stats[rel] for rel in absent if rel in stats},
            **(conn.execute(select(builds.stats).where(builds.build_id == new)).scalar_one() or {}),
        },
    }
    if STORYLINES in absent:
        values["registry_state"] = published.registry_state or {}
    conn.execute(update(cluster_builds).where(builds.build_id == new).values(**values))


def _carry_canonicals(conn: Connection, old: int, written: GroupingsWritten) -> None:
    """Copy the published build's canonicals, their members and their id history into the new
    build, as they are: a canonical carried is the published one, its counts included."""
    new = written.build_id
    for table, key in (
        (canonical_insights, "canonical"),
        (canonical_insight_members, "canonical_members"),
        (canonical_insight_id_history, "canonical_history"),
    ):
        names = [c.name for c in table.c if c.name != "build_id"]
        written.carried[key] += len(
            conn.execute(
                insert(table)
                .from_select(
                    ["build_id", *names],
                    select(literal(new), *[table.c[n] for n in names]).where(
                        table.c.build_id == old
                    ),
                )
                .returning(table.c.build_id)
            ).all()
        )


def _import_seed(conn: Connection, corpus_root: Path, written: GroupingsWritten) -> None:
    """Import the history seed file while it is pending: its id is not the published registry's
    ``seeded_from`` (Common's ``clustering_history.seed_status``). An unreadable file, or one with
    no id or registry, is refused."""
    from podcast_scraper.db.cluster_seeds import write_seed

    path = corpus_root / SEED
    if not path.is_file():
        return
    try:
        seed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        written.refused.append((SEED, f"unreadable: {exc}"))
        return
    if not (
        isinstance(seed, dict) and isinstance(seed.get("id"), str) and seed["id"]
    ) or not isinstance(seed.get("registry"), dict):
        written.refused.append((SEED, "the seed names no id or no registry"))
        return
    registry = conn.execute(
        select(cluster_builds.c.registry_state).where(cluster_builds.c.state == "published")
    ).scalar_one_or_none()
    if isinstance(registry, dict) and registry.get("seeded_from") == seed["id"]:
        return
    if write_seed(conn, seed["id"], seed["registry"]):
        written.seeds += 1


def import_groupings(conn: Connection, corpus_root: Path) -> GroupingsWritten:
    """Write the clustering files under ``corpus_root`` (:func:`read_groupings`) as one published
    build; nothing when a build is already published (a second import)."""
    groupings = read_groupings(corpus_root)
    written = GroupingsWritten(refused=list(groupings.refused))
    published = conn.execute(
        select(cluster_builds.c.build_id).where(cluster_builds.c.state == "published")
    ).first()
    if published is None:
        _write_build(conn, groupings, written, "published")
    _events(conn, groupings, written)
    _import_seed(conn, Path(corpus_root), written)
    return written


def publish_groupings(
    conn: Connection,
    groupings: Groupings,
    *,
    carry_over: bool = False,
    allow_empty_kinds: frozenset[str] = frozenset(),
    bump: bool = True,
) -> GroupingsWritten:
    """After a clustering run: write its documents as a new build, publish it in place of the
    published one (now ``retired``), and delete retired builds but the newest, so undo can publish
    the previous build. Nothing is published when it holds no clustering document. Call it in the
    run's transaction; durable group ids are kept by natural id.

    With ``carry_over`` (over rows, where each step hands only what it computed) a kind whose
    document the payload does not hold (:data:`DOCUMENT_KINDS`) is copied from the published build
    (:func:`_carry`) rather than left empty, and a document that holds no group of a kind the
    published build has raises :class:`EmptiedKind` unless the kind is in ``allow_empty_kinds``
    (no nightly caller passes it). On files every document is read, so a missing file still means
    no group of its kind.

    With ``groupings.seed_id`` set and a build written, the seed is taken for the build in the
    same transaction (``cluster_seeds.take_seed``): one not pending raises
    ``cluster_seeds.SeedNotPending``, and any raise leaves the seed pending. ``bump`` False when
    the caller bumps the corpus revision itself, last in its transaction (rule 7)."""
    written = GroupingsWritten(refused=list(groupings.refused))
    _write_build(conn, groupings, written, "built")
    if carry_over:
        _refuse_emptied(conn, written, allow_empty_kinds)
        _carry(conn, written)
    if written.build_id is not None:
        if groupings.seed_id is not None:
            from podcast_scraper.db.cluster_seeds import take_seed

            take_seed(conn, groupings.seed_id, written.build_id)
            written.seed_taken = groupings.seed_id
        builds = cluster_builds.c
        conn.execute(
            update(cluster_builds).where(builds.state == "published").values(state="retired")
        )
        conn.execute(
            update(cluster_builds)
            .where(builds.build_id == written.build_id)
            .values(state="published", published_at=func.now())
        )
        newest_retired = (
            select(func.max(builds.build_id)).where(builds.state == "retired").scalar_subquery()
        )
        conn.execute(
            delete(cluster_builds).where(
                builds.state == "retired", builds.build_id < newest_retired
            )
        )
    _events(conn, groupings, written)
    if bump and written.build_id is not None:
        from podcast_scraper.upgrade.rows import bump_corpus_revision

        # What is served changed: a reader cached on the catalog token must see it (rule 7).
        bump_corpus_revision(conn)
    return written


def publish_groupings_payload(
    engine: Engine,
    groupings: Groupings,
    holder: str,
    *,
    wait_s: float = 600.0,
    poll_s: float = 1.0,
    allow_empty_kinds: frozenset[str] = frozenset(),
) -> GroupingsWritten:
    """Publish a clustering step's payload over rows, outside an enricher (Common's index stage
    with themes and insight clusters): ``corpus`` shared and ``build:groupings`` exclusive under
    ``holder``, one transaction, the kinds it does not hold carried over. A lease held elsewhere
    is waited for, every ``poll_s``, up to ``wait_s``, then :class:`leases.LeaseRefused` is
    raised. A document emptying a published kind raises :class:`EmptiedKind` (see
    :func:`publish_groupings`), the published build kept. Returns what
    :func:`publish_groupings` wrote: the published build's id (``None`` when the payload held no
    document) and what it refused, which a caller counts (Common's db_sync, ``OUTCOMES``)."""
    import time

    from podcast_scraper.db import leases

    wanted = [
        leases.LeaseRequest(leases.CORPUS, leases.SHARED),
        leases.LeaseRequest(leases.build_resource("groupings"), leases.EXCLUSIVE),
    ]
    deadline = time.monotonic() + wait_s
    while True:
        try:
            taken = leases.acquire(engine, wanted, holder)
            break
        except leases.LeaseRefused:
            if time.monotonic() >= deadline:
                raise
            time.sleep(poll_s)
    try:
        with engine.begin() as conn:
            leases.heartbeat(conn, holder, taken)
            written = publish_groupings(
                conn, groupings, carry_over=True, allow_empty_kinds=allow_empty_kinds
            )
    finally:
        leases.release(engine, holder)
    return written
