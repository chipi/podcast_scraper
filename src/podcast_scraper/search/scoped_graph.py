"""Served from rows, the corpus graph over the items that name some entities (plan row 49, item 1).

``get_corpus_graph`` builds every served item's KG and GI into one graph and holds it per process:
on the prod snapshot 18 s after a 24 s GI read, 551,096 nodes and 3.2 GB. A question about one
person, topic or show reads a few hundred of those items. :func:`scoped_corpus_graph` builds the
graph of the served items naming the entities (``intents.scope_items``), newest first and at most
``max_items``, and builds it per call: nothing is held but the corpus-wide inputs below.

Host reconciliation (``CorpusGraph._reconcile_feed_hosts``) cannot run on those items alone. A
person's ``role`` is the last item's in catalog order over the whole corpus, a host is demoted when
they speak nowhere in the corpus, and an unnamed voice merges only when all its episodes are under
one show. So it runs once per corpus token on a graph of every item's people, episodes and shows
and of who speaks (:func:`host_facts`), unchanged, and a scoped graph takes its outcome
(:class:`HostFacts`) for the people it holds. The facts are built off the request path: the first
build is single-flight, and after a corpus write a request is served the last facts while the
background builder builds the new ones (``perf_cache.get_or_compute``'s ``stale_ok``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, Iterator, Mapping, Optional, Sequence, Set, Tuple

from podcast_scraper import read_hooks
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.graph_id_utils import is_numbered_speaker_label, strip_layer_prefixes
from podcast_scraper.search.corpus_graph import _normalize_type, CorpusGraph

logger = logging.getLogger(__name__)

#: Served items a scoped graph holds at most; more are left out, newest kept, and the caller is
#: told (the second value :func:`scoped_corpus_graph` returns). On the dry0066 database
#: no subject reaches it: the widest, a person in 209 items, builds 23,726 nodes in 2.2-2.8 s at
#: a 352 MB process peak. The cap bounds what a growing corpus can make one request build.
DEFAULT_MAX_ITEMS = 500
#: Items whose KG rows :func:`host_facts` reads per round, so every item's KG is never held at once.
HOST_FACTS_CHUNK = 500

_HOST_NODE_TYPES = frozenset({"person", "episode", "podcast"})
_HOST_EDGE_TYPES = frozenset({"MENTIONS", "HAS_EPISODE"})
# The scoped graph and the host facts are aggregates, one answer for everyone (RFC-138 §4): every
# read is the public view.
_VIEWER = Viewer.PUBLIC
_FACTS_NS = "graph_host_facts"
#: The ``corpus_meta`` key of the host facts the full rows index build stores
#: (:func:`store_host_facts`): over rows the whole-corpus read runs there, not on a request. A
#: read takes the row however old, so the facts can lag up to one nightly build.
HOST_FACTS_KEY = "host_facts"
#: The facts over every served item, a show in review's too, which a viewer who sees review reads
#: (database, 2026-12-13): over public items alone a host only a show in review carries had none,
#: so an admin's graph neither demoted nor merged for them. :data:`HOST_FACTS_KEY` stays the
#: public items' facts, so a listener's graph is unchanged.
HOST_FACTS_ADMIN_KEY = "host_facts:admin"
_INPUTS_NS = "graph_scope_inputs"


@dataclass(frozen=True)
class HostFacts:
    """What host reconciliation over the whole corpus gives the people it touches: each person's
    ``role`` once it ran (``mentioned`` for a demoted host), the demoted hosts, the unnamed voices
    merged into a named host with that host's name, and the recurring-host notes.

    ``shows``: the show each unnamed voice with a merge or a note was decided in. An unnamed voice's
    id is not its show's (``person:speaker-03`` is in many), and the facts are stored, so a
    request's graph can hold the id under a show the facts never saw: one whose episode came after
    them, or a public show once the facts' show is unpublished (RFC-138 §3, database 2026-12-12).
    :func:`_apply_host_facts` applies a voice's merge or note only where its node's shows in that
    graph are exactly that one.

    ``speaks``: each named host with the sources (shows) they speak in, over every served show,
    a show in review included. A host is demoted when they speak in no show the viewer may see,
    decided per request (:func:`_apply_host_facts`): ``roles`` and ``demoted`` are the public
    corpus's at the last index build, so a host who speaks only in a show in review was kept for a
    listener while that show was public, and an admin who sees it got the listener's demotion
    (database, 2026-12-12). ``None`` where the row predates it or the corpus has no speech.

    A viewer who sees review reads the facts built over every served item
    (:data:`HOST_FACTS_ADMIN_KEY`), so a host only a show in review carries has a role, a demotion
    and merges there; a listener reads the public items' (database, 2026-12-13)."""

    roles: Mapping[str, str]
    demoted: FrozenSet[str]
    merges: Mapping[str, str]
    names: Mapping[str, str]
    notes: Mapping[str, str]
    shows: Mapping[str, str] = field(default_factory=dict)
    speaks: Optional[Mapping[str, FrozenSet[int]]] = None


class _HostGraph(CorpusGraph):
    """The people, episodes and shows of every item, speech known by :attr:`speakers`: all that
    ``_reconcile_feed_hosts`` reads. The merge it decides is recorded, not rebuilt."""

    def __init__(self, identity_map: Optional[Dict[str, str]]) -> None:
        super().__init__(identity_map=identity_map)
        self.speakers: Set[str] = set()
        self.merges: Dict[str, str] = {}

    def _person_has_speech(self, person_id: str) -> bool:
        return person_id in self.speakers

    def _apply_identity_map(self, extra_map: Dict[str, str]) -> None:
        self.merges.update(extra_map)


def _host_view(artifact: Dict[str, Any]) -> Dict[str, Any]:
    nodes = [
        n
        for n in artifact.get("nodes") or []
        if _normalize_type(strip_layer_prefixes(str(n.get("id"))), n.get("type"))
        in _HOST_NODE_TYPES
    ]
    kept = {str(n.get("id")) for n in nodes}
    edges = [
        e
        for e in artifact.get("edges") or []
        if e.get("type") in _HOST_EDGE_TYPES
        and str(e.get("from")) in kept
        and str(e.get("to")) in kept
    ]
    return {"nodes": nodes, "edges": edges}


def host_facts_of(
    kg: Iterable[Dict[str, Any]],
    speakers: Mapping[str, str],
    identity_map: Optional[Dict[str, str]],
    *,
    speaker_sources: Optional[Mapping[str, FrozenSet[int]]] = None,
) -> HostFacts:
    """:class:`HostFacts` of a corpus whose items' KG (read views, in catalog order) are ``kg``
    and whose GI speakers are ``speakers`` (id to name, ``intents.shown_quote_speakers``): the
    people, episodes and shows of each KG, then each speaker's GI node, reconciled as
    :meth:`CorpusGraph.build` reconciles the whole graph. ``kg`` is read once, as it comes."""
    graph = _HostGraph(identity_map)
    for artifact in kg:
        graph._ingest(_host_view(artifact), "kg")
    # After every KG, as the GI layer is: a speaker's GI node names them.
    graph._ingest(
        {
            "nodes": [
                {"id": pid, "type": "Person", "properties": {"name": name}}
                for pid, name in speakers.items()
            ]
        },
        "gi",
    )
    graph.speakers = {graph._canon(strip_layer_prefixes(pid)) for pid in speakers}
    graph._reconcile_feed_hosts()
    nodes = graph._nodes
    _named, voice_shows, _episodes = graph._collect_feed_host_voices()
    decided = set(graph.merges) | {
        nid for nid, n in nodes.items() if n.payload.get("recurring_host_note")
    }
    hosts = {
        nid
        for nid, n in nodes.items()
        if n.type == "person"
        and (n.payload.get("role") == "host" or n.payload.get("host_demoted_reason"))
        and not is_numbered_speaker_label(n.payload.get("name") or n.payload.get("label"))
    }
    return HostFacts(
        roles={
            nid: str(n.payload["role"])
            for nid, n in nodes.items()
            if n.type == "person" and "role" in n.payload
        },
        demoted=frozenset(nid for nid, n in nodes.items() if n.payload.get("host_demoted_reason")),
        merges=dict(graph.merges),
        names={
            target: str(nodes[target].payload.get("name") or "")
            for target in set(graph.merges.values())
            if target in nodes
        },
        notes={
            nid: str(n.payload["recurring_host_note"])
            for nid, n in nodes.items()
            if n.payload.get("recurring_host_note")
        },
        shows={
            voice: next(iter(shows))
            for voice, shows in voice_shows.items()
            if voice in decided and len(shows) == 1
        },
        speaks=(
            {h: frozenset(speaker_sources.get(h, ())) for h in hosts} if speaker_sources else None
        ),
    )


def _shown_speakers(engine: Any) -> Dict[str, str]:
    """``intents.shown_quote_speakers`` with parallel hash joins off, in a transaction of its own
    so the setting ends with it (plan item 50 (f)). Over the whole corpus its plan has 26 Parallel
    Hash nodes, whose shared memory outgrew a 64 MB /dev/shm ("could not resize shared memory
    segment"); without them it ran 1.03 s on a dry0066 clone. The read connection is autocommit,
    where a ``SET LOCAL`` does nothing."""
    from sqlalchemy import func, select

    from podcast_scraper.db import intents

    with engine.connect() as conn, conn.begin():
        conn.execute(select(func.set_config("enable_parallel_hash", "off", True)))
        return intents.shown_quote_speakers(conn, viewer=_VIEWER)


def _speaker_sources(engine: Any) -> Dict[str, FrozenSet[int]]:
    """``intents.speaker_sources``, with parallel hash joins off as :func:`_shown_speakers`."""
    from sqlalchemy import func, select

    from podcast_scraper.db import intents

    with engine.connect() as conn, conn.begin():
        conn.execute(select(func.set_config("enable_parallel_hash", "off", True)))
        return intents.speaker_sources(conn)


def _host_facts_over(
    conn: Any, engine: Any, ids: Sequence[int], identity_map: Dict[str, str]
) -> HostFacts:
    """The facts of the items ``ids``: who speaks read on ``engine``, their KG on ``conn``."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.kg.corpus import kg_read_view
    from podcast_scraper.utils.memory import release_freed_memory

    layers = read_hooks.has_graph_layers()
    speakers = _shown_speakers(engine) if layers else {}
    speaker_sources = _speaker_sources(engine) if layers else {}

    def kg() -> Iterator[Dict[str, Any]]:
        for start in range(0, len(ids), HOST_FACTS_CHUNK):
            chunk = list(ids[start : start + HOST_FACTS_CHUNK])
            built = kg_artifacts_from_rows(conn, chunk)
            yield from (kg_read_view(built[i]) for i in chunk if i in built)

    facts = host_facts_of(kg(), speakers, identity_map, speaker_sources=speaker_sources)
    release_freed_memory()
    return facts


def host_facts_value(facts: HostFacts) -> Dict[str, Any]:
    """``facts`` as the JSON :data:`HOST_FACTS_KEY` stores under ``facts``."""
    return {
        "roles": dict(sorted(facts.roles.items())),
        "demoted": sorted(facts.demoted),
        "merges": dict(sorted(facts.merges.items())),
        "names": dict(sorted(facts.names.items())),
        "notes": dict(sorted(facts.notes.items())),
        "shows": dict(sorted(facts.shows.items())),
        **(
            {"speaks": {h: sorted(s) for h, s in sorted(facts.speaks.items())}}
            if facts.speaks is not None
            else {}
        ),
    }


def host_facts_of_value(value: Mapping[str, Any]) -> HostFacts:
    """The :class:`HostFacts` a :data:`HOST_FACTS_KEY` row holds."""
    facts = value["facts"]
    return HostFacts(
        roles=dict(facts["roles"]),
        demoted=frozenset(facts["demoted"]),
        merges=dict(facts["merges"]),
        names=dict(facts["names"]),
        notes=dict(facts["notes"]),
        # A row written before the shows were recorded has none: its voices' merges and notes are
        # not applied (:func:`_apply_host_facts`) until the next index build rewrites it.
        shows=dict(facts.get("shows") or {}),
        speaks=(
            {h: frozenset(int(x) for x in s) for h, s in facts["speaks"].items()}
            if "speaks" in facts
            else None
        ),
    )


def _stored_host_facts(key: str = HOST_FACTS_KEY) -> Optional[HostFacts]:
    from sqlalchemy import select

    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import corpus_meta

    with read_connection(corpus_ro_engine()) as conn:
        value = conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == key)
        ).scalar_one_or_none()
    return None if value is None else host_facts_of_value(value)


def store_host_facts(engine: Any, root: Path) -> bool:
    """Build the host facts over every served item on ``engine`` (the ``pipeline_rw`` engine of
    the full rows index build, which has no statement timeout) and store them
    as ``corpus_meta`` :data:`HOST_FACTS_KEY`, stamped with the published identity build and the
    catalog token they were built from. ``True`` when the facts changed, which bumps
    ``corpus_revision`` so a cached read takes the new row; the stamps alone move nothing."""
    from sqlalchemy import func, select
    from sqlalchemy.dialects.postgresql import insert

    from podcast_scraper import perf_cache
    from podcast_scraper.db.schema import corpus_meta, identity_builds
    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.server.catalog_cache import token_of
    from podcast_scraper.server.catalog_rows import catalog_from_rows
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    with perf_cache.fresh():
        identity_map = read_hooks.entity_id_map(root)
    with engine.connect() as conn:
        token = token_of(conn)
        build = conn.execute(
            select(func.max(identity_builds.c.build_id)).where(
                identity_builds.c.state == "published"
            )
        ).scalar_one_or_none()
        # The public shows' facts, every listener's (RFC-138 §4), and every served show's, the
        # admin's (HOST_FACTS_ADMIN_KEY).
        built = {}
        for key, viewer in ((HOST_FACTS_KEY, Viewer.PUBLIC), (HOST_FACTS_ADMIN_KEY, Viewer.ADMIN)):
            catalog = catalog_from_rows(conn, viewer=viewer)
            ids = [r.item_id for r in catalog if r.item_id is not None]
            built[key] = host_facts_value(_host_facts_over(conn, engine, ids, identity_map))
        facts = built[HOST_FACTS_KEY]
        conn.rollback()
    changed = False
    with engine.begin() as conn:
        for key, value_facts in built.items():
            value = {"identity_build": build, "catalog_token": token, "facts": value_facts}
            statement = insert(corpus_meta).values(key=key, value=value)
            upsert = statement.on_conflict_do_update(
                index_elements=[corpus_meta.c.key],
                set_={"value": statement.excluded.value, "updated_at": func.now()},
            )
            before = conn.execute(
                select(corpus_meta.c.value).where(corpus_meta.c.key == key).with_for_update()
            ).scalar_one_or_none()
            conn.execute(upsert)
            changed = changed or before is None or before.get("facts") != value_facts
        if changed:
            bump_corpus_revision(conn)
    logger.info(
        "host facts stored: %d items, %d roles, identity build %s, changed %s",
        len(ids),
        len(facts["roles"]),
        build,
        changed,
    )
    return changed


def _build_host_facts(root: Path, viewer: Viewer = _VIEWER) -> HostFacts:
    """The stored facts when :data:`HOST_FACTS_KEY` holds a row, however old; else built over rows
    on ``corpus_ro``, as before the row existed. For a viewer who sees review, the
    :data:`HOST_FACTS_ADMIN_KEY` row when there is one; before a build stored it, the public
    facts, as before it existed (building over every item on a request could pass corpus_ro's
    statement timeout)."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_cache import cached_catalog

    if viewer.sees_review:
        admin = _stored_host_facts(HOST_FACTS_ADMIN_KEY)
        if admin is not None:
            return admin
    stored = _stored_host_facts()
    if stored is not None:
        return stored
    identity_map, _people, _spellings = _scope_inputs(root)
    ids = [r.item_id for r in cached_catalog(root, viewer=_VIEWER) if r.item_id is not None]
    with read_connection(corpus_ro_engine()) as conn:
        return _host_facts_over(conn, corpus_ro_engine(), ids, identity_map)


def host_facts(root: Path, *, viewer: Viewer = _VIEWER) -> HostFacts:
    """:class:`HostFacts` of the corpus at ``root`` for ``viewer`` (the public's unless it sees
    review), per corpus token: the first build waits (single-flight), a later token serves the
    last facts while the background builder builds."""
    from podcast_scraper import perf_cache

    root = Path(root)
    admin = viewer.sees_review
    facts: HostFacts = perf_cache.get_or_compute(
        _FACTS_NS,
        f"{root.resolve()}|admin" if admin else str(root.resolve()),
        perf_cache.corpus_mtime(root),
        lambda: _build_host_facts(root, Viewer.ADMIN if admin else _VIEWER),
        stale_ok=True,
    )
    return facts


def _scope_inputs(root: Path) -> Tuple[Dict[str, str], Any, Dict[str, Tuple[str, str]]]:
    """The corpus-wide inputs every graph build reads, per corpus token: the identity map, the
    person display and the topic spellings (``get_corpus_graph`` reads the same three)."""
    from podcast_scraper import perf_cache
    from podcast_scraper.identity.display import person_display
    from podcast_scraper.search.corpus_graph import _topic_spellings_from_rows

    def build() -> Tuple[Dict[str, str], Any, Dict[str, Tuple[str, str]]]:
        return (
            read_hooks.entity_id_map(root),
            person_display(root),
            _topic_spellings_from_rows(),
        )

    inputs: Tuple[Dict[str, str], Any, Dict[str, Tuple[str, str]]] = perf_cache.get_or_compute(
        _INPUTS_NS, str(Path(root).resolve()), perf_cache.corpus_mtime(root), build, stale_ok=True
    )
    return inputs


def _decided_here(graph: CorpusGraph, facts: HostFacts, nid: str) -> bool:
    """Whether the merge or note the facts hold for ``nid`` belongs on its node in ``graph``: a
    named person's always; an unnamed voice's only when the node's shows in ``graph`` are exactly
    the one it was decided in (:attr:`HostFacts.shows`). ``graph`` holds only what its viewer may
    see, read for this request, so a show the viewer may not see never places one."""
    node = graph._nodes[nid]
    if not is_numbered_speaker_label(node.payload.get("name") or node.payload.get("label")):
        return True
    show = facts.shows.get(nid)
    episodes = graph._person_episodes(nid)
    here = {graph._episode_podcast(ep) for ep in episodes} - {None}
    return show is not None and here == {show}


def _apply_host_facts(
    graph: CorpusGraph, facts: HostFacts, visible_sources: Optional[FrozenSet[int]] = None
) -> None:
    """What ``_reconcile_feed_hosts`` over the whole corpus did to the people ``graph`` holds,
    a host's demotion decided on the shows ``visible_sources`` (the viewer's) when the facts know
    where each host speaks (:attr:`HostFacts.speaks`)."""
    reason = "no attributed speech (metadata-only, #1169)"
    for nid, node in graph._nodes.items():
        if node.type != "person":
            continue
        if nid in facts.roles:
            node.payload["role"] = facts.roles[nid]
        if nid in facts.demoted:
            node.payload["host_demoted_reason"] = reason
        if facts.speaks is not None and visible_sources is not None and nid in facts.speaks:
            if facts.speaks[nid] & visible_sources:
                node.payload["role"] = "host"
                node.payload.pop("host_demoted_reason", None)
            else:
                node.payload["role"] = "mentioned"
                node.payload["host_demoted_reason"] = reason
        if nid in facts.notes and _decided_here(graph, facts, nid):
            node.payload["recurring_host_note"] = facts.notes[nid]
    merges = {
        v: t
        for v, t in facts.merges.items()
        if v in graph._nodes and _decided_here(graph, facts, v)
    }
    if not merges:
        return
    absent = {t for t in merges.values() if t not in graph._nodes}
    graph._apply_identity_map(merges)
    for target in absent:
        graph._nodes[target].payload["name"] = facts.names.get(target, "")


def assemble(
    kg: Iterable[Dict[str, Any]],
    gi: Iterable[Dict[str, Any]],
    *,
    identity_map: Optional[Dict[str, str]],
    people: Any,
    topic_spellings: Mapping[str, Tuple[str, str]],
    derive_speaker_links: bool,
    facts: Optional[HostFacts],
    visible_sources: Optional[FrozenSet[int]] = None,
) -> CorpusGraph:
    """The graph of these items' KG then GI (read views), as :meth:`CorpusGraph.build` builds
    it, with ``facts`` (the whole corpus's host reconciliation) in place of its own, a host's
    demotion decided on ``visible_sources``, the shows its viewer may see."""
    graph = CorpusGraph(identity_map=identity_map, people=people)
    for artifact in kg:
        graph._ingest(artifact, "kg")
    for artifact in gi:
        graph._ingest(artifact, "gi")
    if derive_speaker_links:
        graph._derive_speaker_links()
    if facts is not None:
        _apply_host_facts(graph, facts, visible_sources)
    graph._spell_topics(topic_spellings)
    graph._spell_people()
    return graph


def scoped_corpus_graph(
    root: Path,
    *,
    entity_ids: Sequence[str] = (),
    insight_ids: Sequence[str] = (),
    source_ids: Sequence[str] = (),
    item_natural_ids: Sequence[str] = (),
    second_hop: Optional[str] = None,
    max_items: int = DEFAULT_MAX_ITEMS,
    derive_speaker_links: bool = False,
    reconcile_hosts: bool = False,
    viewer: Viewer,
) -> Tuple[CorpusGraph, bool]:
    """The corpus graph over the served items a graph of these subjects reads
    (``intents.scope_items``: the items naming ``entity_ids``' canonical groups, the items of the
    insights, sources and items named, and those its ``second_hop`` reaches), at most
    ``max_items`` of them, and whether more were left out. Served from rows only.

    Built as :meth:`CorpusGraph.build` builds the whole graph, over those items of every
    registered type (``entity_types``; the whole graph reads podcast KG only): each episode's KG in
    catalog order, then each other item's in scope order, then the GI (when a stage owns the GI
    layer) in item id order, as Common's hook reads them, so a node is what the whole graph makes
    of the same items.
    ``reconcile_hosts`` applies :func:`host_facts`, the whole corpus's reconciliation, in place of
    the graph's own. ``viewer`` decides which items are in scope (RFC-138) and which host facts
    apply: the public items' for a listener, every served item's for a viewer who sees review."""
    from podcast_scraper.content_types import entity_types
    from podcast_scraper.db import intents
    from podcast_scraper.db.artifacts_from_rows import (
        gi_artifacts_from_rows,
        kg_artifacts_from_rows,
    )
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.grounded_insights_view import gi_read_view
    from podcast_scraper.kg.corpus import kg_read_view
    from podcast_scraper.server.catalog_cache import cached_catalog

    root = Path(root)
    identity_map, people, spellings = _scope_inputs(root)
    facts = host_facts(root, viewer=viewer) if reconcile_hosts else None
    visible = _visible_sources(viewer) if facts is not None and facts.speaks is not None else None
    layers = read_hooks.has_graph_layers()
    with read_connection(corpus_ro_engine()) as conn:
        scope, truncated = intents.scope_items(
            conn,
            entity_ids=entity_ids,
            insight_ids=insight_ids,
            source_ids=source_ids,
            item_natural_ids=item_natural_ids,
            second_hop=second_hop,
            content_types=entity_types(),
            gi_types=intents.GI_CONTENT_TYPES if layers else (),
            limit=max_items,
            viewer=viewer,
        )
        in_scope = set(scope)
        # The episodes in catalog order, then the articles in scope order (newest first): an
        # entity is one entity whatever source names it (batch 3 item 3).
        kg_ids = [r.item_id for r in cached_catalog(root, viewer=viewer) if r.item_id in in_scope]
        episodes = set(kg_ids)
        kg_ids += [i for i in scope if i not in episodes]
        kg = kg_artifacts_from_rows(conn, kg_ids)
        gi = gi_artifacts_from_rows(conn, sorted(in_scope), viewer=viewer) if layers else {}
    graph = assemble(
        [kg_read_view(kg[i]) for i in kg_ids if i in kg],
        [gi_read_view(gi[i]) for i in sorted(gi)],
        identity_map=identity_map,
        people=people,
        topic_spellings=spellings,
        derive_speaker_links=derive_speaker_links,
        facts=facts,
        visible_sources=visible,
    )
    return graph, truncated


def _visible_sources(viewer: Viewer) -> FrozenSet[int]:
    """``intents.visible_sources`` for ``viewer``'s class, cached on the catalog token and never
    served stale: an unpublish must reach the next request."""
    from podcast_scraper import perf_cache
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_cache import catalog_token

    def read() -> FrozenSet[int]:
        with read_connection(corpus_ro_engine()) as conn:
            return intents.visible_sources(conn, viewer=viewer)

    found: FrozenSet[int] = perf_cache.get_or_compute(
        "graph_visible_sources", viewer.value, catalog_token(), read
    )
    return found


__all__ = [
    "DEFAULT_MAX_ITEMS",
    "HostFacts",
    "assemble",
    "host_facts",
    "host_facts_of",
    "scoped_corpus_graph",
]
