"""In-memory cross-layer corpus graph — unified GIL + KG traversal (#849 Slice B).

RFC-091's KG-proximity signal needs to traverse from a query entity to the
*insight* nodes that retrieval ranks. Insights live only in the GIL layer, while
entities/episodes/topics live in the KG layer; the two are joined on **exact
shared canonical IDs** (`person:{slug}`, `org:{slug}`, `topic:{slug}`,
`episode:{episode_id}` are identical across `*.gi.json` and `*.kg.json`).
This module loads both layers and unifies them into one undirected
in-memory graph with `neighbors()` / `get_node()` / `bfs()`.

Design notes:

- **Undirected adjacency.** Proximity is reachability, so an edge connects its
  endpoints in both directions (a 2-hop person→episode→insight path is what the
  signal exploits).
- **Type from id prefix.** Node `type` is derived from the canonical id prefix so
  the GIL `Person` node and the KG `Entity(kind=person)` node unify into one
  `person` node, and RFC-091's `type in ("insight", "segment")` check works.
- **Hand-rolled adjacency, live BFS.** At corpus scale (~700 episodes, ~15k
  insights, ~20–30k nodes) a dict adjacency with live ≤3-hop BFS is sufficient;
  no graph library or precomputed adjacency cache is needed (RFC-091 OQ-1).

Consumer: RFC-091 `KGProximitySearch` (separate module, builds on `bfs()`).
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Set, Tuple

from .. import read_hooks
from ..graph_id_utils import (
    is_numbered_speaker_label as _looks_like_speaker_label,
    is_unresolved_speaker_placeholder,
    strip_layer_prefixes,
)

logger = logging.getLogger(__name__)

# Canonical id prefix → normalized node type. Keeps GIL `Person` and KG
# `Entity(kind=person)` as one `person` node, etc.
_TYPE_BY_PREFIX = {
    "person": "person",
    "org": "org",
    "topic": "topic",
    "episode": "episode",
    "insight": "insight",
    "quote": "quote",
    "podcast": "podcast",
    "segment": "segment",
}


#: The graph's own names for an item and its source, which every relational answer serves: KG 3.0
#: and GI 4.0 call them ``ContentItem`` and ``Source`` (an item or source whose id has no prefix
#: above, a news article and its feed, takes its type from here; batch 4 item 70).
_TYPE_BY_ARTIFACT_TYPE = {"ContentItem": "episode", "Source": "podcast"}


def _normalize_type(node_id: str, raw_type: Any) -> str:
    """Derive node type from the canonical id prefix; fall back to artifact type."""
    prefix = node_id.split(":", 1)[0] if ":" in node_id else ""
    mapped = _TYPE_BY_PREFIX.get(prefix)
    if mapped:
        return mapped
    return _TYPE_BY_ARTIFACT_TYPE.get(str(raw_type), str(raw_type or "").lower())


@dataclass
class Node:
    """A unified corpus-graph node."""

    id: str
    type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    layers: Set[str] = field(default_factory=set)  # {"gi", "kg"}


class CorpusGraph:
    """Undirected, in-memory union of the GIL and KG artifact graphs."""

    def __init__(
        self, identity_map: Optional[Dict[str, str]] = None, people: Optional[Any] = None
    ) -> None:
        self._nodes: Dict[str, Node] = {}
        self._adj: Dict[str, Set[str]] = {}
        # Typed adjacency (RFC-094 / #882): node -> [(neighbor, edge_type)], undirected.
        # Lets the relational-query layer distinguish meaning-bearing edges on the same
        # node pair (e.g. Person→Insight "STATES" vs Insight→MENTIONS→Entity). The
        # untyped `_adj` still backs `neighbors`/`bfs` (proximity is type-agnostic).
        self._typed_adj: Dict[str, List[Tuple[str, str]]] = {}
        # variant_id -> canonical_id (#852). Collapses cross-episode entity-spelling
        # variants at read-time; empty = faithful artifact union.
        self._id_map: Dict[str, str] = dict(identity_map or {})
        # The ledger's display view: a joined person's node carries the group's one
        # spelling, not whichever artifact's name was ingested last.
        self._people = people

    # --- construction ----------------------------------------------------------

    def _canon(self, node_id: str) -> str:
        return self._id_map.get(node_id, node_id)

    def _upsert_node(self, node_id: str, ntype: str, props: Dict[str, Any], source: str) -> None:
        node = self._nodes.get(node_id)
        if node is None:
            self._nodes[node_id] = Node(
                id=node_id, type=ntype, payload=dict(props), layers={source}
            )
            return
        # Later source (GI is ingested after KG) wins on overlapping keys — GIL
        # payloads are richer for insights/quotes/persons.
        node.payload.update(props)
        node.layers.add(source)
        if not node.type and ntype:
            node.type = ntype

    def _spell_people(self) -> None:
        """Every joined person node's ``name`` becomes the group's one spelling."""
        if self._people is None:
            return
        for nid, node in self._nodes.items():
            if node.type != "person":
                continue
            name = node.payload.get("name")
            if isinstance(name, str) and name.strip():
                node.payload["name"] = self._people.shown(nid, name) or name

    def _spell_topics(self, spellings: Mapping[str, Tuple[str, str]]) -> None:
        """A topic node takes its one ``(label, slug)`` where its items spell it differently."""
        for nid, (label, slug) in spellings.items():
            node = self._nodes.get(self._canon(nid))
            if node is not None and node.type == "topic":
                node.payload["label"] = label
                node.payload["slug"] = slug

    def _add_edge(self, frm: str, to: str, edge_type: str = "") -> None:
        self._adj.setdefault(frm, set()).add(to)
        self._adj.setdefault(to, set()).add(frm)  # undirected
        self._typed_adj.setdefault(frm, []).append((to, edge_type))
        self._typed_adj.setdefault(to, []).append((frm, edge_type))

    def _ingest(self, artifact: Dict[str, Any], source: str) -> None:
        for node in artifact.get("nodes") or []:
            if not isinstance(node, dict):
                continue
            raw_id = node.get("id")
            if raw_id is None:
                continue
            nid = self._canon(strip_layer_prefixes(str(raw_id)))
            props_any = node.get("properties")
            props = props_any if isinstance(props_any, dict) else {}
            self._upsert_node(nid, _normalize_type(nid, node.get("type")), props, source)
        for edge in artifact.get("edges") or []:
            if not isinstance(edge, dict):
                continue
            frm = edge.get("from")
            to = edge.get("to")
            if frm is None or to is None:
                continue
            self._add_edge(
                self._canon(strip_layer_prefixes(str(frm))),
                self._canon(strip_layer_prefixes(str(to))),
                str(edge.get("type") or ""),
            )

    def _derive_speaker_links(self) -> None:
        """Add direct ``person ↔ insight`` edges via a shared quote (#849 Slice C).

        The KG/GIL artifacts have no `SPEAKER_OF` edge — a person reaches an
        insight only in 2 hops (person—`SPOKEN_BY`—quote—`SUPPORTED_BY`—insight).
        For the RFC-091 proximity signal the person→insight path is the most
        valuable, so we synthesize a 1-hop shortcut. This is purely structural
        (person→quote→insight via node types), so it needs no new artifact edge
        types — which is why Slice C does **not** touch the KG schema.
        """
        for nid, node in list(self._nodes.items()):
            if node.type != "person":
                continue
            # Snapshot neighbor sets — _add_edge mutates self._adj[nid] below.
            for quote_id in list(self._adj.get(nid, set())):
                q = self._nodes.get(quote_id)
                if q is None or q.type != "quote":
                    continue
                for insight_id in list(self._adj.get(quote_id, set())):
                    ins = self._nodes.get(insight_id)
                    if ins is not None and ins.type == "insight":
                        self._add_edge(nid, insight_id, "STATES")

    # --- feed-anchored host reconciliation (#1056) -----------------------------

    def _episode_podcast(self, episode_id: str) -> Optional[str]:
        """The podcast a given episode belongs to (via ``HAS_ITEM``), or None."""
        for nbr in self.typed_neighbors(episode_id, "HAS_ITEM"):
            node = self._nodes.get(nbr)
            if node is not None and node.type == "podcast":
                return nbr
        return None

    def _person_episodes(self, person_id: str) -> List[str]:
        """Episodes a person is attached to (Person→``MENTIONS``→Episode, #1056)."""
        return [
            nbr
            for nbr in self.typed_neighbors(person_id, "MENTIONS")
            if (n := self._nodes.get(nbr)) is not None and n.type == "episode"
        ]

    def _person_has_speech(self, person_id: str) -> bool:
        """True when the person is attributed any speech in the corpus — a ``SPOKEN_BY``
        quote or a derived ``STATES`` insight.

        The voice-match signal (#1169): a ``role == "host"`` person who never speaks anywhere
        in the corpus is a **metadata-only name** — feed-description NER noise ("Twitter") or a
        non-speaking mention — not a real host *voice*. This is the deterministic filter that
        recurrence alone cannot do: a feed description is constant across episodes, so a bogus
        name recurs just like the real host; only "does this name actually speak" separates them.
        """
        for etype in ("SPOKEN_BY", "STATES"):
            for nbr in self.typed_neighbors(person_id, etype):
                n = self._nodes.get(nbr)
                if n is not None and n.type in ("quote", "insight"):
                    return True
        return False

    def _demote_speechless_hosts(self) -> None:
        """Demote a named ``role == "host"`` person with no attributed speech to ``mentioned``.

        A host name that never speaks in the corpus is a metadata-only artefact (feed-description
        NER noise, a non-speaking mention), not a real host *voice* (#1169). Unnamed ``SPEAKER_NN``
        host voices are left untouched — the back-fill merge in :meth:`_reconcile_feed_hosts`
        handles those, not this demotion.

        No-op when the corpus carries no speech attribution at all (no ``SPOKEN_BY`` / ``STATES``
        anywhere): without it there is no basis to tell a real host voice from a name, so every
        host is left as-is (a KG-only corpus with no GI quotes stays a faithful union).
        """
        persons = [(nid, node) for nid, node in self._nodes.items() if node.type == "person"]
        if not any(self._person_has_speech(nid) for nid, _ in persons):
            return
        for nid, node in persons:
            if str(node.payload.get("role") or "").lower() != "host":
                continue
            if _looks_like_speaker_label(node.payload.get("name") or node.payload.get("label")):
                continue  # unnamed SPEAKER_NN host voice — back-fill handles it, not demotion
            if not self._person_has_speech(nid):
                node.payload["role"] = "mentioned"
                node.payload["host_demoted_reason"] = "no attributed speech (metadata-only, #1169)"

    def _reconcile_feed_hosts(self) -> None:
        """Name recurring hosts of network-authored feeds across a show (#1056).

        Each episode is diarized independently, so a recurring host whose name the
        per-episode roster never resolves (network feed: author is the org, no
        self-intro) surfaces as a bare ``SPEAKER_03`` Person — even when a *sibling*
        episode of the same show *did* name that host. We anchor cross-episode
        identity on **(feed, host role)** rather than voice fingerprints (no ML):
        when a show has exactly one *recurring* named host (host in ≥2 episodes), its
        unnamed host voices are merged into that person. Ambiguous shows (co-hosts,
        no recurring named host) are left unnamed but **tagged** so the surface can
        say "recurring host — not auto-named" instead of a bare ``SPEAKER_03``.

        Guards (deliberately conservative — a wrong name is worse than none):
        - only ``role == "host"`` voices are ever touched (never guests);
        - an unnamed voice is merged only if it is *feed-exclusive* (its episodes sit
          under a single podcast — a shared ``person:speaker-00`` node spanning shows
          is ambiguous and skipped);
        - the target must recur as host in ≥2 episodes of that feed;
        - exactly one such recurring named host per feed (else it's a co-host show).

        Runs a **voice-match confirmation** first (#1169): a named ``role == "host"`` person
        with no attributed speech anywhere is a metadata-only name (feed-description NER noise,
        a non-speaking mention) and is demoted to ``mentioned`` before the merge below — so the
        show-description host path can supply high-recall candidates without leaking false hosts.
        """
        self._demote_speechless_hosts()
        named, unnamed_pods, unnamed_eps = self._collect_feed_host_voices()

        # Aggregate feed-exclusive unnamed host voices per podcast. Episode-scoped ids (#1b) turn
        # a recurring unnamed host into many singleton nodes under one show rather than a single
        # shared node; deciding merge/tag on the *union* of their episodes makes the outcome
        # identical whether the corpus carries the legacy shared id or the new per-episode one.
        pod_voices: Dict[str, Set[str]] = defaultdict(set)  # pod -> its feed-exclusive voice ids
        pod_unnamed_eps: Dict[str, Set[str]] = defaultdict(set)  # pod -> union of their episodes
        for voice_id, pods in unnamed_pods.items():
            if len(pods) != 1:
                continue  # ambiguous: a shared SPEAKER_00 node spanning shows (legacy) — skip
            pod = next(iter(pods))
            pod_voices[pod].add(voice_id)
            pod_unnamed_eps[pod] |= unnamed_eps[voice_id]

        merge_map: Dict[str, str] = {}
        for pod, voices in pod_voices.items():
            recurring = {h for h, eps in named.get(pod, {}).items() if len(eps) >= 2}
            if len(recurring) == 1:
                merge_map.update({v: next(iter(recurring)) for v in voices})
            elif len(pod_unnamed_eps[pod]) >= 2:
                # Opt1: can't name it, but the show has a recurring unnamed host — say so honestly.
                note = self._recurring_host_note(pod)
                for voice_id in voices:
                    self._nodes[voice_id].payload["recurring_host_note"] = note

        # B1 (#1190): collapse cross-episode spelling variants of a NAMED host within each feed.
        merge_map.update(self._collapse_host_name_variants(named))

        if merge_map:
            self._apply_identity_map(merge_map)

    def _collect_feed_host_voices(
        self,
    ) -> "tuple[Dict[str, Dict[str, Set[str]]], Dict[str, Set[str]], Dict[str, Set[str]]]":
        """Group host Person nodes per podcast into named vs. unnamed voices (#1056 helper).

        Returns ``(named, unnamed_pods, unnamed_eps)``: ``named[pod][host_id] -> episodes``;
        ``unnamed_pods[voice_id] -> podcasts it spans``; ``unnamed_eps[voice_id] -> its episodes``.
        """
        named: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
        unnamed_pods: Dict[str, Set[str]] = defaultdict(set)
        unnamed_eps: Dict[str, Set[str]] = defaultdict(set)
        for pid, node in self._nodes.items():
            episodes = self._host_person_episodes(pid, node)
            if not episodes:
                continue
            is_unnamed = _looks_like_speaker_label(
                node.payload.get("name") or node.payload.get("label")
            )
            for ep in episodes:
                pod = self._episode_podcast(ep)
                if pod is None:
                    continue
                if is_unnamed:
                    unnamed_pods[pid].add(pod)
                    unnamed_eps[pid].add(ep)
                else:
                    named[pod][pid].add(ep)
        return named, unnamed_pods, unnamed_eps

    @staticmethod
    def _same_person_variant(a: str, b: str) -> bool:
        """The ``host_variant`` rule of the identity stage (#1190); without it, no two spellings are
        one person."""
        return read_hooks.host_variants(a, b)

    def _collapse_host_name_variants(
        self, named: "Dict[str, Dict[str, Set[str]]]"
    ) -> Dict[str, str]:
        """B1 (#1190): within a feed, collapse spelling-variant NAMED hosts onto the dominant
        spelling — the cross-episode consistency the per-episode roster cannot reach (each episode
        is diarized/named in isolation, so a recurring host with no metadata reference can surface
        as "Erica Barris" in one episode and "Erika Barris" in another). The spelling with the most
        episodes wins (ties: the longer/lexicographically-first name). Distinct people are never
        merged (see :meth:`_same_person_variant`)."""
        merge: Dict[str, str] = {}
        for hosts in named.values():
            items = [
                (pid, str(self._nodes[pid].payload.get("name") or ""), len(eps))
                for pid, eps in hosts.items()
            ]
            items = [it for it in items if len(it[1].split()) >= 2]
            # canonical-first: most episodes, then longer name, then lexicographic
            items.sort(key=lambda x: (-x[2], -len(x[1]), x[1]))
            for i, (pid_i, name_i, _n) in enumerate(items):
                if pid_i in merge:
                    continue
                for pid_j, name_j, _m in items[i + 1 :]:
                    if pid_j in merge:
                        continue
                    if self._same_person_variant(name_i, name_j):
                        merge[pid_j] = pid_i
        return merge

    def _host_person_episodes(self, pid: str, node: Any) -> Optional[List[str]]:
        """Episodes a ``role == "host"`` Person node owns, or None when it isn't a host voice."""
        if node.type != "person":
            return None
        if str(node.payload.get("role") or "").lower() != "host":
            return None
        return self._person_episodes(pid) or None

    def _recurring_host_note(self, pod: str) -> str:
        """The honest "recurring host — not auto-named" tag for a show's unnamed host voice."""
        show = self._nodes.get(pod)
        show_title = (show.payload.get("title") if show else None) or "this show"
        return f"recurring host of {show_title} — not auto-named"

    def _apply_identity_map(self, extra_map: Dict[str, str]) -> None:
        """Collapse nodes per ``extra_map`` (variant→canonical), rebuilding adjacency.

        Generalises the ingest-time ``identity_map`` to a post-build merge: a remapped
        node's edges move onto its canonical target and the node disappears. A merged-away
        node never overrides the target's ``name``/``label`` (the target is the real
        person; the voice id is not), so a ``SPEAKER_03`` merge can't un-name a host.
        """
        self._id_map.update(extra_map)
        old_nodes, old_typed = self._nodes, self._typed_adj
        self._nodes, self._adj, self._typed_adj = {}, {}, {}
        for nid, node in old_nodes.items():
            cid = self._canon(nid)
            payload = node.payload
            if cid != nid:  # merged away — drop identity keys so it can't rename the target
                payload = {k: v for k, v in node.payload.items() if k not in ("name", "label")}
            self._upsert_node(cid, node.type, payload, next(iter(node.layers), "kg"))
        seen_edges: Set[Tuple[str, str, str]] = set()
        for frm, neighbors in old_typed.items():
            for to, etype in neighbors:
                cf, ct = self._canon(frm), self._canon(to)
                if cf == ct:
                    continue  # self-loop created by the merge
                key = (cf, ct, etype) if cf <= ct else (ct, cf, etype)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                self._add_edge(cf, ct, etype)

    @classmethod
    def build(
        cls,
        corpus_dir: Path | str,
        *,
        validate: bool = False,
        derive_speaker_links: bool = False,
        reconcile_hosts: bool = False,
        identity_map: Optional[Dict[str, str]] = None,
        people: Optional[Any] = None,
        topic_spellings: Optional[Mapping[str, Tuple[str, str]]] = None,
    ) -> "CorpusGraph":
        """Build the unified graph from all GI + KG artifacts under *corpus_dir*.

        When ``derive_speaker_links`` is True, add 1-hop ``person ↔ insight``
        shortcuts (see ``_derive_speaker_links``). Off by default so the graph is
        a faithful union of the artifacts; RFC-091's proximity layer opts in.

        When ``reconcile_hosts`` is True, name recurring network-feed hosts across a
        show's episodes (see ``_reconcile_feed_hosts``, #1056). Off by default; the
        exploration/relational surfaces opt in.

        ``identity_map`` (#852) is an optional ``variant_id → canonical_id`` map
        (e.g. from entity canonicalization) applied at ingest so cross-episode
        spelling variants collapse to one node.

        ``topic_spellings`` (``{topic id: (label, slug)}``) is how a topic its items spell
        differently is shown; served from rows it defaults to the entities rows'
        (``artifacts_from_rows.topic_spellings_from_rows``). The files hold no such row, so there a
        topic keeps the last item's spelling unless it is given.
        """
        corpus_dir = Path(corpus_dir)
        graph = cls(identity_map=identity_map, people=people)
        # KG first, then GI: GI payloads win on overlap (see _upsert_node).
        for data in _kg_artifacts(corpus_dir, validate=validate):
            graph._ingest(data, "kg")
        for source, data in read_hooks.graph_artifacts(corpus_dir, validate=validate):
            graph._ingest(data, source)
        if derive_speaker_links:
            graph._derive_speaker_links()
        if reconcile_hosts:
            graph._reconcile_feed_hosts()
        if topic_spellings is None:
            topic_spellings = _topic_spellings_from_rows()
        graph._spell_topics(topic_spellings)
        graph._spell_people()  # after any merge, so it sees the final ids
        from ..utils.memory import release_freed_memory

        release_freed_memory()
        logger.debug(
            "Built corpus graph: %d nodes, %d adjacency entries",
            len(graph._nodes),
            len(graph._adj),
        )
        return graph

    # --- access ----------------------------------------------------------------
    #
    # Every lookup takes an id through the identity map first. The graph holds only canonical ids,
    # so a joined member's id (what an agent gets from a file or an older answer) finds the
    # group's node instead of nothing. An unresolved speaker placeholder (``person:speaker-03``)
    # is not: host reconciliation maps one per episode, and the same placeholder names a
    # different voice in every episode, so a bare one names nobody.

    def canonical(self, node_id: str) -> str:
        """The id this graph holds for *node_id*: the ledger canonical of a joined member."""
        if is_unresolved_speaker_placeholder(node_id):
            return node_id
        return self._canon(node_id)

    def get_node(self, node_id: Optional[str]) -> Optional[Node]:
        """Return the node for *node_id*, or ``None`` if absent/``None``."""
        if node_id is None:
            return None
        return self._nodes.get(self.canonical(node_id))

    def neighbors(self, node_id: str) -> List[str]:
        """Undirected neighbors of *node_id* (sorted for determinism)."""
        return sorted(self._adj.get(self.canonical(node_id), set()))

    def typed_neighbors(self, node_id: str, edge_type: str) -> List[str]:
        """Neighbors reached from *node_id* by an edge of *edge_type* (RFC-094 / #882).

        Sorted, de-duplicated. Edge type plus the neighbor's node type disambiguate the
        meaning-bearing edges — e.g. ``typed_neighbors(person, "STATES")`` yields the
        insights a person stated, while ``typed_neighbors(entity, "MENTIONS")`` yields
        insights that mention the entity, even though both are person/org↔insight pairs.
        """
        return sorted(
            {
                nbr
                for nbr, etype in self._typed_adj.get(self.canonical(node_id), ())
                if etype == edge_type
            }
        )

    def degree(self, node_id: str) -> int:
        """Number of (undirected) neighbors of *node_id*."""
        return len(self._adj.get(self.canonical(node_id), ()))

    def nodes_by_type(self, node_type: str) -> List[str]:
        """Sorted ids of all nodes whose normalized type is *node_type*."""
        return sorted(nid for nid, n in self._nodes.items() if n.type == node_type)

    def bfs(self, start_id: str, max_hops: int = 3) -> Dict[str, int]:
        """BFS hop-distances from *start_id* (inclusive), bounded by *max_hops*.

        Returns ``{node_id: hop_distance}`` for every node reachable within
        ``max_hops`` (start at hop 0). The primitive RFC-091 scores as
        ``1 / (hop + 1)``.
        """
        start_id = self.canonical(start_id)
        if start_id not in self._adj and start_id not in self._nodes:
            return {}
        dist: Dict[str, int] = {start_id: 0}
        queue: deque[str] = deque([start_id])
        while queue:
            cur = queue.popleft()
            hop = dist[cur]
            if hop >= max_hops:
                continue
            for nbr in self._adj.get(cur, ()):  # noqa: SIM118 - set membership iter
                if nbr not in dist:
                    dist[nbr] = hop + 1
                    queue.append(nbr)
        return dist

    def __len__(self) -> int:
        return len(self._nodes)


# Process-level cache (mirrors providers/ml/embedding_loader.py): graphs are
# expensive to build and reused across searches. Keyed by resolved corpus path.
_corpus_graphs: Dict[tuple[str, bool, bool, bool, float], CorpusGraph] = {}
_corpus_graphs_lock = threading.Lock()


def _topic_spellings_from_rows() -> Dict[str, Tuple[str, str]]:
    """Served from rows, the entities rows' spelling of each topic its items spell differently;
    from the files, none."""
    from ..db.settings import corpus_served_from_rows

    if not corpus_served_from_rows():
        return {}
    from ..db.artifacts_from_rows import topic_spellings_from_rows
    from ..db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return topic_spellings_from_rows(conn)


def _kg_artifacts(corpus_dir: Path, *, validate: bool) -> Iterator[Dict[str, Any]]:
    """Each served item's KG artifact: from the files, the newest run's per episode, matching the
    catalog's membership rule (a superseded run must not shape the graph the API serves); served
    from rows, the catalog's items rebuilt from rows."""
    from ..db.settings import corpus_served_from_rows

    if corpus_served_from_rows():
        from ..db.artifacts_from_rows import kg_artifacts_from_rows
        from ..db.engines import corpus_ro_engine, read_connection
        from ..db.viewer import Viewer
        from ..server.catalog_cache import cached_catalog

        # The corpus graph is one cached answer for everyone (RFC-138 §4): the public view.
        item_ids = [
            r.item_id
            for r in cached_catalog(corpus_dir, viewer=Viewer.PUBLIC)
            if r.item_id is not None
        ]
        with read_connection(corpus_ro_engine()) as conn:
            built = kg_artifacts_from_rows(conn, item_ids)
        yield from (built[i] for i in item_ids if i in built)
        return
    from ..kg.corpus import (
        iter_kg_artifacts,
        newest_run_artifact_paths,
        scan_kg_artifact_paths,
    )

    paths = newest_run_artifact_paths(corpus_dir, scan_kg_artifact_paths(corpus_dir), ".kg.json")
    for _path, data in iter_kg_artifacts(paths, validate=validate):
        yield data


def get_corpus_graph(
    corpus_dir: Path | str,
    *,
    validate: bool = False,
    derive_speaker_links: bool = False,
    reconcile_hosts: bool = False,
    canonicalize_entities: bool = True,
) -> CorpusGraph:
    """Return the cached cross-layer graph for *corpus_dir*, building it once.

    ``canonicalize_entities`` (default True — the production path) builds the
    cross-episode entity canonical map (#852) from the corpus and applies it so
    spelling variants (a first name and its variant spelling) collapse to one node. The map is
    derived deterministically from ``corpus_dir``, so it stays out of the cache key.
    Pass False for a faithful artifact union.

    ``reconcile_hosts`` (#1056) names recurring network-feed hosts across a show's
    episodes; the exploration/relational surfaces opt in.
    """
    # The corpus token is PART OF THE KEY. Without it this graph was built once per process and
    # never rebuilt — not after a corpus migration, not after a re-enrich, not after an ingest
    # (#2065 advisor S6) — and `clear_corpus_graph_cache` has no callers under `src/`, so nothing
    # was going to clear it either. Same token as every other corpus-derived cache so they
    # invalidate together; `reconcile_hosts` demotes hosts at SERVE time, so a stale graph here
    # disagrees with kg.json about who hosted with nothing to indicate why.
    from podcast_scraper import perf_cache

    _root = str(Path(corpus_dir).resolve())
    key = (
        _root,
        derive_speaker_links,
        reconcile_hosts,
        canonicalize_entities,
        perf_cache.corpus_mtime(_root),
    )
    with _corpus_graphs_lock:
        if key not in _corpus_graphs:
            # Drop stale generations so a long-lived process does not accumulate one graph per
            # ingest — these are large.
            for stale in [k for k in _corpus_graphs if k[0] == _root and k[4] != key[4]]:
                _corpus_graphs.pop(stale, None)
            identity_map: Optional[Dict[str, str]] = None
            people = None
            if canonicalize_entities:
                from ..identity.display import person_display

                identity_map = read_hooks.entity_id_map(corpus_dir)
                people = person_display(corpus_dir)
            _corpus_graphs[key] = CorpusGraph.build(
                corpus_dir,
                validate=validate,
                derive_speaker_links=derive_speaker_links,
                reconcile_hosts=reconcile_hosts,
                identity_map=identity_map,
                people=people,
            )
        return _corpus_graphs[key]


def clear_corpus_graph_cache() -> None:
    """Clear the process cache (tests / after corpus re-index)."""
    with _corpus_graphs_lock:
        _corpus_graphs.clear()
