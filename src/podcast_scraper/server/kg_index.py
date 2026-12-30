"""Inverted KG entity index for the consumer relational cards (perf remediation, follow-up).

``build_person_card`` / ``build_topic_card`` / ``resolve_entity`` each need "which episodes does
this entity appear in, and who/what co-occurs there". The straightforward implementation parsed
**every** episode ``*.kg.json`` on every request (``_iter_kg_entities`` over the whole catalog) —
O(corpus) JSON parsing per card, the last O(corpus) hot spot after the catalog cache landed.

This builds that projection **once per ingest** and caches it on the shared :mod:`perf_cache`
(corpus-mtime token, same as the catalog cache): a per-KG-episode entity list plus an inverted
``entity_id → episode indices`` map and a ``normalized-label → ref`` map for search. A card request
then reads only the episodes an entity is in — O(matches) not O(corpus) — with no KG file re-read.

The one full KG pass is paid by the first card request after an ingest (the same parse cost one card
paid before), then amortized to zero until the next ingest. Entities are shared read-only, the same
convention as :func:`catalog_cache.cached_catalog`.

One index per viewer class (RFC-138 §3): the admin's holds the shows in review, the public one does
not; both are keyed on the corpus token, which a publish moves (it bumps the corpus revision).

An entity is one entity whatever source names it (RFC-139 §1, ADR-185): the index reads every
registered type (``content_types.entity_types``), the catalog's through its rows (``episodes``,
``*_to_eps``) and every other through the type's ``entity_items`` hook (``other_items``), each under
the canonical id, and names none of them. Every episode reader sees the episodes alone, as before.
A spelling resolves by one order over every type the reader shows (:meth:`KgEntityIndex.resolve`).
"""

from __future__ import annotations

import functools
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Iterator, Literal, NamedTuple, Sequence, TypeVar

from podcast_scraper import perf_cache
from podcast_scraper.db import intents
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.identity.display import person_display, PersonDisplay
from podcast_scraper.server.catalog_cache import cached_catalog, CATALOG_TYPE, CATALOG_TYPES
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow
from podcast_scraper.server.kg_view import entities_from_kg
from podcast_scraper.server.schemas import AppEntity, AppEntityRef, AppTopic
from podcast_scraper.utils.path_validation import resolved_root

_INDEX_NS = "app_kg_entity_index"
_IDS_NS = "app_kg_entity_ids"
_EPISODE_LINKS_NS = "app_kg_episode_links"
_Kind = Literal["person", "topic", "organization"]


_PUNCT = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


@functools.lru_cache(maxsize=1 << 17)
def normalize_label(text: str) -> str:
    """Fold a label/query to a comparison key: punctuation→space, collapse, lower.

    "First Last." / "first-last" / "FIRST  LAST" all map to "first last",
    giving exact/near-exact matching (case / punctuation / spacing insensitive) without the
    false positives of fuzzy distance matching.

    Cached: one KG index build folds 350,379 labels, most of them repeats (row 1, 2026-12-26).
    """
    return _SPACES.sub(" ", _PUNCT.sub(" ", text)).strip().lower()


def iter_kg_entities(
    root: Path, rows: Sequence[CatalogEpisodeRow]
) -> Iterator[tuple[CatalogEpisodeRow, list[AppEntity], list[AppEntity], list[AppTopic]]]:
    """Yield ``(row, persons, orgs, topics)`` for each episode with a KG.

    Each episode's nodes are its ``item_nodes`` rows (one read for the corpus,
    :func:`served_kg_nodes`), given to :func:`entities_from_kg`; no file is read."""
    # ``rows`` decide who sees what: the caller's catalog for its viewer. The nodes are read for
    # every served item and looked up by these rows' ids.
    by_item = served_kg_nodes(viewer=Viewer.ADMIN)
    people = person_display(root)
    for row in rows:
        if not row.has_kg or row.item_id is None:
            continue
        artifact: Any = {"nodes": by_item.get(row.item_id, [])}
        persons, orgs, topics = entities_from_kg(artifact, people=people)
        yield row, persons, orgs, topics


def served_kg_nodes(*, viewer: Viewer) -> dict[int, list[dict[str, Any]]]:
    """Every KG item ``viewer`` may see: its entity nodes, of the catalog's content types, item id
    to nodes in file order (``intents.kg_item_nodes``), over the ``corpus_ro`` engine."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return intents.kg_item_nodes(conn, CATALOG_TYPES, viewer=viewer)


def served_entity_id_map(types: tuple[str, ...]) -> dict[str, str]:
    """Each joined entity of ``types`` (``entities.type``: ``org``, ``topic``), written id to its
    canonical's written id (``intents.entity_id_map``), over the ``corpus_ro`` engine."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return intents.entity_id_map(conn, types)


def served_shown_labels(types: tuple[str, ...]) -> dict[str, str]:
    """Each entity of ``types`` (``org``, ``topic``), written id to its shown label
    (``intents.shown_labels_by_type``), over the ``corpus_ro`` engine."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return intents.shown_labels_by_type(conn, types)


class EpisodeEntities(NamedTuple):
    """One KG episode's card-relevant entities (persons, topics, and orgs — #2031)."""

    row: CatalogEpisodeRow
    persons: list[AppEntity]
    topics: list[AppTopic]
    orgs: list[AppEntity]


class ItemEntities(NamedTuple):
    """One item outside the catalog (an article) and the entities it names, canonical, never its
    byline author or its own publisher: what a card counts beside its episodes (W1-a)."""

    content_type: str
    persons: list[AppEntity]
    topics: list[AppTopic]
    orgs: list[AppEntity]


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KgEntityIndex:
    """The corpus's KG entities, inverted for O(matches) card lookups.

    ``episodes`` is in catalog order; the ``*_to_eps`` maps hold indices into it in that same order,
    so a consumer iterating an entity's episodes sees them in the exact order the old full-catalog
    scan did (co-occurrence counts + first-seen label wins stay identical).
    """

    episodes: list[EpisodeEntities]
    person_to_eps: dict[str, list[int]]
    topic_to_eps: dict[str, list[int]]
    org_to_eps: dict[str, list[int]]
    person_ref_by_norm: dict[str, AppEntityRef]
    topic_ref_by_norm: dict[str, AppEntityRef]
    org_ref_by_norm: dict[str, AppEntityRef]
    # Written id to canonical id for topics and orgs: a lookup by a written
    # id finds its canonical's episodes, the id the episodes are indexed under.
    canonical_of: dict[str, str] = field(default_factory=dict)
    # Written id to the entity's shown label.
    shown_of: dict[str, str] = field(default_factory=dict)
    # Written id to canonical id for people (the identity build's ``entity_id_map``): the index
    # holds a joined person's episodes under the canonical only.
    person_canonical_of: dict[str, str] = field(default_factory=dict)
    # Canonical id to every id of its group, itself first: the ids an article may name it by.
    ids_of: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # The catalog's content type (``catalog_cache.CATALOG_TYPE``): the key of the episodes' counts.
    catalog_type: str = CATALOG_TYPE
    # Every registered type outside the catalog: content type to kind (``person``, ``topic``,
    # ``organization``) to canonical id to the ids of the items naming it, in the type's own order,
    # never as a byline author (RFC-139 §5).
    other_items: dict[str, dict[str, dict[str, list[str]]]] = field(default_factory=dict)
    # Every type alike: kind to spelling (``normalize_label``) to the canonical ids it names, each
    # with its items per content type (:meth:`resolve`); each entity's first ref by ``kind|id``, and
    # its first ref under each spelling by ``kind|spelling|id`` (the label that spelling's item
    # shows: a search for "jane" lists Jane Doe as "Jane Doe", not as another item's spelling),
    # held only where it differs from the ``kind|id`` one.
    spellings: dict[str, dict[str, dict[str, Counter[str]]]] = field(default_factory=dict)
    refs: dict[str, AppEntityRef] = field(default_factory=dict)
    # ``other_items`` merged over the types, per kind: what Player's reference integrity reads.
    person_to_arts: dict[str, list[str]] = field(default_factory=dict)
    topic_to_arts: dict[str, list[str]] = field(default_factory=dict)
    org_to_arts: dict[str, list[str]] = field(default_factory=dict)
    # Each of those items by id, with the entities it names.
    other_item_entities: dict[str, ItemEntities] = field(default_factory=dict)

    def canonical(self, entity_id: str) -> str:
        """``entity_id``'s canonical id, whatever kind it is (itself when not joined)."""
        return self.person_canonical_of.get(entity_id) or self.canonical_of.get(
            entity_id, entity_id
        )

    def group(self, entity_id: str) -> list[str]:
        """Every id of ``entity_id``'s canonical group, the canonical first."""
        cid = self.canonical(entity_id)
        return list(self.ids_of.get(cid, (cid,)))

    def canonicalize(self, items: list[_E]) -> list[_E]:
        """``items`` under their canonical ids and shown labels, as the index holds them."""
        return _by_canonical(items, self.canonical_of, self.shown_of)

    def _cid(self, kind: str, entity_id: str) -> str:
        if kind == "person":
            return self.canonical(entity_id)
        return self.canonical_of.get(entity_id, entity_id)

    def items(self, kind: str, entity_id: str, content_type: str) -> list[str]:
        """Ids of the items of ``content_type`` (outside the catalog) naming ``entity_id`` or any id
        of its group, never as a byline author."""
        by_kind = self.other_items.get(content_type, {}).get(kind, {})
        return list(by_kind.get(self._cid(kind, entity_id), ()))

    def counts(self, kind: str, entity_id: str) -> dict[str, int]:
        """``entity_id``'s items per content type, every registered type alike, a type with none
        left out (RFC-139 §1)."""
        cid = self._cid(kind, entity_id)
        eps = {"person": self.person_to_eps, "topic": self.topic_to_eps}.get(kind, self.org_to_eps)
        out = {self.catalog_type: len(eps.get(cid, ()))}
        for content_type, by_kind in sorted(self.other_items.items()):
            out[content_type] = len(by_kind.get(kind, {}).get(cid, ()))
        return {t: n for t, n in out.items() if n}

    def resolve(self, kind: str, norm: str, types: Collection[str]) -> AppEntityRef | None:
        """The entity of ``kind`` a spelling names among the items of ``types``: the one most of
        those items name under it, every item counting the same (RFC-139 §4, O1), the smaller id
        on a tie; ``None`` when no item of ``types`` uses the spelling."""
        best: tuple[int, str] | None = None
        for cid, by_type in self.spellings.get(kind, {}).get(norm, {}).items():
            n = sum(c for t, c in by_type.items() if t in types)
            if n and (best is None or (-n, cid) < (-best[0], best[1])):
                best = (n, cid)
        if best is None:
            return None
        return self.refs.get(f"{kind}|{norm}|{best[1]}") or self.refs.get(f"{kind}|{best[1]}")

    def person_articles(self, person_id: str) -> list[str]:
        """Ids of the items outside the catalog that name ``person_id`` (or any id of its group),
        not as author, every such type merged."""
        return list(self.person_to_arts.get(self.canonical(person_id), ()))

    def topic_articles(self, topic_id: str) -> list[str]:
        """As :meth:`person_articles`, for a topic."""
        return list(self.topic_to_arts.get(self.canonical_of.get(topic_id, topic_id), ()))

    def org_articles(self, org_id: str) -> list[str]:
        """As :meth:`person_articles`, for an organisation."""
        return list(self.org_to_arts.get(self.canonical_of.get(org_id, org_id), ()))

    def person_episodes(self, person_id: str) -> list[EpisodeEntities]:
        """Episodes ``person_id`` appears in, in catalog order (empty when unknown)."""
        return [self.episodes[i] for i in self.person_to_eps.get(person_id, ())]

    def topic_episodes(self, topic_id: str) -> list[EpisodeEntities]:
        """Episodes about ``topic_id``, in catalog order (empty when unknown)."""
        topic_id = self.canonical_of.get(topic_id, topic_id)
        return [self.episodes[i] for i in self.topic_to_eps.get(topic_id, ())]

    def org_episodes(self, org_id: str) -> list[EpisodeEntities]:
        """Episodes mentioning ``org_id``, in catalog order (empty when unknown) — #2031."""
        org_id = self.canonical_of.get(org_id, org_id)
        return [self.episodes[i] for i in self.org_to_eps.get(org_id, ())]


def _canonical_person_ids(root: Path) -> dict[str, str]:
    """``{variant_id: canonical_id}`` for people, or ``{}`` if the map cannot be built.

    #2056: the consumer cards showed a name and a one-letter misspelling of it as two people on *one
    show*, and a second name beside its spelling variant. The resolver already matches those pairs
    and ``same_show_required=True`` already permits them — the two ids share a show. Nothing was
    wrong with the matcher. It was simply never consulted on this surface: ``iter_kg_entities``
    reads ids straight out of each ``*.kg.json``, and only ``search/corpus_graph`` and
    ``insight_stage/cil_queries`` apply ``build_entity_id_map``.

    IT IS NOT FREE, and an earlier version of this docstring said it was ("costs nothing per
    request"). The map is a full corpus scan — 90 seconds over the 2,257-episode production
    snapshot — and ``perf_cache`` runs ``compute()`` outside its lock, so on a MISS every arriving
    request thread started its own. It goes through ``cached_entity_id_map`` now: one shared,
    single-flighted cache for all three surfaces that need it, warmed by ``app_cache_warm`` so the
    card path sees a hit rather than a 90-second build.

    Failure is non-fatal and returns ``{}``: an un-canonicalised index shows a duplicate, which is
    the status quo. Failing the whole index would take the cards down with it.
    """
    try:
        from .. import read_hooks

        return {k: v for k, v in read_hooks.entity_id_map(root).items() if k.startswith("person:")}
    except Exception:  # noqa: BLE001 — a duplicate person must not cost the reader their cards
        logger.warning("entity canonicalisation unavailable; cards may show variant duplicates")
        return {}


_E = TypeVar("_E", AppEntity, AppTopic)


def _canonical_topic_org_ids() -> dict[str, str]:
    """``{written id: canonical id}`` for topics and orgs, from the rows (``intents.
    entity_id_map``): the ledger map above covers people only, so a topic or an
    org written under a second id (22,475 ``item_nodes`` rows on the drill) was a second entity
    on every card. ``{}`` if the rows cannot be read, as for people."""
    try:
        return served_entity_id_map(("org", "topic"))
    except Exception:  # noqa: BLE001 — a duplicate topic must not cost the reader their cards
        logger.warning("topic and org canonicalisation unavailable; cards may show duplicates")
        return {}


def _shown_topic_org_labels() -> dict[str, str]:
    """``{written id: shown label}`` for topics and orgs (``intents.shown_labels_by_type``), so a
    card names the canonical by its one label, not the first-seen written name. ``{}`` if the
    rows cannot be read."""
    try:
        return served_shown_labels(("org", "topic"))
    except Exception:  # noqa: BLE001 — a written name must not cost the reader their cards
        logger.warning("topic and org labels unavailable; cards may show a written name")
        return {}


def _by_canonical(
    items: list[_E], canonical: dict[str, str], shown: dict[str, str] | None = None
) -> list[_E]:
    """``items`` under their canonical ids and shown labels, an entity once however many of its
    ids the episode names (two written ids of one topic in one episode are one topic on its
    card)."""
    seen: set[str] = set()
    out: list[_E] = []
    for item in items:
        cid = canonical.get(item.id, item.id)
        if cid in seen:
            continue
        seen.add(cid)
        update: dict[str, Any] = {} if cid == item.id else {"id": cid}
        label = (shown or {}).get(item.id)
        if label is not None:
            update["label" if isinstance(item, AppTopic) else "name"] = label
        out.append(item.model_copy(update=update) if update else item)
    return out


def _pooled(pool: dict[tuple[type, str], Any], items: list[_E]) -> list[_E]:
    """``items`` with each one replaced by the first equal entity the index already holds.

    A person, org or topic recurs across episodes as equal objects: on the prod-shaped corpus 17554
    person, 19122 org and 31036 topic objects were 10784, 8583 and 27025 distinct (2026-11-08). The
    index is shared read-only (cards ``model_copy`` before changing one), so equal entities can be
    one object.
    """
    return [pool.setdefault((type(m), _fields(m)), m) for m in items]


def _fields(m: Any) -> Any:
    """An entity's field values, the pool's key: what its ``repr`` shows, without building the
    repr (1.2 million pydantic repr calls in one index build, row 1, 2026-12-26)."""
    try:
        values = tuple(m.__dict__.values())
        hash(values)
        return values
    except TypeError:
        return repr(m)


def _canonical_entities(
    persons: list[AppEntity],
    orgs: list[AppEntity],
    topics: list[AppTopic],
    *,
    canonical: dict[str, str],
    others: dict[str, str],
    shown_of: dict[str, str],
    people: Any,
) -> tuple[list[AppEntity], list[AppEntity], list[AppTopic]]:
    """One item's persons, orgs and topics under their canonical ids and shown labels, each once
    however many of its ids the item names."""
    if canonical or len(people):
        # Rewrite to the canonical id BEFORE the node lands in the projection, and dedupe
        # within the episode: two variant spellings in one episode would otherwise become the
        # same id twice, listing the person on their own card as two co-appearances.
        seen: set[str] = set()
        rewritten = []
        for p in persons:
            cid = canonical.get(p.id, p.id)
            if cid in seen:
                continue
            seen.add(cid)
            shown = people.shown(cid, p.name) or p.name
            if cid == p.id and shown == p.name:
                rewritten.append(p)
            else:
                rewritten.append(p.model_copy(update={"id": cid, "name": shown}))
        persons = rewritten
    if others or shown_of:
        topics = _by_canonical(topics, others, shown_of)
        orgs = _by_canonical(orgs, others, shown_of)
    return persons, orgs, topics


def _other_items(
    root: Path, viewer: Viewer, people: Any
) -> Iterator[tuple[str, str, list[AppEntity], list[AppEntity], list[AppTopic]]]:
    """``(content type, item id, persons, orgs, topics)`` of each item ``viewer`` may see of every
    registered type the catalog does not hold, through the type's ``entity_items`` hook, read as an
    episode's KG is (:func:`entities_from_kg`: the same filters, labels and spellings). A byline
    author is left out: who wrote an item is not who it names (RFC-139 §5); the hook leaves out
    what its type says (news: an article's own publisher)."""
    from podcast_scraper.content_types import entity_types, registry

    types = registry()[0]
    for name in sorted(entity_types() - CATALOG_TYPES):
        hook = types[name].entity_items
        if hook is None:
            continue
        for item_id, artifact in hook(root, viewer):
            persons, orgs, topics = entities_from_kg(artifact, people=people)
            yield name, item_id, [p for p in persons if p.role != "author"], orgs, topics


def _spell(
    spellings: dict[str, dict[str, dict[str, Counter[str]]]],
    refs: dict[str, AppEntityRef],
    content_type: str,
    persons: list[AppEntity],
    orgs: list[AppEntity],
    topics: list[AppTopic],
    written_topics: list[AppTopic],
    others: dict[str, str],
) -> None:
    """Count one item of ``content_type`` once under each spelling it uses for each entity it
    names (a topic's written spelling too, which is how that item's reader knows it), and keep each
    entity's first ref, overall and under each spelling: what :meth:`KgEntityIndex.resolve`
    reads."""
    seen: set[tuple[str, str, str]] = set()

    def note(kind: _Kind, cid: str, label: str, spelling: str) -> None:
        norm = normalize_label(spelling)
        if not norm or (kind, norm, cid) in seen:
            return
        seen.add((kind, norm, cid))
        cell = spellings.setdefault(kind, {}).setdefault(norm, {})
        counts = cell.get(cid)
        first = counts is None
        if counts is None:
            # Not setdefault(cid, Counter()): that built a Counter on every note, 149,688 in one
            # build where only a new cell needs one (rhx, 2026-12-28).
            counts = cell[cid] = Counter()
        counts[content_type] += 1
        own = refs.get(f"{kind}|{cid}")
        if own is None:
            own = refs[f"{kind}|{cid}"] = AppEntityRef(id=cid, kind=kind, label=label)
        # Under a spelling only where it differs: resolve falls back to the entity's own ref, and
        # 97,592 of 97,697 were that ref (rhx, 2026-12-28), 12.8 of each index's 258 MiB.
        if first and own.label != label:
            refs[f"{kind}|{norm}|{cid}"] = AppEntityRef(id=cid, kind=kind, label=label)

    for p in persons:
        note("person", p.id, p.name, p.name)
    for o in orgs:
        note("organization", o.id, o.name, o.name)
    shown = {t.id: t for t in topics}
    for t in topics:
        note("topic", t.id, t.label, t.label)
    for w in written_topics:
        t = shown[others.get(w.id, w.id)]
        note("topic", t.id, t.label, w.label)


def build_kg_index(root: Path, *, viewer: Viewer) -> KgEntityIndex:
    """One full pass over the corpus KGs → the inverted index (called once per ingest via cache).

    A joined person carries their group's one spelling from the ledger, not the
    first-seen variant's, so the person card, its related people and the entity refs agree.
    """
    canonical = _canonical_person_ids(root)
    others = _canonical_topic_org_ids()
    shown_of = _shown_topic_org_labels()
    people = person_display(root)
    episodes: list[EpisodeEntities] = []
    person_to_eps: dict[str, list[int]] = defaultdict(list)
    topic_to_eps: dict[str, list[int]] = defaultdict(list)
    org_to_eps: dict[str, list[int]] = defaultdict(list)
    spellings: dict[str, dict[str, dict[str, Counter[str]]]] = {}
    refs: dict[str, AppEntityRef] = {}
    person_ref_by_norm: dict[str, AppEntityRef] = {}
    topic_ref_by_norm: dict[str, AppEntityRef] = {}
    org_ref_by_norm: dict[str, AppEntityRef] = {}
    pool: dict[tuple[type, str], Any] = {}

    for row, persons, orgs, topics in iter_kg_entities(root, cached_catalog(root, viewer=viewer)):
        i = len(episodes)
        written_topics = topics
        persons, orgs, topics = _canonical_entities(
            persons,
            orgs,
            topics,
            canonical=canonical,
            others=others,
            shown_of=shown_of,
            people=people,
        )
        persons, topics, orgs = _pooled(pool, persons), _pooled(pool, topics), _pooled(pool, orgs)
        episodes.append(EpisodeEntities(row=row, persons=persons, topics=topics, orgs=orgs))
        for p in persons:
            person_to_eps[p.id].append(i)
            # Both spellings are registered so a search for EITHER finds the surviving person —
            # the variant label is how the reader knows them, even once its id is gone.
            person_ref_by_norm.setdefault(
                normalize_label(p.name), AppEntityRef(id=p.id, kind="person", label=p.name)
            )
        for t in topics:
            topic_to_eps[t.id].append(i)
            topic_ref_by_norm.setdefault(
                normalize_label(t.label), AppEntityRef(id=t.id, kind="topic", label=t.label)
            )
        if written_topics is not topics:
            # A merged topic shows one label, but each item's own spelling still finds it: the
            # spelling is how that episode's reader knows it.
            shown_topic = {t.id: t for t in topics}
            for w in written_topics:
                t = shown_topic[others.get(w.id, w.id)]
                topic_ref_by_norm.setdefault(
                    normalize_label(w.label), AppEntityRef(id=t.id, kind="topic", label=t.label)
                )
        for o in orgs:
            org_to_eps[o.id].append(i)
            org_ref_by_norm.setdefault(
                normalize_label(o.name), AppEntityRef(id=o.id, kind="organization", label=o.name)
            )
        _spell(spellings, refs, CATALOG_TYPE, persons, orgs, topics, written_topics, others)

    other_items: dict[str, dict[str, dict[str, list[str]]]] = {}
    other_item_entities: dict[str, ItemEntities] = {}
    for content_type, item_id, persons, orgs, topics in _other_items(root, viewer, people):
        written_topics = topics
        persons, orgs, topics = _canonical_entities(
            persons,
            orgs,
            topics,
            canonical=canonical,
            others=others,
            shown_of=shown_of,
            people=people,
        )
        persons, topics, orgs = _pooled(pool, persons), _pooled(pool, topics), _pooled(pool, orgs)
        other_item_entities[item_id] = ItemEntities(content_type, persons, topics, orgs)
        by_kind = other_items.setdefault(content_type, {})
        for kind, entities in (("person", persons), ("topic", topics), ("organization", orgs)):
            for e in entities:
                by_kind.setdefault(kind, {}).setdefault(e.id, []).append(item_id)
        _spell(spellings, refs, content_type, persons, orgs, topics, written_topics, others)

    def merged(kind: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for content_type in sorted(other_items):
            for cid, ids in other_items[content_type].get(kind, {}).items():
                out.setdefault(cid, []).extend(ids)
        return out

    return KgEntityIndex(
        episodes=episodes,
        person_to_eps=dict(person_to_eps),
        topic_to_eps=dict(topic_to_eps),
        org_to_eps=dict(org_to_eps),
        person_ref_by_norm=person_ref_by_norm,
        topic_ref_by_norm=topic_ref_by_norm,
        org_ref_by_norm=org_ref_by_norm,
        canonical_of=others,
        shown_of=shown_of,
        person_canonical_of=canonical,
        ids_of=_groups({**others, **canonical}),
        other_items=other_items,
        spellings={k: {n: dict(c) for n, c in v.items()} for k, v in spellings.items()},
        refs=refs,
        person_to_arts=merged("person"),
        topic_to_arts=merged("topic"),
        org_to_arts=merged("organization"),
        other_item_entities=other_item_entities,
    )


class KgEntityIds(NamedTuple):
    """The ids :class:`KgEntityIndex` holds an entity of each kind under, episodes and other
    items alike: the keys of its ``*_to_eps`` and ``*_to_arts`` maps."""

    topics: frozenset[str]
    persons: frozenset[str]
    organizations: frozenset[str]


def _build_entity_ids(root: Path, *, viewer: Viewer) -> KgEntityIds:
    """:func:`build_kg_index`'s entities, each item through the same reads and
    :func:`_canonical_entities`, with only their ids kept."""
    canonical = _canonical_person_ids(root)
    others = _canonical_topic_org_ids()
    shown_of = _shown_topic_org_labels()
    people = person_display(root)
    topics: set[str] = set()
    persons: set[str] = set()
    orgs: set[str] = set()

    def keep(
        item_persons: list[AppEntity], item_orgs: list[AppEntity], item_topics: list[AppTopic]
    ) -> None:
        item_persons, item_orgs, item_topics = _canonical_entities(
            item_persons,
            item_orgs,
            item_topics,
            canonical=canonical,
            others=others,
            shown_of=shown_of,
            people=people,
        )
        persons.update(p.id for p in item_persons)
        orgs.update(o.id for o in item_orgs)
        topics.update(t.id for t in item_topics)

    for _row, item_persons, item_orgs, item_topics in iter_kg_entities(
        root, cached_catalog(root, viewer=viewer)
    ):
        keep(item_persons, item_orgs, item_topics)
    for _type, _item_id, item_persons, item_orgs, item_topics in _other_items(root, viewer, people):
        keep(item_persons, item_orgs, item_topics)
    return KgEntityIds(frozenset(topics), frozenset(persons), frozenset(orgs))


def kg_entity_ids(root: Path, *, viewer: Viewer) -> KgEntityIds:
    """The entity ids of what ``viewer`` may see, as :func:`get_kg_index` would hold them, cached
    on the index's own key and token, without building or keeping the index: a caller that only
    asks whether an id exists (the board summarizer's reference pass) held the 315 MiB index for
    three sets of about 97,000 ids on the rehearsal clone (2026-12-23)."""
    ids: KgEntityIds = perf_cache.get_or_compute(
        _IDS_NS,
        f"{resolved_root(root)}|{viewer.value}",
        perf_cache.corpus_mtime(root),
        lambda: _build_entity_ids(root, viewer=viewer),
        stale_ok=True,
    )
    return ids


class KgEpisodeLinks(NamedTuple):
    """The KG episodes' topics and people as :class:`KgEntityIndex` holds them, and nothing else
    of it."""

    # The KG episodes' catalog rows, in the index's order: ``topic_to_eps`` indexes into these.
    rows: list[CatalogEpisodeRow]
    # Canonical topic id to the indices of its episodes, as ``KgEntityIndex.topic_to_eps``.
    topic_to_eps: dict[str, list[int]]
    # Written topic id to canonical id, as ``KgEntityIndex.canonical_of``.
    canonical_of: dict[str, str]
    # Each episode's people, as ``(id, role)`` of its ``EpisodeEntities.persons``, in order.
    persons: list[tuple[tuple[str, str | None], ...]]


def _build_episode_links(root: Path, *, viewer: Viewer) -> KgEpisodeLinks:
    """:func:`build_kg_index`'s episodes, their topics and their people, each item through the same
    reads and :func:`_canonical_entities`, with no organization, spelling, ref or item of another
    type kept or read."""
    canonical = _canonical_person_ids(root)
    others = _canonical_topic_org_ids()
    shown_of = _shown_topic_org_labels()
    people = person_display(root)
    rows: list[CatalogEpisodeRow] = []
    persons_of: list[tuple[tuple[str, str | None], ...]] = []
    topic_to_eps: dict[str, list[int]] = defaultdict(list)
    for row, persons, _orgs, topics in iter_kg_entities(root, cached_catalog(root, viewer=viewer)):
        i = len(rows)
        persons, _no_orgs, topics = _canonical_entities(
            persons,
            [],
            topics,
            canonical=canonical,
            others=others,
            shown_of=shown_of,
            people=people,
        )
        rows.append(row)
        persons_of.append(tuple((p.id, p.role) for p in persons))
        for t in topics:
            topic_to_eps[t.id].append(i)
    return KgEpisodeLinks(
        rows=rows, topic_to_eps=dict(topic_to_eps), canonical_of=others, persons=persons_of
    )


def kg_episode_links(root: Path, *, viewer: Viewer) -> KgEpisodeLinks:
    """The KG episodes' topics and people of what ``viewer`` may see, as :func:`get_kg_index` would
    hold them, cached on the index's own key and token, without building or keeping the index:
    the trend reads only these (its topic events and people's roles), and the public index was
    10.3 of a 20.1 s cold ``/api/corpus/trending`` on the prod-shaped copy (2026-12-30)."""
    found: KgEpisodeLinks = perf_cache.get_or_compute(
        _EPISODE_LINKS_NS,
        f"{resolved_root(root)}|{viewer.value}",
        perf_cache.corpus_mtime(root),
        lambda: _build_episode_links(root, viewer=viewer),
        stale_ok=True,
    )
    return found


def _person_map_owned() -> bool:
    """Whether people have a canonical map at all (:func:`_canonical_person_ids`' source): without
    an identity stage every person is its own canonical."""
    from .. import read_hooks

    return read_hooks.entity_id_map_owned()


class _Named(NamedTuple):
    """One item naming an asked id's group, read as the index reads that item: its entities among
    the group's nodes, each under the id the index holds it by (``canonical``)."""

    content_type: str
    row: CatalogEpisodeRow | None
    persons: list[AppEntity]
    orgs: list[AppEntity]
    topics: list[AppTopic]


def _keyed_canonical(conn: Any, ids: Sequence[str]) -> dict[str, str]:
    """The asked ids' canonical ids where the index would join them (:func:`build_kg_index`'s
    ``others`` for topics and orgs, ``canonical`` for people when they have a map). One
    statement."""
    joined = intents.entity_id_map_of(conn, ids, ("person", "org", "topic"))
    owned = _person_map_owned()
    return {k: v for k, v in joined.items() if owned or not k.startswith("person:")}


def _named(
    conn: Any, ids: Sequence[str], *, viewer: Viewer, episodes_only: bool
) -> tuple[dict[str, str], dict[str, list[_Named]]]:
    """The asked ids' canonical map, and for each asked id the items ``viewer`` may see that name
    its group: each catalog episode with a KG (:func:`iter_kg_entities`) and, unless
    ``episodes_only``, each item of a type with an ``entity_items`` hook (:func:`_other_items`),
    read through the same :func:`entities_from_kg` and :func:`_canonical_entities` over the
    group's nodes only. What a node is joined into is its group's canonical, the asked id's, so a
    whole-corpus map is never read. Four statements at most, three for ``episodes_only``."""
    from podcast_scraper.content_types import entity_types, registry
    from podcast_scraper.server.catalog_rows import catalog_row

    keys = list(dict.fromkeys(ids))
    if not keys:
        return {}, {}
    canonical_of = _keyed_canonical(conn, keys)
    registered = registry()[0]
    hooked = {n for n in entity_types() - CATALOG_TYPES if registered[n].entity_items}
    readers = {n: registered[n].entity_items_naming for n in hooked}
    unkeyed = sorted(n for n, reader in readers.items() if reader is None)
    if not episodes_only and unkeyed:
        raise NotImplementedError(f"no keyed entity reader (entity_items_naming) for {unkeyed}")
    types = set(CATALOG_TYPES) | (set() if episodes_only else hooked)
    nodes = intents.kg_nodes_naming(
        conn, keys, content_types=types, kg_required=CATALOG_TYPES, viewer=viewer
    )
    rows = {
        r.item_id: r
        for item in intents.catalog_items_naming(conn, keys, CATALOG_TYPES, viewer=viewer)
        if (r := catalog_row(item)) is not None
    }
    others_nodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for key, items in nodes.items():
        for item in items.values():
            if item["content_type"] in hooked and not episodes_only:
                others_nodes.setdefault(item["content_type"], {}).setdefault(
                    item["natural_id"], []
                ).extend(
                    {
                        "id": n["id"],
                        "type": n["type"],
                        "label": n["properties"].get("label")
                        or n["properties"].get("name")
                        or n["id"],
                        **({"role": "author"} if n["author"] else {}),
                    }
                    for n in item["nodes"]
                )
    artifacts: dict[tuple[str, str], dict[str, Any]] = {}
    for content_type, nodes_of in others_nodes.items():
        reader = readers[content_type]
        if reader is None:
            continue
        for natural_id, artifact in reader(conn, keys, nodes_of, viewer):
            artifacts[(content_type, natural_id)] = artifact
    # Ids only: a name is never read, so no display is (both reads return ids and catalog rows).
    people = PersonDisplay({})
    owned = _person_map_owned()
    out: dict[str, list[_Named]] = {}
    for key, items in nodes.items():
        # Every node of the group is joined into the asked id's canonical, as the whole map
        # joins it; a person only when people have a map, else each is its own.
        target = canonical_of.get(key, key)
        joins = {
            n["id"]: target
            for item in items.values()
            for n in item["nodes"]
            if owned or n["type"] != "Person"
        }
        for item_id, item in items.items():
            content_type = item["content_type"]
            row: CatalogEpisodeRow | None
            if content_type in CATALOG_TYPES:
                row = rows.get(item_id)
                if row is None:
                    continue
                own = {
                    "nodes": [{k: v for k, v in n.items() if k != "author"} for n in item["nodes"]]
                }
                persons, orgs, topics = entities_from_kg(own, people=people)
            else:
                other = artifacts.get((content_type, item["natural_id"]))
                if other is None:
                    continue
                row = None
                persons, orgs, topics = entities_from_kg(other, people=people)
                persons = [p for p in persons if p.role != "author"]
            persons, orgs, topics = _canonical_entities(
                persons,
                orgs,
                topics,
                canonical={k: v for k, v in joins.items() if k.startswith("person:")},
                others={k: v for k, v in joins.items() if not k.startswith("person:")},
                shown_of={},
                people=people,
            )
            out.setdefault(key, []).append(_Named(content_type, row, persons, orgs, topics))
    return canonical_of, out


def kg_entity_ids_among(
    conn: Any,
    *,
    topics: Collection[str],
    persons: Collection[str],
    organizations: Collection[str],
    viewer: Viewer,
) -> KgEntityIds:
    """The asked ids :func:`kg_entity_ids` holds, per kind, without reading the corpus: for each,
    ``set(asked) & kg_entity_ids(root, viewer=viewer).<kind>`` (the board summarizer's reference
    pass, prod #46). An asked id is held when it is its group's canonical and an item ``viewer``
    may see names the group under that kind and keeps it through the index's filters. Served from
    rows only. Four statements at most whatever is asked, up to :data:`intents.MAX_KEYS` ids in
    all (a ``ValueError`` above)."""
    asked = {"topics": list(topics), "persons": list(persons), "organizations": list(organizations)}
    every = [i for ids in asked.values() for i in ids]
    _, named = _named(conn, every, viewer=viewer, episodes_only=False)
    found: dict[str, set[str]] = {kind: set() for kind in asked}
    for kind, ids in asked.items():
        for key in ids:
            # A variant's nodes are held under its canonical, so only a canonical is ever found.
            for item in named.get(key, ()):
                held = {"topics": item.topics, "persons": item.persons, "organizations": item.orgs}[
                    kind
                ]
                if any(e.id == key for e in held):
                    found[kind].add(key)
                    break
    return KgEntityIds(
        topics=frozenset(found["topics"]),
        persons=frozenset(found["persons"]),
        organizations=frozenset(found["organizations"]),
    )


def kg_episodes_of_entities(
    conn: Any, *, topics: Collection[str], persons: Collection[str], viewer: Viewer
) -> dict[str, list[CatalogEpisodeRow]]:
    """For each asked id, the catalog rows of the episodes :func:`get_kg_index` lists for it, in
    catalog order, without reading the corpus: ``[e.row for e in index.topic_episodes(t)]`` and
    ``[e.row for e in index.person_episodes(p)]`` (the digest scheduler's followed interests, prod
    #46). A topic is looked up by its canonical, as ``topic_episodes`` does; a person by the id
    asked, as ``person_episodes`` does. Episodes only, never another type's items. Every asked id
    is a key, with ``[]`` when nothing lists it. Served from rows only. Three statements at most
    whatever is asked, up to :data:`intents.MAX_KEYS` ids in all (a ``ValueError`` above)."""
    keys = list(dict.fromkeys([*topics, *persons]))
    if not keys:
        return {}
    canonical_of, named = _named(conn, keys, viewer=viewer, episodes_only=True)
    out: dict[str, list[CatalogEpisodeRow]] = {}
    for key in keys:
        is_topic = key in set(topics)
        wanted = canonical_of.get(key, key) if is_topic else key
        found = {}
        for item in named.get(key, ()):
            held = item.topics if is_topic else item.persons
            if item.row is not None and any(e.id == wanted for e in held):
                found[item.row.item_id] = item.row
        out[key] = sorted(found.values(), key=lambda r: r.sort_key())
    return out


def _groups(canonical_of: dict[str, str]) -> dict[str, tuple[str, ...]]:
    """Each canonical id with its written ids, the canonical first; only joined ones."""
    groups: dict[str, list[str]] = defaultdict(list)
    for written, cid in canonical_of.items():
        if written != cid:
            groups[cid].append(written)
    return {cid: (cid, *sorted(ids)) for cid, ids in groups.items()}


def get_kg_index(root: Path, *, viewer: Viewer) -> KgEntityIndex:
    """The KG entity index of what ``viewer`` may see, cached by corpus mtime (built once per
    ingest or publish) and viewer class; shared read-only."""
    index: KgEntityIndex = perf_cache.get_or_compute(
        _INDEX_NS,
        f"{resolved_root(root)}|{viewer.value}",
        perf_cache.corpus_mtime(root),
        lambda: build_kg_index(root, viewer=viewer),
        stale_ok=True,
    )
    return index
