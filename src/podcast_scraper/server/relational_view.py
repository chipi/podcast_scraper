"""Consumer relational projections — person/topic cards from KG co-occurrence.

Read-only aggregation over each episode's ``*.kg.json`` (the same view the entities endpoint
uses via :func:`entities_from_kg`). *KG-grounded*: an entity *appears in* — and a topic *is
about* — an episode iff that episode's KG asserts the node; relatedness is co-occurrence within
those episodes. No ``CorpusGraph`` build, no LLM, no operator-route coupling.

One corpus scan per request (consistent with the existing ``/related`` and ``/search`` consumer
endpoints). The scan is the cost; cache later if the corpus grows large enough to matter.
"""

from __future__ import annotations

import re
import threading
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.content_types import content_type, shown_types
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.groupings_served import (
    episode_storyline,
    storyline_anchors,
    storyline_lifecycle,
    storyline_map_by_topic,
    storyline_member_lift,
    storyline_siblings_by_topic,
    theme_map_by_topic,
    theme_siblings_by_topic,
    top_storylines_by_member_count,
    top_themes_by_member_count,
)
from podcast_scraper.server.app_umbrellas import umbrella_tokens
from podcast_scraper.server.audience_filter import audience_for
from podcast_scraper.server.catalog_cache import cached_catalog, CATALOG_TYPE
from podcast_scraper.server.content_source import row_to_summary
from podcast_scraper.server.corpus_access import load_json_artifact
from podcast_scraper.server.corpus_catalog import (
    CatalogEpisodeRow,
)
from podcast_scraper.server.kg_index import (
    get_kg_index,
    ItemEntities,
    iter_kg_entities,
    normalize_label,
)
from podcast_scraper.server.schemas import (
    AppClusterCard,
    AppClusterCardWithNews,
    AppClusterMember,
    AppClusterPair,
    AppEntity,
    AppEntityRef,
    AppEpisodeSummary,
    AppInterestHit,
    AppOrgCard,
    AppOrgCardWithNews,
    AppOrgWeb,
    AppPersonCard,
    AppPersonCardWithNews,
    AppPersonShow,
    AppPersonWeb,
    AppTopic,
    AppTopicCard,
    AppTopicCardWithNews,
    AppTopicPerspective,
    AppTopicPerspectivesResponse,
    NewsItem,
)
from podcast_scraper.server.slugs import slug_for_row
from podcast_scraper.utils.path_validation import resolved_root

_DEFAULT_TOP_K = 12

# The relational cards are read as the viewer sees them (RFC-138 W5 with P12, database
# 2026-12-12): an admin's include a show in review's own people, organisations and topics, a
# listener's never do. The entry points that are not cards (the resolver, the interest search,
# a person's episode slugs, a grouping's counts) stay the public view.

# topic_id -> {cluster_id, cluster_label, cluster_size}; from the corpus's topic-cluster file.
ClusterMap = dict[str, dict[str, object]]


def _photo_route(person_id: str) -> str:
    """The auth-gated served-photo route for a person, percent-encoding the id so the ``:`` in a
    GI person id (``person:jane-doe``) stays one path segment instead of splitting the path."""
    return f"/api/app/persons/{urllib.parse.quote(person_id, safe='')}/photo"


def _person_web_payload(root: Path) -> dict[str, Any] | None:
    """The person_web payload ``{provider, persons:[…]}``, unwrapping the enrichment ENVELOPE.

    The executor writes every enrichment artifact as an envelope
    (``{derived, status, data:{provider, persons}, …}``), so the payload the card reads lives under
    ``data`` — the same convention every other enrichment reader uses. Reading
    the top level instead found nothing on a real corpus (only the hand-written flat test
    fixtures matched), so bios/photos never surfaced. Tolerates an already-flat dict too.
    Uncached: the corpus-mtime token keys on corpus_run_summary.json, which an enrichment run
    does not bump, so a cached miss would hide freshly-enriched rows until the next ingest;
    person_web.json is small, read it live."""
    doc = load_json_artifact(root, "enrichments/person_web.json")
    if not isinstance(doc, dict):
        return None
    inner = doc.get("data")
    return inner if isinstance(inner, dict) else doc


def hosted_photo_urls(root: Path) -> dict[str, str]:
    """``{person_id: served photo route}`` for every person the web enricher HOSTS a photo for.

    Read once, reused by every people-listing surface (person card, key voices, topic Top voices)
    so a small circular avatar hydrates consistently wherever a name appears. We expose only the
    served (our-domain) route, never the raw external URL — that would leak the viewer's IP to the
    source. Best-effort: an absent/malformed artifact → ``{}``."""
    return dict(
        perf_cache.get_or_compute(
            _PHOTO_NS, resolved_root(root), _photo_token(root), lambda: _hosted_photos(root)
        )
    )


_PHOTO_NS = "hosted_photo_urls"


def _photo_token(root: Path) -> float:
    """What the photo map reads: the person_web envelope and the identity ledger the borrows come
    from, both rows: the catalog token (``corpus_mtime``)."""
    return perf_cache.corpus_mtime(root)


def _hosted_photos(root: Path) -> dict[str, str]:
    doc = _person_web_payload(root)
    if doc is None:
        return {}
    out: dict[str, str] = {}
    rows = doc.get("persons") or []
    for row in rows:
        if not isinstance(row, dict) or not row.get("image_hosted"):
            continue
        pid = row.get("person_id")
        if isinstance(pid, str) and pid:
            out[pid] = _photo_route(pid)
    # A joined person's other ids show the photo hosted under the id that has it (s6f).
    for pid, source in read_hooks.group_borrows(root, rows)[1].items():
        out.setdefault(pid, _photo_route(source))
    return out


def with_photos(people: list[AppEntity], photos: dict[str, str]) -> list[AppEntity]:
    """Hydrate ``image_url`` on each person that has a hosted photo (leaves the data available to
    every people-list surface; whether the UI renders the avatar is a per-surface choice)."""
    if not photos:
        return people
    return [
        p.model_copy(update={"image_url": photos[p.id]}) if p.id in photos else p for p in people
    ]


def _person_web(root: Path, person_id: str) -> AppPersonWeb | None:
    """The person's external bio + attribution from ``enrichments/person_web.json``, if present.

    Read-time projection: absent artifact / no matching row / missing bio → None (the card stays
    lean, exactly as before the enricher ran). Best-effort — a malformed artifact never breaks the
    card."""
    doc = _person_web_payload(root)
    if doc is None:
        return None
    source = str(doc.get("provider") or "")
    rows = doc.get("persons") or []
    own = next((r for r in rows if isinstance(r, dict) and r.get("person_id") == person_id), None)
    own_bio = (own or {}).get("bio")
    if not isinstance(own_bio, str) or not own_bio.strip():
        # No bio of its own: another id of the person's group, under the group's spelling (s6f).
        borrowed = read_hooks.group_borrows(root, rows)[0].get(person_id)
        if borrowed is not None:
            person_id = borrowed
    for row in rows:
        if not isinstance(row, dict) or row.get("person_id") != person_id:
            continue
        bio = row.get("bio")
        if not isinstance(bio, str) or not bio.strip():
            return None
        # Only expose a photo we HOST (served from our domain) — never the raw external URL, which
        # would leak the viewer's IP to the source. image_hosted is set by the enricher image step.
        hosted = bool(row.get("image_hosted"))
        image_url = _photo_route(person_id) if hosted else None
        return AppPersonWeb(
            bio=bio.strip(),
            description=(
                row.get("description") if isinstance(row.get("description"), str) else None
            ),
            source=str(row.get("source") or source or "web"),
            source_url=row.get("source_url") if isinstance(row.get("source_url"), str) else None,
            image_url=image_url,
            license=row.get("license") if isinstance(row.get("license"), str) else None,
            image_license=(
                row.get("image_license") if isinstance(row.get("image_license"), str) else None
            ),
            image_artist=(
                row.get("image_artist") if isinstance(row.get("image_artist"), str) else None
            ),
        )
    return None


# (row, persons, topics) for the episodes a card actually aggregates over.
_MatchedEpisodes = list[tuple[CatalogEpisodeRow, list[AppEntity], list[AppTopic]]]


def _person_episodes(
    root: Path, person_id: str, rows: Sequence[CatalogEpisodeRow] | None, *, viewer: Viewer
) -> _MatchedEpisodes:
    """Episodes where ``person_id`` appears, in catalog order.

    Default (route) path: O(matches) via the corpus-mtime-cached inverted KG index — no KG re-parse.
    ``rows`` override (tests): an uncached scan of that subset, preserving the pre-index behaviour.
    """
    if rows is None:
        return [
            (e.row, e.persons, e.topics)
            for e in get_kg_index(root, viewer=viewer).person_episodes(person_id)
        ]
    return [
        (row, persons, topics)
        for row, persons, _orgs, topics in iter_kg_entities(root, rows)
        if any(p.id == person_id for p in persons)
    ]


def _canonical_entity_id(root: Path, entity_id: str, *, viewer: Viewer) -> str:
    """A topic's or org's canonical id (the id the KG index holds its episodes under), or the id
    itself where it is its own canonical."""
    return get_kg_index(root, viewer=viewer).canonical_of.get(entity_id, entity_id)


def _topic_episodes(
    root: Path, topic_id: str, rows: Sequence[CatalogEpisodeRow] | None, *, viewer: Viewer
) -> _MatchedEpisodes:
    """Episodes about ``topic_id``, in catalog order (index fast-path, or a ``rows`` scan)."""
    index = get_kg_index(root, viewer=viewer)
    if rows is None:
        return [(e.row, e.persons, e.topics) for e in index.topic_episodes(topic_id)]
    # The same canonical ids the index holds, so a written id and its canonical agree here too.
    wanted = index.canonical_of.get(topic_id, topic_id)
    found = []
    for row, persons, _orgs, topics in iter_kg_entities(root, rows):
        topics = index.canonicalize(topics)
        if any(t.id == wanted for t in topics):
            found.append((row, persons, topics))
    return found


def _org_episodes(
    root: Path, org_id: str, rows: Sequence[CatalogEpisodeRow] | None, *, viewer: Viewer
) -> list[tuple[CatalogEpisodeRow, list[AppEntity], list[AppEntity], list[AppTopic]]]:
    """Episodes mentioning ``org_id`` — ``(row, persons, orgs, topics)`` — in catalog order (#2031).

    Unlike the person/topic helpers, this carries ORGS through too, because the org card's
    co-occurrence lists both the people and the other orgs mentioned alongside it.
    """
    index = get_kg_index(root, viewer=viewer)
    if rows is None:
        return [(e.row, e.persons, e.orgs, e.topics) for e in index.org_episodes(org_id)]
    wanted = index.canonical_of.get(org_id, org_id)
    found = []
    for row, persons, orgs, topics in iter_kg_entities(root, rows):
        orgs = index.canonicalize(orgs)
        if any(o.id == wanted for o in orgs):
            found.append((row, persons, orgs, index.canonicalize(topics)))
    return found


# How many storylines the entity resolver indexes. The artifact is small (a corpus has tens of
# themes, not thousands) and this is a NAME lookup, so the cap only guards against a pathological
# artifact rather than shaping results.
_STORYLINE_INDEX_CAP = 500


def resolve_entity(
    root: Path,
    query: str,
    *,
    rows: Sequence[CatalogEpisodeRow] | None = None,
    news: bool = False,
    viewer: Viewer = Viewer.PUBLIC,
) -> AppEntityRef | None:
    """Resolve an exact/near-exact person/topic/org/storyline match for ``query``, else ``None``.

    Precedence person > topic > org > storyline on a tie (all four have cards). Default path is an
    O(1) lookup in the cached KG index; a ``rows`` override scans that subset.

    A spelling names the entity most of the items using it name, every registered type alike
    (:meth:`KgEntityIndex.resolve`, RFC-139 §4), among the types ``news`` shows
    (``content_types.shown_types``). Lookup is existence (RFC-139 §6): Player passes its
    deployment's news flag, not the listener's setting. Not for a byline author: a person only
    wrote the article.

    Storylines are resolved here rather than matched in the client (operator 2026-09-17). They live
    in a different artifact from the KG — ``enrichments/topic_theme_clusters.json``, not the
    per-episode graphs — so they are read from the theme-cluster summaries and normalised the same
    way, which keeps ONE definition of "does this query name an entity". A label match in the client
    could not rank, could not see past the endpoint's 50-item cap, and left every other consumer of
    this resolver blind to storylines.

    ``viewer`` is whose items count, public by default as for the cards: an admin finds what only a
    show in review carries, a listener never does (RFC-138 §3).
    """
    norm = normalize_label(query)
    if not norm:
        return None
    if rows is None:
        index = get_kg_index(root, viewer=viewer)
        types = shown_types(news=news)
        return (
            index.resolve("person", norm, types)
            or index.resolve("topic", norm, types)
            or index.resolve("organization", norm, types)  # #2031 — orgs have cards
            or _storyline_ref_by_norm(root).get(norm)
            or _theme_ref_by_norm(root).get(norm)
        )
    persons_idx: dict[str, AppEntityRef] = {}
    topics_idx: dict[str, AppEntityRef] = {}
    orgs_idx: dict[str, AppEntityRef] = {}
    for _row, persons, orgs, topics in iter_kg_entities(root, rows):
        for p in persons:
            persons_idx.setdefault(
                normalize_label(p.name), AppEntityRef(id=p.id, kind="person", label=p.name)
            )
        for t in topics:
            topics_idx.setdefault(
                normalize_label(t.label), AppEntityRef(id=t.id, kind="topic", label=t.label)
            )
        for o in orgs:
            orgs_idx.setdefault(
                normalize_label(o.name),
                AppEntityRef(id=o.id, kind="organization", label=o.name),
            )
    return (
        persons_idx.get(norm)
        or topics_idx.get(norm)
        or orgs_idx.get(norm)
        # Storylines and themes are corpus-level, not per-episode, so the `rows` subset does not
        # bound them — the same maps serve both paths.
        or _storyline_ref_by_norm(root).get(norm)
        or _theme_ref_by_norm(root).get(norm)
    )


def _groupings_token() -> float:
    """The token the two label maps below cache on: the catalog's, which a groupings publish bumps
    (``corpus_revision``)."""
    from podcast_scraper.server import catalog_cache

    return catalog_cache.catalog_token()


def _theme_ref_by_norm(root: Path) -> Mapping[str, AppEntityRef]:
    """Normalised theme label → ref; cached until the topic-cluster artifact changes."""
    return _theme_ref_by_norm_at(root, _groupings_token())


@lru_cache(maxsize=8)
def _theme_ref_by_norm_at(root: Path, _token: float) -> Mapping[str, AppEntityRef]:
    """Normalised theme label → ref, from the topic-cluster artifact.

    Themes are resolved here for the same reason storylines are (operator 2026-09-17): a label match
    in the client cannot rank, cannot see past the endpoint's item cap, and leaves every OTHER
    consumer of this resolver blind. Until now that is exactly what themes were — a theme label
    typed verbatim returned nothing.

    LAST in the precedence chain, deliberately. A label can name both a topic and a theme
    (`risk management` is `topic:management-risk` AND `tc:risk-management` in the v3 fixture),
    and putting themes ahead of topics would silently change where every such query lands today.
    Going last makes this purely additive: a theme resolves only when nothing narrower claims the
    label. The cost is that an ambiguous label still opens the topic — the narrower thing wins —
    which is a ranking decision worth revisiting with real queries rather than guessing now.

    Unlike the storyline map this carries the cluster's OWN `tc:` id, because `/theme/:id` routes by
    it. The storyline equivalent passes an anchor topic id because `/storyline/:id` routes that way.
    """
    out: dict[str, AppEntityRef] = {}
    for th in top_themes_by_member_count(root, _STORYLINE_INDEX_CAP):
        label = str(th.get("label") or "").strip()
        tid = str(th.get("id") or "").strip()
        if not label or not tid:
            continue
        norm = normalize_label(label)
        if norm:
            out.setdefault(norm, AppEntityRef(id=tid, kind="theme", label=label))
    return out


def _storyline_ref_by_norm(root: Path) -> Mapping[str, AppEntityRef]:
    """Normalised storyline label → ref; cached until the storyline artifact changes."""
    return _storyline_ref_by_norm_at(root, _groupings_token())


@lru_cache(maxsize=8)
def _storyline_ref_by_norm_at(root: Path, _token: float) -> Mapping[str, AppEntityRef]:
    """Normalised storyline label → ref, from the theme-cluster artifact.

    Cached on the artifact's own mtime (``_storyline_ref_by_norm``), because this is read on every
    entity search and the artifact only changes when the corpus is re-enriched.
    ``min_members=1`` deliberately: the /4
    floor on the Home rail is a SURFACING decision about where a listener is sent, and refusing to
    resolve a storyline the user typed the exact name of would be a different, worse thing —
    searching for something by name and being told it does not exist.
    """
    out: dict[str, AppEntityRef] = {}
    for s in top_storylines_by_member_count(root, _STORYLINE_INDEX_CAP, min_members=1):
        label = str(s.get("label") or "").strip()
        # The ANCHOR TOPIC id, not the `thc:` id, because `/storyline/:id` ROUTES by anchor topic.
        # The original reason — "there is no storyline endpoint" — stopped being true when
        # `/api/app/storylines/{id}` was added; the route still takes an anchor, so this still does.
        # Every other producer of a storyline destination passes the anchor too: FollowedInterests,
        # PodcastSignalsBand, TopicBrowseView.
        anchor = str(s.get("anchor_topic_id") or "").strip()
        if not label or not anchor:
            continue
        norm = normalize_label(label)
        if norm:
            out.setdefault(norm, AppEntityRef(id=anchor, kind="storyline", label=label))
    # A name a storyline had before resolves to it under its current name — after every
    # current name, so no old name can take a name another storyline holds now.
    lifecycle = storyline_lifecycle(root)
    for s in top_storylines_by_member_count(root, _STORYLINE_INDEX_CAP, min_members=1):
        label = str(s.get("label") or "").strip()
        anchor = str(s.get("anchor_topic_id") or "").strip()
        if not label or not anchor:
            continue
        for alias in (lifecycle.get(str(s.get("id"))) or {}).get("aliases") or []:
            norm = normalize_label(alias)
            if norm:
                out.setdefault(norm, AppEntityRef(id=anchor, kind="storyline", label=label))
    return out


InterestKind = Literal["topic", "person", "theme", "storyline"]


def _match_rank(norm_label: str, norm_query: str) -> int | None:
    """0 = label starts with the query, 1 = a later word does, 2 = mid-word; else None."""
    if norm_label.startswith(norm_query):
        return 0
    if f" {norm_query}" in norm_label:
        return 1
    if norm_query in norm_label:
        return 2
    return None


def search_interests(
    root: Path,
    kind: InterestKind,
    query: str,
    limit: int = 20,
    *,
    news: bool = False,
    viewer: Viewer = Viewer.PUBLIC,
) -> list[AppInterestHit]:
    """Followables of ``kind`` whose label contains ``query`` — the Interests search box.

    ``resolve_entity`` answers "does this name ONE entity"; this answers "what could I follow", so
    it substring-matches and returns many. Ranked by where the query lands in the label, then by
    how much of the corpus the entity covers (episodes for topics and people, members for themes and
    storylines), so a common name beats an obscure one that merely starts the same way.

    Ids are interest TOKENS, which is why a storyline returns its ``thc:`` id here while
    ``_storyline_ref_by_norm`` returns its anchor topic: this result is followed, that one opened.

    A hit is each matching spelling's entity among the types ``news`` shows
    (:meth:`KgEntityIndex.resolve`), weighed by its items of those types: an entity whose every
    appearance the setting hides is not a hit (RFC-139 §6); its page is reached by link or follow.
    ``viewer`` is whose items count, as in :func:`resolve_entity`.
    """
    norm_query = normalize_label(query)
    if not norm_query:
        return []
    scored: list[tuple[int, int, str, AppInterestHit]] = []
    if kind in ("topic", "person"):
        index = get_kg_index(root, viewer=viewer)
        types = shown_types(news=news)
        # Two spellings of one canonical person share an id; keep whichever matches better.
        best: dict[str, tuple[int, int, str, AppInterestHit]] = {}
        for norm in index.spellings.get(kind, {}):
            rank = _match_rank(norm, norm_query)
            if rank is None:
                continue
            ref = index.resolve(kind, norm, types)
            if ref is None:
                continue
            counts = index.counts(kind, ref.id)
            weight = -sum(n for t, n in counts.items() if t in types)
            if ref.id not in best or (rank, weight, norm) < best[ref.id][:3]:
                hit = AppInterestHit(id=ref.id, kind=kind, label=ref.label)
                best[ref.id] = (rank, weight, norm, hit)
        scored = list(best.values())
    else:
        rows = (
            top_themes_by_member_count(root, _STORYLINE_INDEX_CAP)
            if kind == "theme"
            else top_storylines_by_member_count(root, _STORYLINE_INDEX_CAP, min_members=1)
        )
        for row in rows:
            label = str(row.get("label") or "").strip()
            token = str(row.get("id") or "").strip()
            norm = normalize_label(label)
            rank = _match_rank(norm, norm_query) if norm else None
            if rank is None or not token:
                continue
            anchor = str(row.get("anchor_topic_id") or "").strip() or None
            hit = AppInterestHit(id=token, kind=kind, label=label, anchor_topic_id=anchor)
            scored.append((rank, -int(row.get("size") or 0), norm, hit))
    scored.sort(key=lambda s: (s[0], s[1], s[2]))
    return [s[3] for s in scored[: max(limit, 0)]]


def _enrich_topic(
    topic: AppTopic, cluster_map: ClusterMap, storyline_map: ClusterMap | None = None
) -> AppTopic:
    """Attach semantic + theme cluster identity to a topic (no-op when unclustered)."""
    update: dict[str, object] = {}
    info = cluster_map.get(topic.id)
    if info:
        update.update(info)
    if storyline_map:
        tinfo = storyline_map.get(topic.id)
        if tinfo:
            update.update(tinfo)
    return topic.model_copy(update=update) if update else topic


def _newest_first(publish_date: str | None) -> tuple[bool, str]:
    """Sort key, used with ``reverse=True``: newest first, undated episodes last."""
    return (publish_date is not None, publish_date or "")


def _sorted_episode_cards(
    root: Path, rows: list[CatalogEpisodeRow], *, viewer: Viewer
) -> list[AppEpisodeSummary]:
    """Project rows to episode cards, newest-first (undated episodes sort last). Each says its
    audience to an admin (RFC-138 §6.1)."""
    cards = [row_to_summary(root, r, viewer=viewer) for r in rows]
    cards.sort(key=lambda c: _newest_first(c.publish_date), reverse=True)
    return cards


def person_episode_slugs(root: Path, person_id: str) -> list[str]:
    """The slugs of ``build_person_card(root, person_id).episodes``, in the same order.

    Without the card: each episode card reads that episode's GI for its moments flag, and a caller
    that needs only which episodes (the people rail's quotes) paid that for every episode of every
    person on the rail: 3.2 s of six listeners' first Mine rails on the prod-shaped corpus
    (2026-11-08).
    """
    rows = [
        row
        for row, persons, _topics in _person_episodes(root, person_id, None, viewer=Viewer.PUBLIC)
        if any(p.id == person_id for p in persons)
    ]
    rows.sort(key=lambda r: _newest_first(r.publish_date), reverse=True)
    return [slug_for_row(r) for r in rows]


# Role precedence for the aggregate card badge: a person who hosts anywhere is a "host",
# a guest anywhere (but never a host) is a "guest", otherwise the weakest role seen.
ROLE_RANK = {"host": 3, "guest": 2, "mentioned": 1}


def aggregate_role(roles: Sequence[str | None]) -> str | None:
    """The strongest speaker role across a person's episode nodes (host > guest > mentioned)."""
    ranked = [r for r in roles if r]
    if not ranked:
        return None
    return max(ranked, key=lambda r: ROLE_RANK.get(r, 0))


def show_audiences(root: Path, *, viewer: Viewer) -> dict[str, str]:
    """Each show's audience for an admin, by the show page's rule (RFC-138 §6.1: in review until one
    of its episodes is public, ``aggregate_feeds``), over all the show's episodes; empty for anyone
    else, who sees no show in review. Player's ``top_shows`` reads it, as ``_person_shows`` does."""
    if not viewer.sees_review:
        return {}
    out: dict[str, str] = {}
    for r in cached_catalog(root, viewer=viewer):
        if r.feed_id and out.get(r.feed_id) != "public":
            out[r.feed_id] = "public" if r.audience == "public" else "review"
    return out


def _person_shows(
    root: Path, pairs: Sequence[tuple[CatalogEpisodeRow, str | None]], *, viewer: Viewer
) -> list[AppPersonShow]:
    """Group a person's appearances by show, aggregating their role within each show.

    A person can host one show and guest on another, so role is resolved per-feed. Hosted shows
    sort first, then by episode footprint, then title — so the card leads with "their" shows.
    An admin reads each show's audience by the show page's rule (RFC-138 §6.1: in review until one
    of its episodes is public, ``aggregate_feeds``), over all of the show's episodes, not only
    the person's."""
    audiences = show_audiences(root, viewer=viewer)
    by_feed: dict[str, dict[str, Any]] = {}
    for row, role in pairs:
        fid = row.feed_id or ""
        if not fid:
            continue
        slot = by_feed.setdefault(fid, {"title": row.feed_title or fid, "roles": [], "count": 0})
        if row.feed_title:
            slot["title"] = row.feed_title
        slot["roles"].append(role)
        slot["count"] += 1
    shows = [
        AppPersonShow(
            feed_id=fid,
            title=slot["title"],
            role=aggregate_role(slot["roles"]),
            episode_count=slot["count"],
            audience=audience_for(viewer, audiences.get(fid, "review")),
        )
        for fid, slot in by_feed.items()
    ]
    shows.sort(key=lambda s: (-ROLE_RANK.get(s.role or "", 0), -s.episode_count, s.title))
    return shows


def _related_topics(
    root: Path,
    topic_counts: Mapping[str, float],
    topics_by_id: dict[str, AppTopic],
    cluster_map: ClusterMap,
    storyline_map: ClusterMap,
    top_k: int,
) -> list[AppTopic]:
    """The card's most-shared topics, leaving out umbrella subjects (``app_umbrellas``): a topic
    on nearly every episode is shared with everyone and says nothing about this one."""
    umbrellas = umbrella_tokens(root)
    ranked = [i for i in _ranked(topic_counts) if i not in umbrellas][:top_k]
    return [_enrich_topic(topics_by_id[i], cluster_map, storyline_map) for i in ranked]


def _ranked(counts: Mapping[str, float]) -> list[str]:
    """The ids by count, highest first; ties in the order they were first counted, as
    ``Counter.most_common`` orders them."""
    return sorted(counts, key=counts.__getitem__, reverse=True)


def _related_weight(content_type_name: str) -> float:
    """An item's weight in a card's related lists, an episode's being 1: its type's grouping weight
    (``ContentType.group_weight``, news 0.5, the operator, 2026-12-11). Cards rank by relevance as
    groupings do (W1-a, database, 2026-12-13)."""
    return float(content_type(content_type_name).group_weight)


def _articles_of(root: Path, kind: str, entity_id: str, *, viewer: Viewer) -> list[ItemEntities]:
    """The items outside the catalog that name ``entity_id`` (any id of its group), with what each
    names: never its byline author or its own publisher, and only those ``viewer`` sees (W5)."""
    index = get_kg_index(root, viewer=viewer)
    ids = {
        "person": index.person_articles,
        "topic": index.topic_articles,
        "organization": index.org_articles,
    }[kind](entity_id)
    return [index.other_item_entities[i] for i in ids if i in index.other_item_entities]


def _entity_articles(
    root: Path, entity_id: str, ids: list[str], *, viewer: Viewer
) -> tuple[list[NewsItem], str]:
    """The articles that name any of ``ids`` (an entity's written and canonical ids), newest first,
    and ``entity_id``'s label as the first of them writes it ("" when none does)."""
    from podcast_scraper.server.news_access import articles_naming, node_label

    found = articles_naming(root, ids, viewer=viewer)
    label = node_label(root, entity_id, [i["item_id"] for i in found]) or ""
    return [NewsItem(**i) for i in found], label


def _card_counts(
    kind: str, entity_id: str, episodes: int, root: Path, *, viewer: Viewer
) -> dict[str, int]:
    """A card's items per registered type (:meth:`KgEntityIndex.counts`, RFC-139 §1), its catalog
    entry the episodes the card lists, so ``episode_count`` is that entry; a type with none left
    out. Whatever the listener's setting: the setting decides what is listed, not what is counted
    (ADR-188)."""
    index = get_kg_index(root, viewer=viewer)
    others = {t: n for t, n in index.counts(kind, entity_id).items() if t != index.catalog_type}
    return {**({index.catalog_type: episodes} if episodes else {}), **others}


def _found_label(root: Path, kind: str, entity_id: str, *, viewer: Viewer) -> str:
    """The entity's label as the index's first item naming it writes it ("" when none does)."""
    ref = get_kg_index(root, viewer=viewer).refs.get(f"{kind}|{entity_id}")
    return ref.label if ref is not None else ""


def build_person_card(
    root: Path,
    person_id: str,
    *,
    viewer: Viewer,
    rows: Sequence[CatalogEpisodeRow] | None = None,
    top_k: int = _DEFAULT_TOP_K,
    news: bool = False,
) -> AppPersonCard | None:
    """Project the person's corpus footprint to a card, or ``None`` if they appear nowhere.

    ``counts`` holds the episodes and the public articles that name them, whatever ``news``
    (RFC-139 §1, §6), and a person only articles name has a card with no episodes: one person
    whatever the source (the operator, 2026-12-10), and the Show news setting decides what is
    listed, never whether the card exists (ADR-188). With ``news``, the card also lists the
    articles (:class:`AppPersonCardWithNews`).

    A person joined by the identity build is one card under the canonical id: the index holds the
    episodes under it (``kg_index.person_canonical_of``), a written id answers the canonical's
    card, and the articles are those naming any id of the group (prod: a person's id
    in news, joined to the podcast's misspelling of the name)."""
    index = get_kg_index(root, viewer=viewer)
    group = index.group(person_id)
    person_id = group[0]
    cluster_map: ClusterMap = theme_map_by_topic(root)
    storyline_map: ClusterMap = storyline_map_by_topic(root)

    label = ""
    roles: list[str | None] = []
    appears_in: list[CatalogEpisodeRow] = []
    people_by_id: dict[str, AppEntity] = {}
    related_roles: dict[str, list[str]] = {}
    topics_by_id: dict[str, AppTopic] = {}
    person_counts: dict[str, float] = defaultdict(float)
    topic_counts: dict[str, float] = defaultdict(float)

    for row, persons, topics in _person_episodes(root, person_id, rows, viewer=viewer):
        match = next((p for p in persons if p.id == person_id), None)
        if match is None:
            continue
        if not label:
            label = match.name
        roles.append(match.role)
        appears_in.append(row)
        for p in persons:
            if p.id == person_id:
                continue
            people_by_id[p.id] = p
            person_counts[p.id] += 1
            # Keep EVERY shared episode's role, not just the last one. The line above is
            # last-write-wins, so `p.role` by itself is whichever episode happened to be processed
            # last — a co-host would read "mentioned" whenever their final shared episode merely
            # mentioned them. Aggregated below to host > guest > mentioned, the same precedence the
            # subject's own role and the show page already use.
            if p.role:
                related_roles.setdefault(p.id, []).append(p.role)
        for t in topics:
            topics_by_id[t.id] = t
            topic_counts[t.id] += 1
    # Every item that names the person counts, its articles too (W1-a, item 3).
    for art in _articles_of(root, "person", person_id, viewer=viewer):
        w = _related_weight(art.content_type)
        for p in art.persons:
            if p.id != person_id:
                people_by_id.setdefault(p.id, p)
                person_counts[p.id] += w
        for t in art.topics:
            topics_by_id.setdefault(t.id, t)
            topic_counts[t.id] += w

    counts = _card_counts("person", person_id, len(appears_in), root, viewer=viewer)
    if not counts:
        return None
    articles, article_label = (
        _entity_articles(root, person_id, group, viewer=viewer) if news else ([], "")
    )
    label = label or article_label or _found_label(root, "person", person_id, viewer=viewer)

    # Role aggregated across the SHARED episodes before any chip can claim it — see the note at the
    # collection site. `model_copy` rather than mutation: these entities come from the cached KG
    # index and are shared with every other card built in this process, so writing through them
    # would leak one card's aggregate into the next.
    related_people = with_photos(
        [
            people_by_id[i].model_copy(update={"role": aggregate_role(related_roles.get(i, []))})
            for i in _ranked(person_counts)[:top_k]
        ],
        hosted_photo_urls(root),
    )
    related_topics = _related_topics(
        root, topic_counts, topics_by_id, cluster_map, storyline_map, top_k
    )
    card = AppPersonCard(
        id=person_id,
        label=label or person_id.split(":", 1)[-1],
        role=aggregate_role(roles),
        shows=_person_shows(root, list(zip(appears_in, roles)), viewer=viewer),
        episode_count=len(appears_in),
        counts=counts,
        episodes=_sorted_episode_cards(root, appears_in, viewer=viewer),
        related_people=related_people,
        related_topics=related_topics,
        web=_person_web(root, person_id),
    )
    if not news:
        return card
    return AppPersonCardWithNews(
        **card.model_dump(), articles=articles, article_count=len(articles)
    )


@dataclass(frozen=True)
class _OwnStoryline:
    """An episode storyline's own row: its label, member topic ids and episode ids."""

    label: str
    member_ids: tuple[str, ...]
    episode_ids: frozenset[str]


def _own_storyline(root: Path, storyline_id: str) -> _OwnStoryline | None:
    """The storyline's own row when the published build formed it from episodes, else ``None``:
    the topic map then decides its members, as before."""
    row = episode_storyline(root, storyline_id)
    if row is None:
        return None
    return _OwnStoryline(
        label=str(row.get("label") or "").strip(),
        member_ids=tuple(m["topic_id"] for m in row["members"]),
        episode_ids=frozenset(row.get("episode_ids") or ()),
    )


def _own_rows(
    own: _OwnStoryline, rows: Sequence[CatalogEpisodeRow] | None, *, viewer: Viewer
) -> list[CatalogEpisodeRow]:
    """The catalog rows ``viewer`` sees of an episode storyline's own episodes, within ``rows``
    when given. A storyline names items by ``content_items.natural_id``, which a catalog row does
    not carry (its ``episode_id`` is the external item id), so they are read by it: one statement.
    """
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_rows import catalog_rows_of

    if not own.episode_ids:
        return []
    with read_connection(corpus_ro_engine()) as conn:
        found = catalog_rows_of(conn, viewer=viewer, natural_ids=sorted(own.episode_ids))
    if rows is not None:
        allowed = {r.metadata_relative_path for r in rows}
        found = [r for r in found if r.metadata_relative_path in allowed]
    return found


def _grouping_members(
    group_map: ClusterMap,
    cluster_id: str,
    id_key: str,
    label_key: str,
    own: _OwnStoryline | None,
) -> tuple[str, list[str]]:
    """``(label, member topic ids)`` of a grouping for :func:`_build_cluster_card`.

    The maps are topic -> cluster; invert rather than re-reading the artifact, so one parser owns
    membership and the two views cannot disagree about it. An episode storyline's ``own`` row is
    the exception: a topic maps to one storyline, and two of them share topics (CRFC-009)."""
    if own is not None:
        return own.label, list(own.member_ids)
    label = ""
    member_ids: list[str] = []
    for tid, info in group_map.items():
        if info.get(id_key) != cluster_id:
            continue
        member_ids.append(tid)
        if not label:
            raw = info.get(label_key)
            if isinstance(raw, str) and raw.strip():
                label = raw.strip()
    return label, member_ids


def _walk_own_episodes(
    root: Path,
    own_rows: Sequence[CatalogEpisodeRow],
    wanted: set[str],
    *,
    viewer: Viewer,
    people_by_id: dict[str, AppEntity],
    person_counts: Counter[str],
    episodes_per_member: Counter[str],
    labels: dict[str, str],
    eps_by_member: dict[str, set[str]],
    dates_by_member: dict[str, list[str]],
) -> None:
    """:func:`_build_cluster_card`'s walk for an episode storyline: its own episodes, every one,
    whether or not it names a member (the build formed the group from what the episodes say, not
    from their topics). People count over all of them; a member (``wanted``, canonical ids) counts
    the ones that name it."""
    index = get_kg_index(root, viewer=viewer)
    for row, persons, _orgs, topics in iter_kg_entities(root, own_rows):
        for p in persons:
            people_by_id[p.id] = p
            person_counts[p.id] += 1
        for t in index.canonicalize(topics):
            if t.id not in wanted:
                continue
            episodes_per_member[t.id] += 1
            labels.setdefault(t.id, t.label)
            eps_by_member.setdefault(t.id, set()).add(row.metadata_relative_path)
            if row.publish_date:
                dates_by_member.setdefault(t.id, []).append(str(row.publish_date)[:10])


def _build_cluster_card(
    root: Path,
    cluster_id: str,
    *,
    viewer: Viewer,
    group_map: ClusterMap,
    id_key: str,
    label_key: str,
    lift: Mapping[str, float] | None = None,
    anchor: str | None = None,
    rows: Sequence[CatalogEpisodeRow] | None = None,
    top_k: int = _DEFAULT_TOP_K,
    own: _OwnStoryline | None = None,
) -> (
    tuple[
        str,
        list[AppClusterMember],
        list[CatalogEpisodeRow],
        list[AppEntity],
        AppClusterPair | None,
    ]
    | None
):
    """Members, merged episodes and people for a GROUPING of topics — themes and storylines alike.

    Both are groupings rather than entities: neither is ever a node on an episode, so neither can be
    built the way a topic card is (``build_topic_card`` matches a topic node by id, and a `tc:` or
    `thc:` id matches nothing). The only difference between them is which map they come from and
    what the keys are called — `tc:` groups topics that MEAN the same thing, `thc:` groups topics
    that keep coming up TOGETHER — so the projection is shared and the callers supply the map.

    The episode list is the UNION across every member, de-duplicated. That merge is the point:
    a grouping exists because looking at one member misses the others, so a list showing a single
    member's episodes would not answer the question the grouping poses. ``related_people`` is
    counted across the whole union too, so a grouping's top voices are the people who recur across
    it rather than inside one member.
    """
    label, member_ids = _grouping_members(group_map, cluster_id, id_key, label_key, own)
    if not member_ids:
        return None

    # De-duplicate by episode id: a member topic's episodes overlap heavily with its siblings' —
    # that overlap is WHY they cluster — so without this the list repeats the same episode once per
    # member it mentions.
    seen_eps: set[str] = set()
    # Per-member episode keys, so the strongest co-occurring PAIR falls out of the same walk. The
    # grouping's evidence — "these two keep turning up together" — is otherwise asserted and
    # never shown.
    eps_by_member: dict[str, set[str]] = {}
    # Publish dates per member, so "what changed" comes out of the same walk. A grouping is a thing
    # that MOVES — members join it, carry it for a while, drop out — and a flat list of names cannot
    # say any of that.
    dates_by_member: dict[str, list[str]] = {}
    about: list[CatalogEpisodeRow] = []
    people_by_id: dict[str, AppEntity] = {}
    person_counts: Counter[str] = Counter()
    episodes_per_member: Counter[str] = Counter()
    labels: dict[str, str] = {}

    if own is not None:
        about.extend(_own_rows(own, rows, viewer=viewer))
        _walk_own_episodes(
            root,
            about,
            {_canonical_entity_id(root, t, viewer=viewer) for t in member_ids},
            viewer=viewer,
            people_by_id=people_by_id,
            person_counts=person_counts,
            episodes_per_member=episodes_per_member,
            labels=labels,
            eps_by_member=eps_by_member,
            dates_by_member=dates_by_member,
        )
    for tid in member_ids if own is None else ():
        tid = _canonical_entity_id(root, tid, viewer=viewer)
        for row, persons, topics in _topic_episodes(root, tid, rows, viewer=viewer):
            match = next((t for t in topics if t.id == tid), None)
            if match is None:
                continue
            episodes_per_member[tid] += 1
            labels.setdefault(tid, match.label)
            # `metadata_relative_path` — the row's non-optional natural key. `episode_id` is
            # `Optional[str]` on CatalogEpisodeRow, so keying on it needs a fallback, and an
            # `id(row)` fallback would silently de-duplicate nothing (every row object is distinct).
            # This avoids the question entirely. NOT a bug that was observed: the fixture's rows all
            # carry an episode_id, so both keys de-duplicate correctly here.
            key = row.metadata_relative_path
            eps_by_member.setdefault(tid, set()).add(key)
            if row.publish_date:
                dates_by_member.setdefault(tid, []).append(str(row.publish_date)[:10])
            if key in seen_eps:
                continue
            seen_eps.add(key)
            about.append(row)
            for p in persons:
                people_by_id[p.id] = p
                person_counts[p.id] += 1

    # A grouping no episode reaches still has its card when its articles do (RFC-139 §6): the
    # caller decides existence from its counts.
    related_people = with_photos(
        [people_by_id[i] for i, _ in person_counts.most_common(top_k)], hosted_photo_urls(root)
    )
    # Members ordered by how much of the corpus each carries — the first row is the member a reader
    # is most likely to recognise, which is what makes the grouping legible at a glance.
    # LIFT first when the caller has it. Episode count answers "which member is biggest"; lift
    # answers "which member makes this a grouping" — only the second explains why the set exists.
    # It also breaks ties size cannot: two members on 4 episodes each can carry different lift.
    if lift:
        ordered = sorted(member_ids, key=lambda t: (-lift.get(t, 0.0), -episodes_per_member[t], t))
    else:
        ordered = sorted(member_ids, key=lambda t: (-episodes_per_member[t], t))
    # A storyline's anchor is the topic its page is routed by, kept by the storyline registry
    # the card must flag that one, not whichever member leads on lift this run.
    if anchor in ordered:
        ordered = [anchor, *(t for t in ordered if t != anchor)]
    # The split is the grouping's OWN median episode date, not a fixed window: a six-month corpus
    # and a six-year one should both read sensibly, and "last 12 months" would brand every member of
    # a young corpus `new`.
    all_dates = sorted(d for ds in dates_by_member.values() for d in ds)
    midpoint = all_dates[len(all_dates) // 2] if all_dates else ""

    def _trend(tid: str) -> tuple[str | None, str | None, str]:
        ds = sorted(dates_by_member.get(tid, []))
        if not ds or not midpoint:
            return None, None, "steady"
        early = sum(1 for d in ds if d < midpoint)
        late = len(ds) - early
        if early == 0:
            state = "new"  # was not here in the first half at all
        elif late == 0:
            state = "gone"  # has not appeared since
        elif late >= early * 2:
            state = "growing"
        elif early >= late * 2:
            state = "fading"
        else:
            state = "steady"
        return ds[0], ds[-1], state

    trends = {tid: _trend(tid) for tid in ordered}
    resolved_label = label or cluster_id.split(":", 1)[-1].replace("-", " ")
    anchor_id = anchor if anchor in ordered else (ordered[0] if lift and ordered else None)
    # The LEAD row (operator 2026-10-15): a storyline's anchor; a theme's member whose name it
    # carries, else its biggest — so the first row says what the grouping is, even when a
    # one-episode newcomer would otherwise top it.
    lead: str | None
    if anchor_id is not None:
        lead = anchor_id
    else:
        named = [t for t in ordered if _label_key(labels.get(t) or t) == _label_key(resolved_label)]
        lead = (
            named[0]
            if named
            else max(ordered, key=lambda t: (episodes_per_member[t], t), default=None)
        )
    # Then by movement, biggest first within each (operator 2026-10-15): what is arriving (new,
    # growing), what holds (steady), what is leaving (fading), and what has left (gone) at the end.
    tier = {"new": 0, "growing": 0, "steady": 1, "fading": 2, "gone": 3}
    rest = sorted(
        (t for t in ordered if t != lead),
        key=lambda t: (
            tier.get(trends[t][2], 1),
            -episodes_per_member[t],
            (labels.get(t) or t).casefold(),
            t,
        ),
    )
    shown = ([lead] if lead is not None else []) + rest

    members = []
    for tid in shown:
        first, last, state = trends[tid]
        members.append(
            AppClusterMember(
                id=tid,
                label=labels.get(tid) or tid.split(":", 1)[-1],
                episode_count=episodes_per_member[tid],
                # Only a lift-ordered grouping has an anchor. A theme is symmetric — "means the same
                # thing" has no centre — so flagging one of its members would invent a hierarchy.
                anchor=tid == anchor_id,
                lead=tid == lead,
                first_seen=first,
                last_seen=last,
                trend=state,  # type: ignore[arg-type]  # _trend returns the Literal's values
            )
        )

    pair: AppClusterPair | None = None
    if lift and len(ordered) > 1:
        best = max(
            (
                (len(eps_by_member.get(a, set()) & eps_by_member.get(b, set())), a, b)
                for i_a, a in enumerate(ordered)
                for b in ordered[i_a + 1 :]
            ),
            default=(0, "", ""),
        )
        if best[0] > 0:
            pair = AppClusterPair(
                a_label=labels.get(best[1]) or best[1],
                b_label=labels.get(best[2]) or best[2],
                shared_episode_count=best[0],
            )

    resolved = label or cluster_id.split(":", 1)[-1].replace("-", " ")
    return resolved, members, about, related_people, pair


def _label_key(text: str) -> str:
    """ "Soil erosion" and "soil-erosion" name one thing: the theme's name-giving member."""
    return re.sub(r"[\W_]+", " ", text.split(":", 1)[-1].casefold()).strip()


def _with_news(root: Path, card: AppClusterCard, *, viewer: Viewer, news: bool) -> AppClusterCard:
    """*card* with its counts per source type (RFC-139 §1, whatever ``news``) and, with ``news``,
    its articles: the cluster's news items as served (rights and registry applied; a
    serveable-none item dropped; no body text), newest first."""
    from podcast_scraper.server.news_access import news_items_in_cluster

    found = news_items_in_cluster(root, card.id, viewer=viewer)
    card = card.model_copy(update={"counts": _grouping_counts(card.episode_count, found)})
    if not news:
        return card
    articles = [NewsItem(**i) for i in found]
    return AppClusterCardWithNews(
        **card.model_dump(), articles=articles, article_count=len(articles)
    )


def _grouping_counts(episodes: int, items: list[dict[str, Any]]) -> dict[str, int]:
    """A grouping's items per type: its episodes under the catalog's type, then its other items
    under each one's own (RFC-139 §1)."""
    others = Counter(NewsItem(**i).content_type for i in items)
    return {**({CATALOG_TYPE: episodes} if episodes else {}), **dict(sorted(others.items()))}


_TOPICS_BY_GROUPING: dict[str, tuple[object, dict[str, list[str]]]] = {}
_TOPICS_BY_GROUPING_LOCK = threading.Lock()


def _topics_by_grouping(group_map: Mapping[str, Any], id_key: str) -> dict[str, list[str]]:
    """``grouping id -> its member topics``, inverted once per map (the map is cached, so held and
    compared by identity): a rail counting each of its groupings walked every topic for each."""
    with _TOPICS_BY_GROUPING_LOCK:
        hit = _TOPICS_BY_GROUPING.get(id_key)
        if hit is not None and hit[0] is group_map:
            return hit[1]
    out: dict[str, list[str]] = {}
    for tid, info in group_map.items():
        gid = info.get(id_key)
        if isinstance(gid, str):
            out.setdefault(gid, []).append(tid)
    with _TOPICS_BY_GROUPING_LOCK:
        _TOPICS_BY_GROUPING[id_key] = (group_map, out)
    return out


def grouping_counts(
    root: Path, grouping_id: str, kind: Literal["theme", "storyline"]
) -> dict[str, int]:
    """A theme's or storyline's items per source type, as its card counts them (the episodes of
    every member topic, de-duplicated, and the cluster's public articles): what Home's and
    Discover's rails carry, so Player can leave out one whose every appearance the listener's
    settings hide (RFC-139 §6). Empty for an unknown id."""
    from podcast_scraper.server.news_access import news_items_in_cluster

    group_map = theme_map_by_topic(root) if kind == "theme" else storyline_map_by_topic(root)
    id_key = "cluster_id" if kind == "theme" else "storyline_id"
    index = get_kg_index(root, viewer=Viewer.PUBLIC)
    episodes: set[str] = set()
    for tid in _topics_by_grouping(group_map, id_key).get(grouping_id, ()):
        tid = index.canonical_of.get(tid, tid)
        episodes.update(e.row.metadata_relative_path for e in index.topic_episodes(tid))
    return _grouping_counts(
        len(episodes), news_items_in_cluster(root, grouping_id, viewer=Viewer.PUBLIC)
    )


def build_theme_card(
    root: Path,
    theme_id: str,
    *,
    viewer: Viewer,
    rows: Sequence[CatalogEpisodeRow] | None = None,
    top_k: int = _DEFAULT_TOP_K,
    news: bool = False,
) -> AppClusterCard | None:
    """A THEME (`tc:`) — topics that MEAN the same thing. See :func:`_build_cluster_card`."""
    built = _build_cluster_card(
        root,
        theme_id,
        group_map=theme_map_by_topic(root),
        id_key="cluster_id",
        label_key="cluster_label",
        # No lift, deliberately: a theme groups topics that MEAN the same thing, which is symmetric.
        # There is no "most central" member to anchor on and no co-occurrence claim to evidence.
        rows=rows,
        top_k=top_k,
        viewer=viewer,
    )
    if built is None:
        return None
    label, members, about, people, pair = built
    card = AppClusterCard(
        id=theme_id,
        label=label,
        member_topics=members,
        episode_count=len(about),
        episodes=_sorted_episode_cards(root, about, viewer=viewer),
        related_people=people,
        strongest_pair=pair,
    )
    card = _with_news(root, card, news=news, viewer=viewer)
    return card if card.counts else None


def build_storyline_card(
    root: Path,
    storyline_id: str,
    *,
    viewer: Viewer,
    rows: Sequence[CatalogEpisodeRow] | None = None,
    top_k: int = _DEFAULT_TOP_K,
    news: bool = False,
) -> AppClusterCard | None:
    """A STORYLINE (`thc:`) — topics that keep coming up TOGETHER.

    Accepts EITHER the storyline's own `thc:` id or one of its member topics' ids. The second form
    exists because ``/storyline/:id`` routes by ANCHOR TOPIC — there was no storyline endpoint when
    that page was built, so it derives everything from the anchor's card — and that route must keep
    working while now getting merged episodes.

    Same shape as a theme card: both are groupings, and a reader should not meet two different
    objects for what is, to them, the same kind of thing.
    """
    smap: ClusterMap = storyline_map_by_topic(root)
    resolved_id = storyline_id
    own = _own_storyline(root, storyline_id)
    if own is None and not any(info.get("storyline_id") == storyline_id for info in smap.values()):
        # Not a cluster id — try it as a member/anchor topic id.
        info = smap.get(storyline_id) or {}
        candidate = info.get("storyline_id")
        if not isinstance(candidate, str) or not candidate:
            return None
        resolved_id = candidate
        own = _own_storyline(root, resolved_id)

    built = _build_cluster_card(
        root,
        resolved_id,
        group_map=smap,
        id_key="storyline_id",
        label_key="storyline_label",
        lift=storyline_member_lift(root).get(resolved_id),
        anchor=storyline_anchors(root).get(resolved_id),
        rows=rows,
        top_k=top_k,
        viewer=viewer,
        own=own,
    )
    if built is None:
        return None
    label, members, about, people, pair = built
    life = storyline_lifecycle(root).get(resolved_id) or {}
    card = AppClusterCard(
        id=resolved_id,
        label=label,
        member_topics=members,
        episode_count=len(about),
        episodes=_sorted_episode_cards(root, about, viewer=viewer),
        related_people=people,
        strongest_pair=pair,
        aliases=list(life.get("aliases") or []),
        state=life.get("state"),
        last_active_at=life.get("last_active_at"),
    )
    card = _with_news(root, card, news=news, viewer=viewer)
    return card if card.counts else None


def storyline_opens_among(
    conn: Any, storyline_ids: Sequence[str], *, viewer: Viewer, news: bool
) -> dict[str, bool]:
    """For each asked id, whether :func:`build_storyline_card` gives ``viewer`` a card whose counts
    hold a type ``shown_types(news=news)`` shows, without reading the corpus (the board
    summarizer's storyline check, prod #46). A card is ``None`` when the storyline has no member
    topics or nothing to count, and counts its members' episodes (``kg_episodes_of_entities``)
    and its scored articles ``viewer`` may see (``news_items_in_cluster``); so those are read for
    the asked storylines only. An id that is no storyline's is read as a member topic's, as the
    card reads it. Served from rows only; one statement per ``intents.MAX_KEYS`` member topics or
    articles, beside the clusters' reads."""
    from podcast_scraper.db import intents
    from podcast_scraper.server.kg_index import kg_episodes_of_entities
    from podcast_scraper.server.news_access import served_items_of

    keys = list(dict.fromkeys(storyline_ids))
    if not keys:
        return {}
    # The storylines are one answer for everyone (RFC-138 §4), as the card's map reads them.
    found = intents.clusters_by_ids(conn, "storyline", keys, viewer=Viewer.PUBLIC)
    named = {c["natural_id"] for c in found if c["members"]}
    resolved = {k: k for k in keys if k in named}
    unresolved = [k for k in keys if k not in named]
    if unresolved:
        for c in intents.clusters_of_topics(conn, "storyline", unresolved, viewer=Viewer.PUBLIC):
            found.append(c)
            for m in c["members"]:
                if m["topic_id"] in unresolved:
                    resolved[m["topic_id"]] = c["natural_id"]
    members: dict[str, list[str]] = {}
    articles: dict[str, list[str]] = {}
    for c in found:
        members.setdefault(c["natural_id"], []).extend(m["topic_id"] for m in c["members"])
        scores = (c.get("detail") or {}).get("news_scores")
        articles.setdefault(
            c["natural_id"],
            [k for k in scores if isinstance(k, str)] if isinstance(scores, dict) else [],
        )
    wanted = {resolved[k] for k in keys if k in resolved}
    topics = sorted({t for sid in wanted for t in members.get(sid, ())})
    episodes: dict[str, list[CatalogEpisodeRow]] = {}
    for start in range(0, len(topics), intents.MAX_KEYS):
        episodes.update(
            kg_episodes_of_entities(
                conn, topics=topics[start : start + intents.MAX_KEYS], persons=[], viewer=viewer
            )
        )
    served = {
        i["item_id"]: i
        for i in served_items_of(
            conn, sorted({a for sid in wanted for a in articles.get(sid, ())}), viewer=viewer
        )
    }
    shown = shown_types(news=news)
    out: dict[str, bool] = {}
    for key in keys:
        sid = resolved.get(key)
        if sid is None or not members.get(sid):
            out[key] = False
            continue
        about = {r.metadata_relative_path for t in members[sid] for r in episodes.get(t, ())}
        items = [served[a] for a in dict.fromkeys(articles.get(sid, ())) if a in served]
        counts = _grouping_counts(len(about), items)
        out[key] = any(k in shown for k in counts)
    return out


def build_topic_card(
    root: Path,
    topic_id: str,
    *,
    viewer: Viewer,
    rows: Sequence[CatalogEpisodeRow] | None = None,
    top_k: int = _DEFAULT_TOP_K,
    news: bool = False,
) -> AppTopicCard | None:
    """Project the topic's corpus footprint + cluster siblings to a card, or ``None`` if absent.

    ``news`` as :func:`build_person_card` takes it: the card carries the articles that name the
    topic by any id of its canonical group, and a topic only articles name has one."""
    cluster_map: ClusterMap = theme_map_by_topic(root)
    storyline_map: ClusterMap = storyline_map_by_topic(root)

    label = ""
    about: list[CatalogEpisodeRow] = []
    people_by_id: dict[str, AppEntity] = {}
    person_counts: dict[str, float] = defaultdict(float)

    group = get_kg_index(root, viewer=viewer).group(topic_id)
    topic_id = group[0]
    for row, persons, topics in _topic_episodes(root, topic_id, rows, viewer=viewer):
        match = next((t for t in topics if t.id == topic_id), None)
        if match is None:
            continue
        if not label:
            label = match.label
        about.append(row)
        for p in persons:
            people_by_id[p.id] = p
            person_counts[p.id] += 1
    for art in _articles_of(root, "topic", topic_id, viewer=viewer):
        w = _related_weight(art.content_type)
        for p in art.persons:
            people_by_id.setdefault(p.id, p)
            person_counts[p.id] += w

    counts = _card_counts("topic", topic_id, len(about), root, viewer=viewer)
    if not counts:
        return None
    articles, article_label = (
        _entity_articles(root, topic_id, group, viewer=viewer) if news else ([], "")
    )
    label = label or article_label or _found_label(root, "topic", topic_id, viewer=viewer)

    related_people = with_photos(
        [people_by_id[i] for i in _ranked(person_counts)[:top_k]], hosted_photo_urls(root)
    )
    info = cluster_map.get(topic_id) or {}
    cid, clabel, csize = info.get("cluster_id"), info.get("cluster_label"), info.get("cluster_size")
    tinfo = storyline_map.get(topic_id) or {}
    tcid, tclabel, tcsize = (
        tinfo.get("storyline_id"),
        tinfo.get("storyline_label"),
        tinfo.get("storyline_size"),
    )
    siblings = [
        _enrich_topic(AppTopic(id=s["id"], label=s["label"]), cluster_map, storyline_map)
        for s in theme_siblings_by_topic(root, topic_id)[:top_k]
    ]
    storyline_siblings = [
        _enrich_topic(AppTopic(id=s["id"], label=s["label"]), cluster_map, storyline_map)
        for s in storyline_siblings_by_topic(root, topic_id)[:top_k]
    ]
    card = AppTopicCard(
        id=topic_id,
        label=label or topic_id.split(":", 1)[-1],
        cluster_id=cid if isinstance(cid, str) else None,
        cluster_label=clabel if isinstance(clabel, str) else None,
        cluster_size=csize if isinstance(csize, int) else 0,
        sibling_topics=siblings,
        storyline_id=tcid if isinstance(tcid, str) else None,
        storyline_label=tclabel if isinstance(tclabel, str) else None,
        storyline_size=tcsize if isinstance(tcsize, int) else 0,
        storyline_sibling_topics=storyline_siblings,
        episode_count=len(about),
        counts=counts,
        episodes=_sorted_episode_cards(root, about, viewer=viewer),
        related_people=related_people,
    )
    if not news:
        return card
    return AppTopicCardWithNews(**card.model_dump(), articles=articles, article_count=len(articles))


def _cluster_member_topic_ids(
    root: Path, cluster_id: str, kind: Literal["theme", "storyline"]
) -> tuple[str, list[str]]:
    """``(label, member topic ids)`` for a grouping. ``("", [])`` when unknown.

    ``kind`` is REQUIRED, not sniffed from the id prefix, because the ids are not sufficient to
    disambiguate: ``/storyline/:id`` routes by ANCHOR TOPIC, so the storyline route legitimately
    passes a bare ``topic:`` id — and that same topic is usually a member of a theme as well.
    Trying the theme map first resolved ``topic:management-risk`` to the THEME "Show Themes" and
    served a storyline page the wrong grouping's speakers.

    The member-topic second form is kept for storylines for the same reason
    :func:`build_storyline_card` keeps it: that route has no other id to offer.
    """
    group_map, id_key, label_key = (
        (theme_map_by_topic(root), "cluster_id", "cluster_label")
        if kind == "theme"
        else (storyline_map_by_topic(root), "storyline_id", "storyline_label")
    )
    resolved = cluster_id
    if not any(info.get(id_key) == cluster_id for info in group_map.values()):
        candidate = (group_map.get(cluster_id) or {}).get(id_key)
        if not isinstance(candidate, str) or not candidate:
            return "", []
        resolved = candidate
    label = ""
    members: list[str] = []
    for tid, info in group_map.items():
        if info.get(id_key) != resolved:
            continue
        members.append(tid)
        if not label:
            raw = info.get(label_key)
            if isinstance(raw, str) and raw.strip():
                label = raw.strip()
    return label, sorted(members)


def build_cluster_perspectives(
    root: Path,
    cluster_id: str,
    kind: Literal["theme", "storyline"],
    *,
    viewer: Viewer,
    mine_slugs: set[str] | None = None,
    speakers_offset: int = 0,
    speakers_limit: int | None = None,
    insights_per_speaker: int | None = None,
) -> AppTopicPerspectivesResponse | None:
    """What is SAID across a grouping — its members' insights, grouped by speaker.

    The grouping analogue of :func:`build_topic_perspectives`, and the answer to the question the
    pages could not previously answer: a theme and a storyline listed their member topics and their
    episodes, but nothing on either page was a sentence anybody actually said.

    Scoped to the UNION of the grouping's member topics, which is what the grouping IS. A speaker
    is counted once across the whole grouping, so someone who argues the same line under three
    members is one perspective holding three takes — not three perspectives.

    Returns ``None`` when the grouping has no speaker-attributable insight, which the route turns
    into a 404 and the client renders as absence. That is the honest outcome for a grouping whose
    members are abstract labels nobody says aloud, and it is common enough to be the normal case
    rather than an error.

    One page of the speakers, as :func:`build_topic_perspectives` pages them.
    """
    own = _own_storyline(root, cluster_id) if kind == "storyline" else None
    if own is not None:
        label, members = own.label, sorted(own.member_ids)
    else:
        label, members = _cluster_member_topic_ids(root, cluster_id, kind)
    if not members:
        return None
    keep: set[str] | None = None
    if mine_slugs is not None:
        keep = {
            r.episode_id
            for r in cached_catalog(root, viewer=viewer)
            if r.episode_id and slug_for_row(r) in mine_slugs
        }
    if own is not None:
        # What is said across an episode storyline is said in its own episodes.
        mine_too = {r.episode_id for r in _own_rows(own, None, viewer=viewer) if r.episode_id}
        keep = mine_too if keep is None else keep & mine_too
    slug_by_episode = {
        r.episode_id: slug_for_row(r) for r in cached_catalog(root, viewer=viewer) if r.episode_id
    }
    page = read_hooks.topic_perspectives(
        root,
        members,
        keep_episode_ids=keep,
        slug_by_episode=slug_by_episode,
        speakers_offset=speakers_offset,
        speakers_limit=speakers_limit,
        insights_per_speaker=insights_per_speaker,
    )
    if not page["perspective_count"]:
        return None
    photos = hosted_photo_urls(root)
    perspectives = [
        AppTopicPerspective(
            person_id=str(g["person_id"]),
            person_name=str(g["person_name"]),
            image_url=photos.get(str(g["person_id"])),
            insight_count=int(g["insight_count"]),
            episode_count=int(g["episode_count"]),
            insights=g["insights"],
        )
        for g in page["perspectives"]
    ]
    # `topic_id` / `topic_label` carry the CLUSTER here. The response shape is shared with the topic
    # page on purpose — the client renders one component for all three surfaces, and inventing a
    # parallel schema would buy a second set of types for the same payload.
    return AppTopicPerspectivesResponse(
        topic_id=cluster_id,
        topic_label=label or cluster_id.split(":", 1)[-1],
        perspective_count=int(page["perspective_count"]),
        perspectives=perspectives,
    )


def _org_web_payload(root: Path) -> dict[str, Any] | None:
    """The org_web payload ``{provider, orgs:[…]}``, unwrapping the enrichment envelope (#2035).

    Same envelope convention as person_web (payload under ``data``); tolerates an already-flat
    dict. Read live (small artifact; an enrichment run does not bump the corpus-mtime token)."""
    doc = load_json_artifact(root, "enrichments/org_web.json")
    if not isinstance(doc, dict):
        return None
    inner = doc.get("data")
    return inner if isinstance(inner, dict) else doc


def _org_web(root: Path, org_id: str) -> AppOrgWeb | None:
    """The org's external description + logo + attribution from ``enrichments/org_web.json``.

    Read-time projection: absent artifact / no matching row / nothing worth showing → None (the card
    stays lean, exactly as before the enricher ran). Best-effort — a malformed artifact never breaks
    the card. Only a HOSTED logo (served from our domain) is exposed, never the raw external URL."""
    doc = _org_web_payload(root)
    if doc is None:
        return None
    provider = str(doc.get("provider") or "")
    for row in doc.get("orgs") or []:
        if not isinstance(row, dict) or row.get("org_id") != org_id:
            continue
        description = row.get("description") if isinstance(row.get("description"), str) else None
        summary = row.get("summary") if isinstance(row.get("summary"), str) else None
        # A description/summary is the point; a row with neither carries nothing to show.
        if not (description and description.strip()) and not (summary and summary.strip()):
            return None
        logo_url = f"/api/app/organizations/{org_id}/logo" if row.get("logo_hosted") else None

        def _s(key: str) -> str | None:
            v = row.get(key)
            return v if isinstance(v, str) and v.strip() else None

        return AppOrgWeb(
            description=description.strip() if description else None,
            summary=summary.strip() if summary else None,
            source=str(row.get("source") or provider or "web"),
            source_url=_s("source_url"),
            logo_url=logo_url,
            logo_license=_s("logo_license"),
            founded=_s("founded"),
            industry=_s("industry"),
            website=_s("website"),
        )
    return None


def build_org_card(
    root: Path,
    org_id: str,
    *,
    viewer: Viewer,
    rows: Sequence[CatalogEpisodeRow] | None = None,
    top_k: int = _DEFAULT_TOP_K,
    news: bool = False,
) -> AppOrgCard | None:
    """Project an org's corpus footprint to a (bio-less) card, or ``None`` if it appears nowhere.

    Mirrors ``build_person_card`` but keyed on MENTIONS_ORG, and carries a co-occurring-orgs list
    the person card has no analog for. No web enrichment — orgs have no bio/photo (#2031).

    ``news`` as :func:`build_person_card` takes it: the card carries the articles that name the
    org under any id of its canonical group (:class:`AppOrgCardWithNews`), and an org only articles
    name has one with no episodes.
    """
    cluster_map: ClusterMap = theme_map_by_topic(root)
    storyline_map: ClusterMap = storyline_map_by_topic(root)

    label = ""
    appears_in: list[CatalogEpisodeRow] = []
    people_by_id: dict[str, AppEntity] = {}
    orgs_by_id: dict[str, AppEntity] = {}
    topics_by_id: dict[str, AppTopic] = {}
    person_counts: dict[str, float] = defaultdict(float)
    org_counts: dict[str, float] = defaultdict(float)
    topic_counts: dict[str, float] = defaultdict(float)

    group = get_kg_index(root, viewer=viewer).group(org_id)
    org_id = group[0]
    for row, persons, orgs, topics in _org_episodes(root, org_id, rows, viewer=viewer):
        match = next((o for o in orgs if o.id == org_id), None)
        if match is None:
            continue
        if not label:
            label = match.name
        appears_in.append(row)
        for p in persons:
            people_by_id[p.id] = p
            person_counts[p.id] += 1
        for o in orgs:
            if o.id == org_id:
                continue
            orgs_by_id[o.id] = o
            org_counts[o.id] += 1
        for t in topics:
            topics_by_id[t.id] = t
            topic_counts[t.id] += 1
    for art in _articles_of(root, "organization", org_id, viewer=viewer):
        w = _related_weight(art.content_type)
        for p in art.persons:
            people_by_id.setdefault(p.id, p)
            person_counts[p.id] += w
        for o in art.orgs:
            if o.id != org_id:
                orgs_by_id.setdefault(o.id, o)
                org_counts[o.id] += w
        for t in art.topics:
            topics_by_id.setdefault(t.id, t)
            topic_counts[t.id] += w

    counts = _card_counts("organization", org_id, len(appears_in), root, viewer=viewer)
    if not counts:
        return None
    articles, article_label = (
        _entity_articles(root, org_id, group, viewer=viewer) if news else ([], "")
    )
    label = label or article_label or _found_label(root, "organization", org_id, viewer=viewer)

    related_people = with_photos(
        [people_by_id[i] for i in _ranked(person_counts)[:top_k]], hosted_photo_urls(root)
    )
    related_orgs = [orgs_by_id[i] for i in _ranked(org_counts)[:top_k]]
    related_topics = _related_topics(
        root, topic_counts, topics_by_id, cluster_map, storyline_map, top_k
    )
    card = AppOrgCard(
        id=org_id,
        label=label or org_id.split(":", 1)[-1],
        episode_count=len(appears_in),
        counts=counts,
        episodes=_sorted_episode_cards(root, appears_in, viewer=viewer),
        related_people=related_people,
        related_orgs=related_orgs,
        related_topics=related_topics,
        web=_org_web(root, org_id),
    )
    if not news:
        return card
    return AppOrgCardWithNews(**card.model_dump(), articles=articles, article_count=len(articles))


def build_topic_perspectives(
    root: Path,
    topic_id: str,
    *,
    viewer: Viewer,
    mine_slugs: set[str] | None = None,
    speakers_offset: int = 0,
    speakers_limit: int | None = None,
    insights_per_speaker: int | None = None,
) -> AppTopicPerspectivesResponse | None:
    """Group a topic's grounded insights by speaker — one take per speaker (#1146).

    ``mine_slugs`` (scope=mine, #1149) restricts to episodes in the user's heard∪captured
    set; an empty set yields no perspectives (honest-empty). Returns ``None`` when the topic
    has no speaker-attributable insight in the (scoped) GI. One page of the speakers:
    ``speakers_limit`` from ``speakers_offset``, each with its first ``insights_per_speaker``
    insights; ``perspective_count`` and each ``insight_count`` stay the totals (database's
    review R1: only the page is read whole).
    """
    keep: set[str] | None = None
    if mine_slugs is not None:
        rows = cached_catalog(root, viewer=viewer)
        keep = {r.episode_id for r in rows if r.episode_id and slug_for_row(r) in mine_slugs}
    # episode id -> slug, so each perspective insight can carry a jump-to-moment link (#2032).
    slug_by_episode = {
        r.episode_id: slug_for_row(r) for r in cached_catalog(root, viewer=viewer) if r.episode_id
    }
    page = read_hooks.topic_perspectives(
        root,
        [topic_id],
        keep_episode_ids=keep,
        slug_by_episode=slug_by_episode,
        speakers_offset=speakers_offset,
        speakers_limit=speakers_limit,
        insights_per_speaker=insights_per_speaker,
    )
    if not page["perspective_count"]:
        return None
    return _topic_perspectives_response(topic_id, page, hosted_photo_urls(root))


def build_topics_perspectives(
    root: Path,
    topic_ids: Sequence[str],
    *,
    viewer: Viewer,
    mine_slugs: set[str] | None = None,
    speakers_offset: int = 0,
    speakers_limit: int | None = None,
    insights_per_speaker: int | None = None,
) -> dict[str, AppTopicPerspectivesResponse | None]:
    """Per topic id, :func:`build_topic_perspectives` of that topic, the topics read together
    (database's review R10: a follows list of many topics is one read, not one per topic)."""
    rows = cached_catalog(root, viewer=viewer)
    keep: set[str] | None = None
    if mine_slugs is not None:
        keep = {r.episode_id for r in rows if r.episode_id and slug_for_row(r) in mine_slugs}
    slug_by_episode = {r.episode_id: slug_for_row(r) for r in rows if r.episode_id}
    pages = read_hooks.topics_perspectives_each(
        root,
        list(dict.fromkeys(topic_ids)),
        keep_episode_ids=keep,
        slug_by_episode=slug_by_episode,
        speakers_offset=speakers_offset,
        speakers_limit=speakers_limit,
        insights_per_speaker=insights_per_speaker,
    )
    photos = hosted_photo_urls(root) if any(p["perspective_count"] for p in pages.values()) else {}
    return {
        t: _topic_perspectives_response(t, page, photos) if page["perspective_count"] else None
        for t, page in pages.items()
    }


def _topic_perspectives_response(
    topic_id: str, page: dict[str, Any], photos: dict[str, str]
) -> AppTopicPerspectivesResponse:
    perspectives = [
        AppTopicPerspective(
            person_id=str(g["person_id"]),
            person_name=str(g["person_name"]),
            image_url=photos.get(str(g["person_id"])),
            insight_count=int(g["insight_count"]),
            episode_count=int(g["episode_count"]),
            insights=g["insights"],
        )
        for g in page["perspectives"]
    ]
    return AppTopicPerspectivesResponse(
        topic_id=topic_id,
        topic_label=topic_id.split(":", 1)[-1],
        perspective_count=int(page["perspective_count"]),
        perspectives=perspectives,
    )
