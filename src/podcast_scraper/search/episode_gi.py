"""Each episode's GI as search reads it: the GI file's read view, or, served from rows, the
artifact :func:`~podcast_scraper.db.artifacts_from_rows.gi_artifacts_from_rows` builds (the one
GI-from-rows builder), through the same
:func:`~podcast_scraper.grounded_insights_view.gi_read_view`.

Search's result filters, its visibility rule, its speaker and topic prefilters and a hit's
supporting quotes all read an episode's GI through :func:`episode_gi` from the map
``corpus_search.cached_episode_gi_paths`` returns: episode id to its GI file, or served from rows a
:class:`RowsEpisodeGi`. What differs served from rows (database, 2026-11-30):

- an insight is shown when its row is ``attributed`` (``item_insights``' one rule), not by
  re-running ``insights_from_gi`` over names;
- a quote's speaker is the canonical's id; a speaker scope matches it and every id in its group;
- a topic scope also matches the labels of every topic in the topic's canonical group
  (:func:`~podcast_scraper.db.intents.topic_group_labels`).

In both, a topic key and the labels it is matched against are compared hyphen- and
whitespace-insensitively (:func:`topic_key`): "open source models" finds "open-source models".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from podcast_scraper.content_types import gi_content_types
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.grounded_insights_view import gi_read_view

#: Built artifacts a :class:`RowsEpisodeGi` keeps for :func:`episode_gi` before it starts over.
_KEPT = 512


def topic_key(value: str) -> str:
    """``value`` lowercased with hyphens as spaces and whitespace runs as one space: how a topic
    scope and the ids and labels it is matched against compare."""
    return " ".join(value.lower().replace("-", " ").split())


def _read_connection() -> ContextManager[Any]:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    return read_connection(corpus_ro_engine())


class RowsEpisodeGi(Mapping[str, Dict[str, Any]]):
    """Served from rows, episode id to its GI read view, built from rows when it is asked for
    (one at a time, the last :data:`_KEPT` kept) or, iterating :meth:`items`, a batch at a time
    and not kept. The episodes are the served items with GI; ``topic_labels`` is
    :func:`~podcast_scraper.db.intents.topic_group_labels`; ``connect`` opens the read connection
    (the corpus's read-only one unless given). ``viewer`` is whose items they are (RFC-138 §3): the
    map is built and cached per viewer, so a public reader never holds a show in review."""

    def __init__(
        self,
        item_ids: Mapping[str, int],
        topic_labels: Mapping[str, Sequence[str]],
        connect: Optional[Callable[[], ContextManager[Any]]] = None,
        *,
        viewer: Viewer,
    ):
        self._viewer = viewer
        self._item_ids = dict(item_ids)
        self.topic_labels = {k: tuple(v) for k, v in topic_labels.items()}
        self._connect = connect or _read_connection
        self._kept: Dict[str, Dict[str, Any]] = {}

    def _build(self, episode_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        from podcast_scraper.db.artifacts_from_rows import gi_artifacts_from_rows

        by_item = {self._item_ids[e]: e for e in episode_ids if e in self._item_ids}
        with self._connect() as conn:
            built = gi_artifacts_from_rows(conn, sorted(by_item), viewer=self._viewer)
        return {by_item[i]: gi_read_view(a) for i, a in built.items()}

    def __getitem__(self, episode_id: str) -> Dict[str, Any]:
        got = self._kept.get(episode_id)
        if got is None:
            if episode_id not in self._item_ids:
                raise KeyError(episode_id)
            got = self._build([episode_id]).get(episode_id)
            if got is None:
                raise KeyError(episode_id)
            if len(self._kept) >= _KEPT:
                self._kept.clear()
            self._kept[episode_id] = got
        return got

    def prefetch(self, episode_ids: Sequence[str]) -> None:
        """Build and keep the GI of these episodes not kept yet, in one connection (plan row 22
        search M6): a search's candidates, so its visibility rule and filters, which read one
        episode at a time, build none themselves. At most :data:`_KEPT`; unknown ids are left
        out. When they do not fit beside the kept ones, the kept set starts over with all of them,
        so none asked for is left to be built again one at a time (plan row 38)."""
        from podcast_scraper.db import intents

        asked = [e for e in dict.fromkeys(episode_ids) if e in self._item_ids]
        wanted = [e for e in asked if e not in self._kept]
        if not wanted:
            return
        if len(self._kept) + len(wanted) > _KEPT:
            self._kept.clear()
            wanted = asked
        wanted = wanted[:_KEPT]
        by_item = {self._item_ids[e]: e for e in wanted}
        from podcast_scraper.db.artifacts_from_rows import gi_artifacts_from_rows

        with self._connect() as conn:
            keys = sorted(by_item)
            for start in range(0, len(keys), intents.MAX_KEYS):
                built = gi_artifacts_from_rows(
                    conn, keys[start : start + intents.MAX_KEYS], viewer=self._viewer
                )
                for item_id, artifact in built.items():
                    self._kept[by_item[item_id]] = gi_read_view(artifact)

    def __iter__(self) -> Iterator[str]:
        return iter(self._item_ids)

    def __len__(self) -> int:
        return len(self._item_ids)

    def scope_matches(
        self, *, speaker_key: Optional[str], topic_key: Optional[str]
    ) -> Set[Tuple[str, str]]:
        """``(episode id, insight id)`` of the shown insights in a speaker or topic scope
        (:func:`~podcast_scraper.db.intents.insight_scope_matches`), of this map's episodes: no
        episode's GI is built to find them."""
        from podcast_scraper.db import intents

        with self._connect() as conn:
            found = intents.insight_scope_matches(
                conn, speaker_key=speaker_key, topic_key=topic_key, viewer=self._viewer
            )
        return {(e, i) for e, i in found if e in self._item_ids}

    def shown_among(self, insight_ids: Sequence[str]) -> Set[str]:
        """Of these insight ids, the ones :func:`shown_insight_ids` finds in this map's episodes,
        read for those insights alone (:func:`~podcast_scraper.db.intents.shown_insights_among`):
        no episode's GI is built to find them."""
        return {insight_id for _episode, insight_id in self.shown_pairs(insight_ids)}

    def shown_pairs(self, insight_ids: Sequence[str]) -> Set[Tuple[str, str]]:
        """``(episode id, insight id)`` of these insights that :meth:`shown_among` finds: each
        with the episode it belongs to, so a search can judge a hit by its own episode."""
        from podcast_scraper.db import intents

        keys = list(dict.fromkeys(str(i) for i in insight_ids))
        episode_of = {item: episode for episode, item in self._item_ids.items()}
        shown: Set[Tuple[str, str]] = set()
        with self._connect() as conn:
            for start in range(0, len(keys), intents.MAX_KEYS):
                for row in intents.shown_insights_among(
                    conn, keys[start : start + intents.MAX_KEYS], viewer=self._viewer
                ):
                    episode = episode_of.get(row["item_id"])
                    if row["attributed"] and episode is not None:
                        shown.add((episode, str(row["natural_id"])))
        return shown

    def topic_canonicals(self, topic_key: str) -> List[str]:
        """The canonical topic ids a topic scope matches
        (:func:`~podcast_scraper.db.intents.topic_scope_canonicals`): the ``kg_topic`` rows it
        can find."""
        from podcast_scraper.db import intents

        with self._connect() as conn:
            return intents.topic_scope_canonicals(conn, topic_key)

    def items(self) -> Iterator[Tuple[str, Dict[str, Any]]]:  # type: ignore[override]
        """Every served item's GI, built from rows a batch of ids at a time."""
        from podcast_scraper.db import intents

        episode_ids = list(self._item_ids)
        for start in range(0, len(episode_ids), intents.MAX_KEYS):
            yield from self._build(episode_ids[start : start + intents.MAX_KEYS]).items()


def rows_episode_gi(*, viewer: Viewer) -> RowsEpisodeGi:
    """The served items with GI (podcast episodes and news articles) and the topic groups' labels,
    cached on the catalog token (a new :class:`RowsEpisodeGi` when an item row or a row migration
    is written)."""
    from podcast_scraper import perf_cache
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server import catalog_cache

    def _read() -> RowsEpisodeGi:
        with read_connection(corpus_ro_engine()) as conn:
            items = intents.catalog_items(conn, gi_content_types(), viewer=viewer)
            labels = intents.topic_group_labels(conn)
        return RowsEpisodeGi(
            {str(i["natural_id"]): int(i["item_id"]) for i in items if i.get("has_gi")},
            labels,
            viewer=viewer,
        )

    got: RowsEpisodeGi = perf_cache.get_or_compute(
        "search_rows_episode_gi", viewer.value, catalog_cache.catalog_token(), _read, stale_ok=True
    )
    return got


def gi_view(value: Any) -> Optional[Dict[str, Any]]:
    """A GI map's value as the read view: a built one as it is, a file read through
    :func:`gi_read_view`; None when there is none or the file cannot be read."""
    if isinstance(value, dict):
        return value
    if value is None:
        return None
    path = Path(value)
    if not path.is_file():
        return None
    try:
        artifact = gi_read_view(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    return artifact if isinstance(artifact, dict) else None


def episode_gi(gi_by_episode: Mapping[str, Any], episode_id: Any) -> Optional[Dict[str, Any]]:
    """The episode's GI read view from a GI map (files or :class:`RowsEpisodeGi`), or None."""
    if not isinstance(episode_id, str):
        return None
    try:
        value = gi_by_episode.get(episode_id)
    except KeyError:
        return None
    return gi_view(value)


def is_rows(gi_by_episode: Mapping[str, Any]) -> bool:
    """Whether the GI map is served from rows."""
    return isinstance(gi_by_episode, RowsEpisodeGi)


def file_gi_paths(gi_by_episode: Mapping[str, Any]) -> Mapping[str, Path]:
    """The GI files of a GI map: none served from rows."""
    return {} if is_rows(gi_by_episode) else gi_by_episode


def shown_insight_ids(artifact: Mapping[str, Any], rows: bool) -> Set[str]:
    """The ids of the insights the episode view shows: served from rows the ``attributed`` ones,
    else ``insights_from_gi``'s default call."""
    if rows:
        return {
            str(n["id"])
            for n in artifact.get("nodes") or []
            if isinstance(n, dict)
            and n.get("type") == "Insight"
            and (n.get("properties") or {}).get("attributed")
        }
    from podcast_scraper.read_hooks import insights_from_gi

    return {i.id for i in insights_from_gi(artifact)}


def topic_keys(
    artifact: Mapping[str, Any],
    topic_ids: Sequence[str],
    group_labels: Optional[Mapping[str, Sequence[str]]] = None,
) -> List[str]:
    """Each topic's id, its node's label / name / display_name and, given, its group's labels, as
    :func:`topic_key`s."""
    wanted = set(topic_ids)
    nodes = {
        n.get("id"): n
        for n in artifact.get("nodes") or []
        if isinstance(n, dict) and n.get("id") in wanted
    }
    keys: List[str] = []
    for tid in topic_ids:
        keys.append(topic_key(tid))
        props = (nodes.get(tid) or {}).get("properties")
        if isinstance(props, dict):
            for field in ("label", "name", "display_name"):
                v = props.get(field)
                if isinstance(v, str):
                    keys.append(topic_key(v))
        for label in (group_labels or {}).get(tid, ()):
            keys.append(topic_key(label))
    return keys


#: ``id(id map) -> (that map, canonical -> every id in its group)``.
_GROUPS: Dict[int, Tuple[Mapping[str, str], Dict[str, Tuple[str, ...]]]] = {}


def speaker_ids(sid: str, id_map: Optional[Mapping[str, str]]) -> Tuple[str, ...]:
    """``sid``, its group's canonical id and every id joined to that canonical: a speaker scope by
    any of a person's ids finds the group (served from rows a quote names the canonical only)."""
    if not id_map:
        return (sid,)
    hit = _GROUPS.get(id(id_map))
    if hit is None or hit[0] is not id_map:
        groups: Dict[str, List[str]] = {}
        for member, canonical in id_map.items():
            groups.setdefault(canonical, []).append(member)
        if len(_GROUPS) >= 4:
            _GROUPS.clear()
        hit = (id_map, {k: tuple(sorted(v)) for k, v in groups.items()})
        _GROUPS[id(id_map)] = hit
    canonical = id_map.get(sid) or sid
    return tuple(dict.fromkeys((sid, canonical, *hit[1].get(canonical, ()))))
