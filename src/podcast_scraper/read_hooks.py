"""Where the server's read side reaches a stage it does not own (E04 S3).

Apart from :mod:`podcast_scraper.stage_hooks`, so the pipeline's registry does not import the
server's read models (the pipeline does not show anything; a request does).

Each point has one owner: the built-in one (:mod:`.builtin_read_hooks`, today's in-tree code),
else the first installed extension whose ``read_hooks`` sets it, else the plain default below.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

#: ``(canonical_id, rows, truncated, total_matched)``.
NodeEpisodes = Tuple[str, List[Dict[str, Any]], bool, Optional[int]]


@dataclass(frozen=True)
class ReadHooks:
    """The read-side hooks one owner contributes; every part is optional."""

    name: str
    #: ``(raw_segment) -> (kind, text)``: how a transcript segment's speaker is shown.
    segment_speaker: Optional[Callable[[Dict[str, Any]], Tuple[Optional[str], Optional[str]]]] = (
        None
    )
    #: ``() -> text``: the label an unidentified voice is numbered under.
    unidentified_label: Optional[Callable[[], str]] = None
    #: ``(raw_segments) -> [(start_ms, end_ms)]``: the ad reads a clip must never play.
    ad_reads: Optional[Callable[[List[Dict[str, Any]]], List[Tuple[int, int]]]] = None
    #: ``(name, language) -> bool``: whether a name is a publisher rather than a person.
    looks_like_publisher: Optional[Callable[[str, Optional[str]], bool]] = None
    #: ``(corpus_root) -> {entity_id: canonical_id}``: joined entities, for de-duplicated cards.
    entity_id_map: Optional[Callable[[Union[Path, str]], Dict[str, str]]] = None
    #: ``(corpus_root) -> assessment``: the GI integrity report the ops route returns.
    gi_integrity: Optional[Callable[[Path], Dict[str, Any]]] = None
    #: ``(root, topic_ids, *, keep_episode_ids, slug_by_episode, speakers_offset, speakers_limit,
    #: insights_per_speaker) -> {perspective_count, perspectives}``: what speakers said about the
    #: topics, the number of speakers and one page of them, a group per speaker with its insights
    #: as ``AppInsight``.
    topic_perspectives: Optional[Callable[..., Dict[str, Any]]] = None
    #: ``(root, topic_ids, *, <topic_perspectives' keywords>) -> {topic_id: page}``: each topic's
    #: ``topic_perspectives(root, [topic_id], ...)``, read together (database's review R10).
    topics_perspectives_each: Optional[Callable[..., Dict[str, Dict[str, Any]]]] = None
    #: ``(root, person_rows) -> (bio_from, photo_from)``: which joined member lends its bio / photo.
    group_borrows: Optional[Callable[[Path, List[Any]], Tuple[Dict[str, str], Dict[str, str]]]] = (
        None
    )
    #: ``(gi_artifact, *, limit, unattributed_fallback, people) -> [AppInsight]``: an episode's
    #: insights as its surfaces show them.
    insights_from_gi: Optional[Callable[..., List[Any]]] = None
    #: ``(gi_artifact, quote_props, spoken_by_id, people) -> name``: who a quote names as speaker.
    quote_speaker_name: Optional[Callable[..., Optional[str]]] = None
    #: ``(root) -> {entity_id: canonical_id}``: the identity map the server applies.
    served_id_map: Optional[Callable[[Path], Dict[str, str]]] = None
    #: ``(root, anchor, node_id, *, max_episodes) -> (canonical_id, rows, truncated, total)``: the
    #: episodes whose cross-layer bridge lists a node.
    bridge_node_episodes: Optional[Callable[..., NodeEpisodes]] = None
    #: ``(rows, corpus_root, gi_paths, *, visible_for, people[, gi_for]) -> None``: set ``lifted``
    #: on the transcript hits a GI quote covers (in place). ``gi_for(episode_id) -> gi or None`` is
    #: the episode's GI view when the caller holds it (rows) rather than a file under ``gi_paths``;
    #: it is passed only then.
    lift_transcript_hits: Optional[Callable[..., None]] = None
    #: ``(corpus_dir, *, validate) -> [(source, artifact)]``: graph layers beyond KG, ingested
    #: after it (GI: newest run per episode).
    graph_artifacts: Optional[Callable[..., Iterable[Tuple[str, Dict[str, Any]]]]] = None
    #: ``(name_a, name_b) -> bool``: whether two host spellings name one person.
    host_variants: Optional[Callable[[str, str], bool]] = None
    #: ``(corpus_root) -> PersonDisplay``: the display builder (``identity.display``); without an
    #: owner, ``plain_display``, where every person shows their own episode's name.
    person_display_builder: Optional[Callable[[Path], Any]] = None
    #: ``(corpus_root, person_ids) -> PersonDisplay``: the display builder's view of only these
    #: ids, each spelled as ``person_display_builder``'s view spells it; without an owner,
    #: ``identity.display.person_display_of`` serves the whole view.
    person_display_of: Optional[Callable[[Path, Sequence[str]], Any]] = None


def _all() -> Iterator[ReadHooks]:
    from .builtin_read_hooks import BUILTIN
    from .extensions import load_extensions

    yield BUILTIN
    for ext in load_extensions():
        if ext.read_hooks is not None:
            yield ext.read_hooks


def _owner(field: str) -> Any:
    for hooks in _all():
        fn = getattr(hooks, field)
        if fn is not None:
            return fn
    return None


def person_display_builder() -> Optional[Callable[[Path], Any]]:
    """The owner's display builder, or ``None`` (``identity.display`` then shows each person's own
    episode name)."""
    fn: Optional[Callable[[Path], Any]] = _owner("person_display_builder")
    return fn


def person_display_of() -> Optional[Callable[[Path, Sequence[str]], Any]]:
    """The owner's keyed display builder, or ``None``."""
    fn: Optional[Callable[[Path, Sequence[str]], Any]] = _owner("person_display_of")
    return fn


def segment_speaker(raw: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """How a segment's speaker is shown; without a speaker stage, no speaker."""
    fn = _owner("segment_speaker")
    return fn(raw) if fn is not None else (None, None)


def unidentified_label() -> str:
    """The label an unidentified voice is numbered under."""
    fn = _owner("unidentified_label")
    return fn() if fn is not None else "Unidentified speaker"


def ad_reads(raw: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """The ad reads a clip must never play; without an ad stage, none are known."""
    fn = _owner("ad_reads")
    return fn(raw) if fn is not None else []


def looks_like_publisher(name: str, language: Optional[str] = None) -> bool:
    """Whether *name* is a publisher, read in *language*; without a speaker stage, none is."""
    fn = _owner("looks_like_publisher")
    return bool(fn(name, language)) if fn is not None else False


def entity_id_map(root: Union[Path, str]) -> Dict[str, str]:
    """Joined entities' canonical ids; without the identity stage, none (each shows as itself)."""
    fn = _owner("entity_id_map")
    return fn(root) if fn is not None else {}


def entity_id_map_owned() -> bool:
    """Whether a stage serves :func:`entity_id_map`: without one, every entity is its own
    canonical, which a keyed read of the same map has to answer too."""
    return _owner("entity_id_map") is not None


def gi_integrity(root: Path) -> Optional[Dict[str, Any]]:
    """The GI integrity report, or None when no stage builds GI."""
    fn = _owner("gi_integrity")
    return fn(root) if fn is not None else None


def topic_perspectives(
    root: Path,
    topic_ids: Sequence[str],
    *,
    keep_episode_ids: Optional[Set[str]],
    slug_by_episode: Dict[str, str],
    speakers_offset: int = 0,
    speakers_limit: Optional[int] = None,
    insights_per_speaker: Optional[int] = None,
) -> Dict[str, Any]:
    """What speakers said about the topics: ``perspective_count``, every speaker, and
    ``perspectives``, ``speakers_limit`` of them from ``speakers_offset``, each with its first
    ``insights_per_speaker`` insights (``insight_count`` stays its total). Without an insight
    stage, nothing (honest-empty)."""
    fn = _owner("topic_perspectives")
    if fn is None:
        return {"perspective_count": 0, "perspectives": []}
    out: Dict[str, Any] = fn(
        root,
        topic_ids,
        keep_episode_ids=keep_episode_ids,
        slug_by_episode=slug_by_episode,
        speakers_offset=speakers_offset,
        speakers_limit=speakers_limit,
        insights_per_speaker=insights_per_speaker,
    )
    return out


def topics_perspectives_each(
    root: Path,
    topic_ids: Sequence[str],
    *,
    keep_episode_ids: Optional[Set[str]],
    slug_by_episode: Dict[str, str],
    speakers_offset: int = 0,
    speakers_limit: Optional[int] = None,
    insights_per_speaker: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Per topic id, what :func:`topic_perspectives` answers for that topic alone; an owner reads
    the topics together (database's review R10), and without one each topic is asked in turn."""
    kwargs: Dict[str, Any] = {
        "keep_episode_ids": keep_episode_ids,
        "slug_by_episode": slug_by_episode,
        "speakers_offset": speakers_offset,
        "speakers_limit": speakers_limit,
        "insights_per_speaker": insights_per_speaker,
    }
    fn = _owner("topics_perspectives_each")
    if fn is not None:
        out: Dict[str, Dict[str, Any]] = fn(root, list(topic_ids), **kwargs)
        return out
    return {t: topic_perspectives(root, [t], **kwargs) for t in dict.fromkeys(topic_ids)}


def group_borrows(root: Path, rows: List[Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Which joined member lends its bio / photo; without the identity stage, none is borrowed."""
    fn = _owner("group_borrows")
    return fn(root, rows) if fn is not None else ({}, {})


def insights_from_gi(
    artifact: Any,
    *,
    limit: Optional[int] = None,
    unattributed_fallback: bool = False,
    people: Any = None,
) -> List[Any]:
    """An episode's insights as its surfaces show them; without an insight stage, none."""
    fn = _owner("insights_from_gi")
    if fn is None:
        return []
    out: List[Any] = fn(
        artifact, limit=limit, unattributed_fallback=unattributed_fallback, people=people
    )
    return out


def quote_speaker_name(
    artifact: Any, quote_props: Any, spoken_by_id: Any = None, people: Any = None
) -> Optional[str]:
    """Who a quote names as its speaker; without an insight stage, nobody."""
    fn = _owner("quote_speaker_name")
    return fn(artifact, quote_props, spoken_by_id, people) if fn is not None else None


def served_id_map(root: Path) -> Dict[str, str]:
    """The identity map the server applies; without the identity stage, no joins."""
    fn = _owner("served_id_map")
    return fn(root) if fn is not None else {}


def bridge_node_episodes_installed() -> bool:
    """Whether a stage answers :func:`bridge_node_episodes` (else callers use the KG index)."""
    return _owner("bridge_node_episodes") is not None


def bridge_node_episodes(
    root: str, anchor: str, node_id: str, *, max_episodes: Optional[int] = None
) -> NodeEpisodes:
    """Episodes whose bridge lists *node_id*; without the cross-layer stage, the id as given and
    none."""
    fn = _owner("bridge_node_episodes")
    if fn is None:
        return node_id, [], False, None
    out: NodeEpisodes = fn(root, anchor, node_id, max_episodes=max_episodes)
    return out


def lift_transcript_hits(
    rows: List[Dict[str, Any]],
    corpus_root: Path,
    gi_paths: Mapping[str, Path],
    *,
    visible_for: Optional[Callable[[str], Callable[[str], bool]]] = None,
    people: Any = None,
    gi_for: Optional[Callable[[str], Optional[Mapping[str, Any]]]] = None,
) -> None:
    """Lift transcript hits to the insights that quote them; without an insight stage, none are.
    ``gi_for`` is the episode's GI view where it is held as rows, handed to the owner only when
    given (an owner that predates it does not take it)."""
    fn = _owner("lift_transcript_hits")
    if fn is None:
        return
    extra = {} if gi_for is None else {"gi_for": gi_for}
    fn(rows, corpus_root, gi_paths, visible_for=visible_for, people=people, **extra)


def graph_artifacts(
    corpus_dir: Path, *, validate: bool = False
) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Graph layers beyond KG, in ingest order and streamed (never held together); without an
    insight stage, none (the graph is KG)."""
    fn = _owner("graph_artifacts")
    if fn is None:
        return ()
    from .grounded_insights_view import gi_read_view

    out: Iterable[Tuple[str, Dict[str, Any]]] = (
        (source, gi_read_view(data) if source == "gi" else data)
        for source, data in fn(corpus_dir, validate=validate)
    )
    return out


def has_graph_layers() -> bool:
    """Whether a stage owns :func:`graph_artifacts` (the GI layer): served from rows, a graph built
    over some items reads that layer itself, from the same rows the owner reads."""
    return _owner("graph_artifacts") is not None


def host_variants(a: str, b: str) -> bool:
    """Whether two host spellings name one person; without the identity stage, never."""
    fn = _owner("host_variants")
    return bool(fn(a, b)) if fn is not None else False


def builtin_routers() -> Sequence[Any]:
    """The in-tree stage routers (``RouterMount``), mounted like an extension's, before them."""
    from .builtin_read_hooks import ROUTERS

    return ROUTERS()


__all__ = [
    "ReadHooks",
    "NodeEpisodes",
    "ad_reads",
    "bridge_node_episodes",
    "builtin_routers",
    "entity_id_map",
    "gi_integrity",
    "graph_artifacts",
    "group_borrows",
    "has_graph_layers",
    "host_variants",
    "insights_from_gi",
    "lift_transcript_hits",
    "looks_like_publisher",
    "quote_speaker_name",
    "segment_speaker",
    "served_id_map",
    "topic_perspectives",
    "topics_perspectives_each",
    "unidentified_label",
]
