"""Content types and transports: what an item is, and how its source lists new ones (ADR-177).

A **content type** names its id scheme, its stage profile (which stages run for it), its prompt
profile and its viewer card kind. A **transport** lists the new items of a source and owns what
that takes: its cursor, its request headers and its per-host rate limit.

Podcast is the first, built-in type, over RSS enclosures; its path is ``run_pipeline``, unchanged.
Installed extensions add types and transports through ``Extension.content_types`` and
``Extension.transports``; a name registered twice is refused when the registry loads.

``run_source`` is the one dispatch point both multi-feed loops (``cli``, ``service``) call per
source: ``run_pipeline`` for a podcast, the text-in entry point for a type whose items arrive as
text.

Podcast metadata carries no ``content_type`` field until R3b (ADR-178): an absent field reads as a
podcast episode. Shared reads (the catalog builders, the search indexer's walk) take only podcast
episodes unless a caller asks for other types, so a surface sees a new type only when it opts in
(ADR-177 decision 8).
"""

from __future__ import annotations

import hashlib
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from podcast_scraper.utils.canonical_url import canonical_url

logger = logging.getLogger(__name__)

PODCAST_EPISODE = "podcast_episode"
RSS_ENCLOSURE = "rss_enclosure"

#: The default for every shared read: podcast episodes only.
PODCAST_ONLY: FrozenSet[str] = frozenset({PODCAST_EPISODE})


def item_content_type(doc: Any) -> str:
    """The type a metadata document declares; none declared means a podcast episode."""
    if isinstance(doc, dict):
        declared = doc.get("content_type")
        if isinstance(declared, str) and declared.strip():
            return declared.strip()
    return PODCAST_EPISODE


def is_wanted(doc: Any, content_types: Collection[str]) -> bool:
    """Whether a reader that takes ``content_types`` reads this document."""
    return item_content_type(doc) in content_types


def asks_other_types(content_types: Collection[str]) -> bool:
    """Whether a reader taking ``content_types`` must also walk ``sources/``, where every type but
    podcasts lives (RFC-134 §5)."""
    return any(t != PODCAST_EPISODE for t in content_types)


#: Stage names a profile can list. A podcast's profile lists none, which runs every stage.
TRANSLATION = "translation"
SUMMARY = "summary"
GI = "gi"
KG = "kg"
AD_CLEANING = "ad_cleaning"
STAGES: FrozenSet[str] = frozenset({TRANSLATION, SUMMARY, GI, KG, AD_CLEANING})

#: The kind of source of a type that exists only in tests. Every other kind of source is declared
#: as data, by the platform for its own types and by a module for the type it brings
#: (:func:`source_kinds`).
TEST_SOURCE_KIND = "test"


class RegistryError(ValueError):
    """A content type or transport registered twice, a type naming an unknown transport or source
    kind, or a profile naming an unknown stage."""


@dataclass(frozen=True)
class StageProfile:
    """The stages a type runs. ``stages`` of ``None`` is the full podcast pipeline."""

    name: str
    stages: Optional[FrozenSet[str]] = None

    def __post_init__(self) -> None:
        unknown = (self.stages or frozenset()) - STAGES
        if unknown:
            raise RegistryError(
                f"stage profile {self.name!r} names unknown stages {sorted(unknown)}"
            )

    def runs(self, stage: str) -> bool:
        """True when this profile runs ``stage`` (the full pipeline runs every stage)."""
        return self.stages is None or stage in self.stages


#: The document kinds the built-in types use (``documents.kind``): a podcast's transcript and a
#: news article's body. An extension's type declares its own (:attr:`ContentType.document_kinds`).
TRANSCRIPT = "transcript"
ARTICLE = "article"

#: A type's text (:attr:`ContentType.text_shape`): ``timed`` is spoken, cut into timed segments
#: with speakers (a transcript); ``written`` is untimed, cut into paragraphs (an article's body).
TIMED = "timed"
WRITTEN = "written"
TEXT_SHAPES: FrozenSet[str] = frozenset({TIMED, WRITTEN})


@dataclass(frozen=True)
class IndexSpec:
    """What of a type's items the search index holds (#2835): the document kinds cut into
    passages, and whether its items are search hits. Every type's topics get vectors whatever it
    says (ADR-185); a stored document is not permission to index it (ADR-179)."""

    document_kinds: Tuple[str, ...] = ()
    searchable: bool = False
    #: The type's part of the rows index build: ``(run) -> None``, with ``run`` the build's
    #: ``search.two_tier_rows.IndexRun`` (``run.content_type`` is this type's name). The build
    #: calls each registered type's part once, in registry order, then sweeps the vectors no part
    #: kept. ``None``: no part writes the type's items yet, so they are not indexed. A part
    #: imports what it needs inside its body, as an extension's hooks do.
    part: Optional[Callable[[Any], None]] = None


def indexed_types() -> Tuple["ContentType", ...]:
    """The registered types the rows index build calls, in registry order (built-in first): each
    that declares an ``index_spec`` with a ``part`` (#2835)."""
    return tuple(
        t for t in registry()[0].values() if t.index_spec is not None and t.index_spec.part
    )


def written_index_part(run: Any) -> None:
    """The part a written type declares to be indexed (``IndexSpec(part=written_index_part)``):
    its passages and topics in tables of their own (``search.written_index``, #2835 WP6b)."""
    from .search.written_index import index_written_items

    index_written_items(run)


def _podcast_index_part(run: Any) -> None:
    from .search.two_tier_rows import index_podcast_items

    index_podcast_items(run)


@dataclass(frozen=True)
class SourceTerms:
    """What a source says of the use of its items, as somebody read it."""

    name: str
    licence: str
    url: str = ""


@dataclass(frozen=True)
class ContentType:
    """One kind of item: its id scheme, stage profile, prompt profile and viewer card kind."""

    name: str
    #: ``episode`` for podcast ids, which never change (T-8); ``item`` for new types.
    id_scheme: str
    stage_profile: StageProfile
    #: The transport a source of this type uses when it names none.
    default_transport: str
    #: A prompt-name prefix or directory for this type's prompts (``None``: the stage's own).
    prompt_profile: Optional[str] = None
    card_kind: str = ""
    #: The item's stable identity, from which :func:`item_id` mints its id (``None``: the
    #: transport's own id). A URL-identified type returns :func:`url_identity` of its normalised
    #: canonical URL, so one item over two transports is one item.
    identity: Optional[Callable[[SourceItem], str]] = None
    #: What kind of source its items come from, one of :func:`source_kinds` (T-1 keeps it apart
    #: from the item noun, ``name``). KG 3.0 records it on the ``Source`` node.
    source_kind: str = ""
    #: The type's own step for an item its transport listed as a URL only (ADR-177 decision 2):
    #: ``(item, source) -> item with its text``, or ``None`` to skip it (``None``: such items are
    #: skipped), or a :class:`NotFetched` saying why and whether a later run may succeed. News
    #: fetches and extracts the page here.
    fetch_body: Optional[Callable[["SourceItem", Any], "FetchedBody"]] = None
    #: The item's metadata document as the type's contract has it, from the document the shared
    #: metadata stage built and the item's context (``None``: that document with ``content_type``
    #: first).
    shape_metadata: Optional[Callable[[Dict[str, Any], "ItemContext"], Dict[str, Any]]] = None
    #: The type's own nodes and edges added to an item's KG 3.0 artifact before it is validated
    #: (``None``: the artifact as extraction built it). News adds its publisher and bylines.
    kg_extend: Optional[Callable[[Dict[str, Any], "ItemContext"], Dict[str, Any]]] = None
    #: A stored item as its transport would list it again, from its metadata document and its
    #: stored body: what ``rederive_only`` re-runs the stages on, so no source is fetched
    #: (``None``: the item's title and URL only).
    restore_item: Optional[Callable[[Dict[str, Any], str], "SourceItem"]] = None
    #: ``(item, stage) -> reason`` when the type's own rule skips a stage its profile runs, for
    #: this item, else ``None`` (``None`` hook: the profile decides). The reason is recorded in
    #: the item's processing manifest. News skips the summary of a teaser or video, and every
    #: enrichment stage of an article not in English while its source's translation is off.
    stage_skip_reason: Optional[Callable[["ItemContext", str], Optional[str]]] = None
    #: ``(written metadata document, listed item) -> the document updated``, or ``None`` when
    #: nothing changes: what an item already written takes from a later listing of it by another
    #: source (``None`` hook: nothing). News adds the listing's transport id.
    also_listed: Optional[Callable[[Dict[str, Any], "SourceItem"], Optional[Dict[str, Any]]]] = None
    #: ``(item's KG document) -> scope id`` within which the identity build's same-scope rule
    #: joins spelling variants, ``None`` when the item has none (RFC-139 §2, ADR-186 decision 2):
    #: podcasts the show, news the publisher. ``None`` hook: the type's items have no scope, so
    #: their people join others only through the reviewed lists (ADR-187).
    join_scope: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None
    #: What one item of this type counts in forming and sustaining themes and storylines, one rule
    #: for every type (RFC-139 §4, O2; ADR-185 decision 6). An episode counts 1.
    group_weight: float = 1.0
    #: ``(item's metadata document) -> whether a surface may show it``, over files (rows carry the
    #: answer in ``served``). ``None`` hook: every item is shown. News leaves out an item marked
    #: ``serveable: none`` or unusable, or whose text is not worth showing (``news_items``).
    is_shown: Optional[Callable[[Dict[str, Any]], bool]] = None
    #: ``(corpus root, viewer) -> [(item id, KG artifact)]``: each item of this type outside the
    #: catalog that the viewer may see, its artifact's ``nodes`` as a KG file holds them, the
    #: type's own exclusions applied (news: an article's own publisher). What the entity readers
    #: read for a type the catalog does not hold (RFC-139 §4, ADR-185); ``None`` hook: the catalog
    #: reads the type, or it contributes no appearances.
    entity_items: Optional[Callable[[Any, Any], Sequence[Tuple[str, Dict[str, Any]]]]] = None
    #: ``(connection, written ids, item id -> nodes, viewer) -> [(item id, KG artifact)]``:
    #: :attr:`entity_items` of the items naming those ids' groups only, each with the nodes given,
    #: read from rows; what the keyed entity reads read (``kg_index.kg_entity_ids_among``). A type
    #: with ``entity_items`` and no keyed hook cannot be read keyed, and the keyed reads say so.
    entity_items_naming: Optional[
        Callable[[Any, Any, Any, Any], Sequence[Tuple[str, Dict[str, Any]]]]
    ] = None
    #: The type's documents (#2830, ADR-190). ``text_shape``: :data:`TIMED` or :data:`WRITTEN`,
    #: how a document is cut and read (``""``: the type holds no text documents).
    #: ``document_kinds``: the ``documents.kind`` values its items use, the first the one its
    #: insights quote; the corpus refuses any other. ``keeps_versions``: whether a changed body is
    #: a new version superseding the old (news) or replaces it in place (podcast); ``None`` states
    #: no policy, and the corpus writes none of its documents.
    text_shape: str = ""
    document_kinds: Tuple[str, ...] = ()
    keeps_versions: Optional[bool] = None
    #: Whether the item's grounded insights are served (``intents.gi_content_types``): a reading
    #: rule, apart from whether its profile runs the GI stage (news serves what it is given).
    serves_gi: bool = False
    #: ``(connection, item id) -> the natural id of the entity its written text is attributed to``
    #: (an author, issuer or publisher; Common #217): a written item's quotes have no speaker.
    #: ``None``: none, or the type's text is timed and its segments name their speakers.
    attribution: Optional[Callable[[Any, int], Optional[str]]] = None
    #: What the search index holds of its items (#2835); ``None``: only its topics' vectors.
    index_spec: Optional[IndexSpec] = None
    #: The document kinds GI extracts from, in order (Common #220: the type names the parts GI
    #: reads). ``None``: the item's primary text, as before.
    gi_reads: Optional[Tuple[str, ...]] = None
    #: The most insights GI keeps for one item of this type, in place of the run's ceiling
    #: (Common #220). ``None``: the run's ceiling, as before.
    gi_max_insights: Optional[int] = None
    #: Whether Studio lists the type's items: its artifact listing and graph, node expansion,
    #: library and digest (#2849). Declared, never inferred. It names Studio's listing only: the
    #: Player's catalog stays podcasts (``catalog_cache.CATALOG_TYPES``), and the entity readers
    #: still read this type through :attr:`entity_items`.
    catalogued: bool = False
    #: Whether Studio may show the stored text of the type's items. A stored document is not
    #: permission to serve it (ADR-179): off unless the type says so, and news never says so.
    shows_text: bool = False
    #: The type's plural name on screen (``""``: derived from ``name``, :func:`type_label`).
    label: str = ""
    #: What the source of an item says of its use, by the source's title, for the item's details:
    #: the counterpart of a feed's licence tag. None: the type knows none.
    terms_of: Optional[Callable[[Optional[str]], Optional["SourceTerms"]]] = None
    #: The public number under which a dataset may state the same item, from the address it was
    #: published at, as ``(scheme, value)``: the item's details then lead to that thing.
    catalogue_number: Optional[Callable[[str], Tuple[str, str]]] = None

    def __post_init__(self) -> None:
        if self.text_shape and self.text_shape not in TEXT_SHAPES:
            raise RegistryError(
                f"content type {self.name!r}: text_shape {self.text_shape!r} is not one of "
                f"{sorted(TEXT_SHAPES)}"
            )
        if bool(self.document_kinds) != bool(self.text_shape):
            raise RegistryError(
                f"content type {self.name!r}: document_kinds and text_shape are declared together"
            )
        if len(set(self.document_kinds)) != len(self.document_kinds):
            raise RegistryError(f"content type {self.name!r}: a document kind is named twice")
        if self.shows_text and not self.document_kinds:
            raise RegistryError(f"content type {self.name!r}: shows_text with no document kind")
        if self.serves_gi and not self.document_kinds:
            raise RegistryError(f"content type {self.name!r}: serves_gi with no document kind")
        if self.attribution is not None and self.text_shape != WRITTEN:
            raise RegistryError(
                f"content type {self.name!r}: attribution is for written text; a timed type's "
                "segments name their speakers"
            )
        spec = self.index_spec
        if spec is not None and not set(spec.document_kinds) <= set(self.document_kinds):
            raise RegistryError(
                f"content type {self.name!r}: index_spec names document kinds it does not declare"
            )
        if self.gi_reads is not None and (
            not self.gi_reads
            or len(set(self.gi_reads)) != len(self.gi_reads)
            or not set(self.gi_reads) <= set(self.document_kinds)
        ):
            raise RegistryError(
                f"content type {self.name!r}: gi_reads names no kind, a kind twice, or a kind "
                "it does not declare"
            )
        if self.gi_max_insights is not None and (
            isinstance(self.gi_max_insights, bool) or self.gi_max_insights < 1
        ):
            raise RegistryError(f"content type {self.name!r}: gi_max_insights is below 1")


@dataclass(frozen=True)
class SourceItem:
    """One new item a transport listed: the transport's own id for it, and its text or a URL to
    fetch. Its times go in ``metadata`` as ``published_at``, ``filed_at``, ``period_start``,
    ``period_end`` and ``observed_at`` (ontology v3)."""

    item_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    text: Optional[str] = None
    url: Optional[str] = None
    #: What was fetched to get ``text`` (a page's HTML, an API's JSON record), kept beside the body
    #: as its raw cache (RFC-134 §5), with ``raw_suffix`` as its file suffix.
    raw: Optional[str] = None
    raw_suffix: str = ".html"
    #: The item's value in its transport's cursor (``None``: undated, listed every run). The run
    #: never moves the cursor to or past an item that did not write (``workflow.text_in``).
    cursor: Optional[str] = None


@dataclass(frozen=True)
class NotFetched:
    """Why a type's ``fetch_body`` gave no text for an item. ``transient``: a later run may
    succeed (the shared downloader's :func:`~podcast_scraper.rss.downloader.is_transient_failure`
    of the page's status, or a robots.txt that could not be read), so the item waits and its
    source's cursor stays below it; else it is skipped for good (a 404, robots.txt refusing it,
    no text on the page)."""

    reason: str
    transient: bool


#: What ``fetch_body`` returns: the item with its text, ``None`` (skipped) or :class:`NotFetched`.
FetchedBody = Union[SourceItem, NotFetched, None]


#: ``(source, cursor) -> (items, next_cursor)``: the new items after ``cursor``.
ListItems = Callable[[Any, Optional[str]], Tuple[List[SourceItem], Optional[str]]]


def _as_is(value: str) -> Any:
    return value


ReportListing = Callable[[Any, Optional[str], Optional[str], int, int], None]


@dataclass(frozen=True)
class Transport:
    """How a source's new items are listed. ``list_items`` of ``None``: the type's own runner
    fetches them (podcast: ``run_pipeline`` reads the feed itself)."""

    name: str
    list_items: Optional[ListItems] = None
    request_headers: Mapping[str, str] = field(default_factory=dict)
    #: Minimum seconds between two requests to one host (0: the run's own pacing).
    min_host_interval_s: float = 0.0
    #: How two of this transport's cursor values compare (an epoch second as a number, not text).
    cursor_key: Callable[[str], Any] = _as_is
    #: The most items one run fetches for a source, counting only items not yet written (``None``:
    #: no cap). The transport lists every new item; the run applies the cap.
    max_items: Optional[Callable[[Any], int]] = None
    #: ``(source, cursor_before, cursor_after, waiting, taken)`` after a run: ``waiting`` new
    #: items listed, ``taken`` of them within the cap (news: ``news.listing.report_run``).
    report_listing: Optional[ReportListing] = None


def _show_scope(kg: Dict[str, Any]) -> Optional[str]:
    """A podcast episode's join scope: its show, from the KG's item node, ``Episode`` in KG 2.x
    (``podcast_id``) and ``ContentItem`` in KG 3.0 (``feed_id``), whichever the KG is in: the
    field the identity build has always read, ``entity_clusters.candidates_from_items``."""
    for node in kg.get("nodes") or []:
        if isinstance(node, dict) and node.get("type") in ("Episode", "ContentItem"):
            props = node.get("properties") or {}
            return str(props.get("podcast_id") or props.get("feed_id") or "") or None
    return None


PODCAST = ContentType(
    name=PODCAST_EPISODE,
    id_scheme="episode",
    stage_profile=StageProfile(name="podcast"),
    default_transport=RSS_ENCLOSURE,
    card_kind="episode",
    label="Podcasts",
    source_kind="podcast",
    join_scope=_show_scope,
    text_shape=TIMED,
    document_kinds=(TRANSCRIPT,),
    keeps_versions=False,
    serves_gi=True,
    index_spec=IndexSpec(document_kinds=(TRANSCRIPT,), searchable=True, part=_podcast_index_part),
)
BUILTIN_TYPES: Tuple[ContentType, ...] = (PODCAST,)
BUILTIN_TRANSPORTS: Tuple[Transport, ...] = (Transport(name=RSS_ENCLOSURE),)


class UnknownContentType(KeyError):
    """A source names a content type nothing registered."""


class NoTextRunner(RuntimeError):
    """A text source's transport lists no items itself, so the text-in entry point cannot run it."""


@dataclass(frozen=True)
class ItemContext:
    """The item a processing job is about: its type, id and body file (ADR-177 decision 7).

    A podcast job carries none and reads as :data:`PODCAST_ITEM`. Hooks gain no type argument:
    one that needs the type reads :func:`current_item` while the job is processed.
    """

    content_type: ContentType
    item_id: Optional[str] = None
    body_path: Optional[str] = None
    #: The item's source (``source:`` id from :func:`source_id`) and the transport that listed it.
    source_id: Optional[str] = None
    transport: Optional[str] = None
    #: The source's own URL (its feeds.spec entry's), from which ``source_id`` is minted.
    source_url: Optional[str] = None
    #: The item's times by ontology v3 name (``published_at``, ...), ISO 8601; absent when unknown.
    times: Mapping[str, str] = field(default_factory=dict)
    #: The item's own fields as its transport and its type's fetch gave them, and the body's hash
    #: (``body_sha256``); the type's ``shape_metadata`` reads them.
    fields: Mapping[str, Any] = field(default_factory=dict)


PODCAST_ITEM = ItemContext(content_type=PODCAST)

_CURRENT_ITEM: ContextVar[ItemContext] = ContextVar("current_item", default=PODCAST_ITEM)


def current_item() -> ItemContext:
    """The item being processed on this thread; a podcast when no job set one."""
    return _CURRENT_ITEM.get()


def url_identity(url: str) -> str:
    """A URL-identified item's or source's identity: the first 20 hex characters of the sha256 of
    its canonical URL (ontology v3; the rules in ``utils.canonical_url``), so one page reached by
    two forms of its URL is one id. Raises ``ValueError`` for a URL that is not absolute."""
    return hashlib.sha256(canonical_url(url).encode("utf-8")).hexdigest()[:20]


def item_id(ctype: ContentType, item: SourceItem) -> str:
    """The item's id, ``item:{type}:{identity}``: minted by its type, never by the transport."""
    key = ctype.identity(item) if ctype.identity is not None else item.item_id
    if not key:
        raise ValueError(f"{ctype.name}: an item has no identity (transport id {item.item_id!r})")
    return f"item:{ctype.name}:{key}"


def source_id(ctype: ContentType, source_url: str) -> str:
    """A non-podcast source's id, ``source:{url_identity(url)}``: minted by its type from the
    source's URL (podcasts keep ``podcast:{slug}``)."""
    if not source_url:
        raise ValueError(f"{ctype.name}: a source has no URL to mint its id from")
    return f"source:{url_identity(source_url)}"


#: The stages that derive from an item's text: an item its source marks not minable runs none.
ENRICHMENT_STAGES: FrozenSet[str] = frozenset({TRANSLATION, SUMMARY, GI, KG})


def runs_for_item(item: "ItemContext", stage: str) -> bool:
    """True when ``item`` runs ``stage``: its type's profile runs it, and, for an enrichment stage,
    its source lets it be mined (``mineable`` is not ``False``; ontology v3 "Rights, per item"),
    and its type's own rule does not skip it (:func:`stage_skip_reason`)."""
    ctype = item.content_type
    if not ctype.stage_profile.runs(stage):
        return False
    if stage in ENRICHMENT_STAGES and item.fields.get("mineable") is False:
        return False
    return stage_skip_reason(item, stage) is None


def stage_skip_reason(item: "ItemContext", stage: str) -> Optional[str]:
    """Why the item's type skips ``stage`` for this item (``stage_skip_reason``), or ``None``."""
    hook = item.content_type.stage_skip_reason
    return hook(item, stage) if hook is not None else None


def stage_runs(stage: str) -> bool:
    """True when the current item runs ``stage`` (always, for a podcast)."""
    return runs_for_item(current_item(), stage)


@contextmanager
def processing_item(item: Optional[ItemContext]) -> Iterator[ItemContext]:
    """Make ``item`` the current item for the block (``None``: a podcast, as before)."""
    ctx = item or PODCAST_ITEM
    token = _CURRENT_ITEM.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT_ITEM.reset(token)


def _merge(builtins: Sequence[Any], extra: Sequence[Any], what: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in [*builtins, *extra]:
        if item.name in out:
            raise RegistryError(f"{what} {item.name!r} is registered twice")
        out[item.name] = item
    return out


def _from_extensions() -> Tuple[List[ContentType], List[Transport]]:
    from .extensions import load_extensions

    types: List[ContentType] = []
    transports: List[Transport] = []
    for ext in load_extensions():
        types.extend(ext.content_types())
        transports.extend(ext.transports())
    return types, transports


def _public_builtins() -> Tuple[List[ContentType], List[Transport]]:
    """Public's built-in type after podcast: news (ADR-177 decision 5). Imported here, not at
    module load, because the package imports this module. A vertical's own type, such as the
    security module's threat analysis, comes through the extension interface."""
    from . import news

    return [*news.TYPES], [*news.TRANSPORTS]


def installed_types() -> List[ContentType]:
    """Every content type of this installation as its module declares it, before any check."""
    return [*BUILTIN_TYPES, *_public_builtins()[0], *_from_extensions()[0]]


@dataclass(frozen=True)
class DeclaredKinds:
    """The kinds of source that are declared, and what could not be read while asking."""

    names: FrozenSet[str]
    #: The ontology in the database could not be read: it may declare kinds nobody sees now.
    ontology_fault: str = ""
    #: The extensions whose own ontology file could not be read, each with why.
    file_faults: Mapping[str, str] = field(default_factory=dict)


#: The extensions the files were read for, and what the files say (:func:`_kinds_in_files`).
_in_files: Optional[Tuple[Tuple[Any, ...], FrozenSet[str], Dict[str, str]]] = None


def _kinds_in_files() -> Tuple[FrozenSet[str], Dict[str, str]]:
    """What the files of this installation declare: the platform's own kinds and every installed
    module's, and the extensions whose file could not be read. Read once for a set of installed
    extensions; the extensions themselves are held, so that no other set is taken for it."""
    global _in_files
    from podcast_scraper import ontology
    from podcast_scraper.extensions import load_extensions

    installed = tuple(load_extensions())
    kept = _in_files
    if (
        kept is not None
        and len(kept[0]) == len(installed)
        and all(a is b for a, b in zip(kept[0], installed))
    ):
        return kept[1], kept[2]
    found = {k.name for module in ontology.shipped() for k in module.source_kinds}
    faults: Dict[str, str] = {}
    for extension in installed:
        for path in getattr(extension, "ontology", ()):
            try:
                found |= {k.name for k in ontology.read(Path(path)).source_kinds}
            except Exception as exc:  # noqa: BLE001 - one module's fault is not the others'
                faults[extension.name] = f"its ontology file could not be read ({exc})"
    _in_files = (installed, frozenset(found), faults)
    return frozenset(found), faults


def declared_source_kinds(held: Any = None) -> DeclaredKinds:
    """The kinds of source that are declared.

    They are data, declared in a module's part of the ontology. Two things say which there are,
    and a kind that either declares is there:

    - the ontology in the database (``held``: that ontology, or the one this process reads): a
      module that a person loaded declares a kind as a shipped one does;
    - the files of what is installed: the platform's own kinds and every installed module's.
      Installed code stands whatever the database holds, so a database that was filled by an
      earlier build, or not yet, does not stop a type that this build brings."""
    in_files, file_faults = _kinds_in_files()
    found = {TEST_SOURCE_KIND, *in_files}
    ontology_fault = ""
    if held is None:
        from podcast_scraper import ontology
        from podcast_scraper.knowledge_types import registry as read_ontology

        try:
            held = read_ontology()
            # Only the database may declare a kind that no installed file does.
            ontology_fault = ontology.database_fault() or ""
        except Exception as exc:  # noqa: BLE001 - the types of installed code go on without it
            ontology_fault = f"the ontology could not be read ({str(exc) or type(exc).__name__})"
    if held is not None:
        found |= set(held.source_kinds)
    return DeclaredKinds(frozenset(found), ontology_fault, file_faults)


def source_kinds() -> FrozenSet[str]:
    """The kinds of source there are (:func:`declared_source_kinds`)."""
    return declared_source_kinds().names


def registry() -> Tuple[Dict[str, ContentType], Dict[str, Transport]]:
    """Every registered type and transport, built-in first; refuses duplicates, a type whose
    default transport nothing registered, and a type whose kind of source nobody declares.

    A type is left out, and the fault logged, where nobody can say that its kind is undeclared:
    the extension that brings it has an ontology file that could not be read, or the ontology in
    the database, which may declare the kind, could not be read. The other types go on."""
    from .extensions import load_extensions

    ext_types, ext_transports = _from_extensions()
    pub_types, pub_transports = _public_builtins()
    types: Dict[str, ContentType] = _merge([*BUILTIN_TYPES, *pub_types], ext_types, "content type")
    transports: Dict[str, Transport] = _merge(
        [*BUILTIN_TRANSPORTS, *pub_transports], ext_transports, "transport"
    )
    known = declared_source_kinds()
    brought_by: Optional[Dict[str, str]] = None
    for t in list(types.values()):
        if t.default_transport not in transports:
            raise RegistryError(
                f"content type {t.name!r} names transport {t.default_transport!r}, "
                "which nothing registers"
            )
        if t.source_kind in known.names:
            continue
        if brought_by is None:
            brought_by = {x.name: e.name for e in load_extensions() for x in e.content_types()}
        why = known.file_faults.get(brought_by.get(t.name, "")) or known.ontology_fault
        if why:
            logger.error(
                "content type %r is left out: its kind of source %r is not known, and %s",
                t.name,
                t.source_kind,
                why,
            )
            del types[t.name]
            continue
        raise RegistryError(
            f"content type {t.name!r}: nobody declares the kind of source "
            f"{t.source_kind!r}; there are {sorted(known.names)}. A module declares its own in "
            "its part of the ontology (`source_kinds`)"
        )
    return types, transports


def entity_types() -> FrozenSet[str]:
    """Every registered type: what the identity build and the entity reader read (RFC-139 §2,
    ADR-186 decision 1). A new type is read with no change to their code."""
    return frozenset(registry()[0])


def shown_types(*, news: bool) -> FrozenSet[str]:
    """The registered types a listener's Show news setting shows: every one, or with it off every
    one but those of the news source kind. A setting filters what is shown, never what exists
    (RFC-139 §6, ADR-188); a deployment without news passes its flag here the same way."""
    return frozenset(n for n, t in registry()[0].items() if news or t.source_kind != "news")


def join_scope(kg: Dict[str, Any]) -> Optional[str]:
    """The item's join scope, by its own type's declaration; ``None`` for a type that declares
    none or is not registered."""
    ctype = registry()[0].get(item_content_type(kg))
    if ctype is None or ctype.join_scope is None:
        return None
    return ctype.join_scope(kg)


def is_shown(metadata: Dict[str, Any]) -> bool:
    """Whether a surface may show the item whose metadata document this is, by its own type's
    rule; an unregistered type's item is not shown."""
    ctype = registry()[0].get(item_content_type(metadata))
    if ctype is None:
        return False
    return ctype.is_shown is None or ctype.is_shown(metadata)


def catalogued_types() -> Tuple[str, ...]:
    """The registered types other than podcasts that declare :attr:`ContentType.catalogued`."""
    return tuple(n for n, t in registry()[0].items() if t.catalogued and n != PODCAST_EPISODE)


def type_label(name: str) -> str:
    """The plural name ``name``'s items have on screen: its declared label, else one derived from
    the name (a type nothing registers included)."""
    ctype = registry()[0].get(name)
    if ctype is not None and ctype.label:
        return ctype.label
    return name.replace("_", " ").capitalize()


def document_kinds() -> FrozenSet[str]:
    """Every document kind a registered type declares: what the corpus accepts (#2830)."""
    return frozenset(k for t in registry()[0].values() for k in t.document_kinds)


def gi_content_types() -> Tuple[str, ...]:
    """The registered types whose grounded insights are served, built-in first, by their
    :attr:`ContentType.serves_gi` (Common #220)."""
    return tuple(n for n, t in registry()[0].items() if t.serves_gi)


def attributed_entity(conn: Any, name: str, item_id: int) -> Optional[str]:
    """The written id of the entity an item of type ``name`` is attributed to, by its type's
    :attr:`ContentType.attribution` (#2830); ``None`` for a type nothing registers, one with no
    hook, or an item the hook names nobody for."""
    ctype = registry()[0].get(name)
    if ctype is None or ctype.attribution is None:
        return None
    return ctype.attribution(conn, item_id)


def content_type(name: Optional[str]) -> ContentType:
    """The registered type ``name``; ``None`` (a source or item that names none) is a podcast."""
    types, _ = registry()
    key = name or PODCAST_EPISODE
    if key not in types:
        raise UnknownContentType(key)
    return types[key]


def run_source(
    cfg: Any,
    entry: Any = None,
    *,
    run_pipeline_fn: Optional[Callable[[Any], Tuple[int, str]]] = None,
) -> Tuple[int, str]:
    """Run one source: ``run_pipeline`` for a podcast, the text-in entry point otherwise.

    ``entry`` is the source's ``RssFeedEntry`` (``None`` for a single-feed run, a podcast).
    ``run_pipeline_fn`` lets the CLI keep its injected runner.
    """
    ctype = content_type(getattr(entry, "content_type", None))
    if ctype.name == PODCAST_EPISODE:
        if run_pipeline_fn is None:
            from . import workflow

            run_pipeline_fn = workflow.run_pipeline
        return run_pipeline_fn(cfg)
    _, transports = registry()
    transport_name = getattr(entry, "transport", None) or ctype.default_transport
    if transport_name not in transports:
        raise RegistryError(f"source names transport {transport_name!r}, which nothing registers")
    from .workflow.text_in import run_text_source

    return run_text_source(cfg, entry, ctype, transports[transport_name])


__all__ = [
    "AD_CLEANING",
    "BUILTIN_TRANSPORTS",
    "BUILTIN_TYPES",
    "ContentType",
    "GI",
    "ItemContext",
    "KG",
    "ListItems",
    "NoTextRunner",
    "PODCAST",
    "PODCAST_EPISODE",
    "PODCAST_ITEM",
    "PODCAST_ONLY",
    "RSS_ENCLOSURE",
    "RegistryError",
    "source_kinds",
    "TEST_SOURCE_KIND",
    "STAGES",
    "SUMMARY",
    "SourceItem",
    "NotFetched",
    "FetchedBody",
    "StageProfile",
    "TRANSLATION",
    "Transport",
    "UnknownContentType",
    "content_type",
    "current_item",
    "is_wanted",
    "item_content_type",
    "item_id",
    "processing_item",
    "registry",
    "run_source",
    "source_id",
    "stage_runs",
    "url_identity",
]
