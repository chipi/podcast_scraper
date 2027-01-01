"""Installed extensions: how packages add to the platform (ADR-168 decision 4).

A package that wants to add routes or take part in account
deletion publishes an :class:`Extension` under the ``podcast_scraper.extensions`` entry-point group;
the server and the account-deletion path read :func:`load_extensions` and act on what they find.
Absent package, absent feature — the platform runs, tests and deploys without any of them.

An extension module must import with the platform's core dependencies only: the pipeline image
has no web stack, and enrichment loads extensions too. So routers are a callable the server invokes,
and hooks import what they need inside their own bodies.

Extensions that live in this tree are listed in ``_IN_TREE``: the vocabularies of reference
knowledge that ship with the platform. The private packages left it (ADR-170). Each is optional: a
module that is not there is skipped. An
extension found both in-tree and through an entry point is loaded once, by name, and the installed
package wins (ADR-168 decision 6).
"""

from __future__ import annotations

import contextvars
import importlib
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence, Tuple, TYPE_CHECKING

from podcast_scraper.identity import evidence as identity_evidence_schema
from podcast_scraper.utils.reason_text import cap_reason

if TYPE_CHECKING:
    from fastapi import APIRouter

    from podcast_scraper.db.inventory import Claim
    from podcast_scraper.read_hooks import ReadHooks
    from podcast_scraper.search.groupings import TopicGroupings
    from podcast_scraper.server.app_user_store import User
    from podcast_scraper.stage_hooks import PipelineHooks

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "podcast_scraper.extensions"

#: Seconds an ``identity_evidence`` hook may take before it is warned about, and before the
#: identity build that called it fails.
IDENTITY_EVIDENCE_WARN_SECONDS = 60.0
IDENTITY_EVIDENCE_DEADLINE_SECONDS = 300.0

#: Where a router mounts. ``operator`` is the operator read plane (``/api``, full posture only;
#: also the curated public operator plane when ``operator_public`` is set), ``app`` the consumer
#: plane (``/api/app``), ``internal`` the service-to-service plane (``/internal``), ``root`` the
#: app root (well-known documents).
Plane = Literal["operator", "app", "internal", "root"]

_PREFIX: dict[str, str] = {
    "operator": "/api",
    "app": "/api/app",
    "internal": "/internal",
    "root": "",
}

#: ``(data_dir, user) -> {count_name: n}``. Runs before the user's directory is removed; must be
#: idempotent. The counts reach the deletion log and the admin response, never an address or token.
AccountDeletedHook = Callable[[Path, "User"], dict[str, int]]

#: ``(data_dir, user, provider)``. Runs once, right after sign-up creates the account (Google, Apple
#: or email link). An app records its own first-use state here.
AccountCreatedHook = Callable[[Path, "User", str], None]

#: ``(app)``. Runs once while the server app is built, after sign-in and the user data directory
#: are configured and before it serves. Must not raise into startup.
AppConfiguredHook = Callable[[Any], None]

#: ``(app) -> stop | None``. Runs when the server starts serving; must not block or raise. The
#: returned callable, if any, runs at shutdown.
ServerStartedHook = Callable[[Any], "Callable[[], None] | None"]

#: ``(job_name, corpus_root, app)``. Fires a scheduled job of a kind the extension owns.
JobRunner = Callable[[str, Path, Any], None]


@dataclass(frozen=True)
class JobRun:
    """One attempt of a scheduled data job, as the jobs worker hands it to the job (RFC-141 §7).

    ``name`` is the schedule entry's name and ``kind`` the data job it runs: two entries may run
    one kind. ``slot`` is the scheduled time the attempt stands for, in UTC, so a job fetches
    what that time names and a retry fetches the same. ``run_id`` is the attempt's
    ``ingestion_runs.natural_id`` (``job:{name}:{slot}:{attempt}``) and ``first_run_id`` the first
    attempt's. ``record(counts)`` merges counts into the row's ``summary`` under ``counts``.
    ``outcome(key, outcome, detail=None, *, item_id=None)`` records what happened to one unit the
    job handled (a day, a file, an item) as a ``run_item_outcomes`` row on the attempt: ``key``
    names the unit, ``outcome`` is the job's own word (1 to 64 characters, such as ``loaded``),
    ``item_id`` the corpus item when the unit is one. A ``JobRun`` built without it records
    nothing."""

    name: str
    kind: str
    corpus_root: Path
    slot: datetime
    attempt: int
    run_id: str
    first_run_id: str
    record: Callable[[Mapping[str, Any]], None]
    outcome: Callable[..., None] = field(default=lambda *_a, **_k: None)


#: The longest ``JobSkipped`` reason a row keeps (``ingestion_runs.end_reason``, corpus_0044).
SKIP_REASON_MAX = 500


class JobSkipped(Exception):
    """Raised by a data job that ran its check and has nothing to do, or found a precondition
    unmet: the attempt ends ``skipped`` with ``reason`` (cut to :data:`SKIP_REASON_MAX`
    characters), is not retried, and fires no failure event."""

    def __init__(self, reason: str) -> None:
        text = (reason or "").strip()
        if not text:
            raise ValueError("JobSkipped needs a reason")
        super().__init__(text)
        self.reason = text[:SKIP_REASON_MAX]


@dataclass(frozen=True)
class DataJob:
    """A data job the jobs worker runs on its schedule. ``run`` raising fails the attempt; the
    worker then retries up to ``max_attempts`` in all, ``backoff_s`` seconds after each failure.
    ``run`` raising :class:`JobSkipped` ends it ``skipped`` instead, with no retry.
    The job must be idempotent per slot: an attempt after a failure or a restart repeats work."""

    run: Callable[[JobRun], None]
    max_attempts: int = 1
    backoff_s: float = 0.0
    #: The job writes corpus rows through ``pipeline_rw``. A worker on ``jobs_rw`` opens that
    #: engine only when an installed job says so, and refuses it to every job otherwise.
    writes_corpus: bool = False

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("DataJob.max_attempts must be at least 1")
        if self.backoff_s < 0:
            raise ValueError("DataJob.backoff_s must not be negative")


#: ``(data_dir, user_id | None) -> {"entities": [{"kind", "entity_id", "weekly_counts"}]}``: what
#: listeners did with each entity per week (saves, plays, opens, follows). Trending blends it in.
EngagementSeries = Callable[[Path, "str | None", "dict[str, int] | None"], dict[str, Any]]

#: In-tree extension modules, each exposing ``EXTENSION``. The ones that lived here before are
#: installed packages now (ADR-170); these three are the vocabularies of reference knowledge that
#: ship with the platform, registered through the interface as an installed one would be.
_IN_TREE: tuple[str, ...] = (
    "podcast_scraper.modules.security",
    "podcast_scraper.modules.event",
    "podcast_scraper.assets",
)


@dataclass(frozen=True)
class RouterMount:
    """One router and the plane it mounts on."""

    router: APIRouter
    plane: Plane
    #: Operator-plane routers only: also mount on the curated public operator surface (RFC-108 (not
    #: in this repository)).
    operator_public: bool = False
    #: The ``/api/health`` flags this router serves (``"cil_queries_api"``): true only when it is
    #: mounted in the running serve posture, so a client never calls a route that is not there.
    advertises: Tuple[str, ...] = ()

    @property
    def prefix(self) -> str:
        return _PREFIX[self.plane]


def _no_routers() -> Sequence[RouterMount]:
    return ()


def _none() -> Sequence[Any]:
    return ()


def _no_claims() -> Sequence[Claim]:
    return ()


def _no_query_enrichers(corpus_root_provider: Callable[[], Path]) -> Sequence[Any]:
    return ()


@dataclass(frozen=True)
class EnrichmentContribution:
    """Enrichers an extension adds (ADR-168 decision 5). Each part is a callable so importing the
    extension stays cheap; the enrichment code calls them where it builds its registries."""

    #: Every enricher class the extension owns. Their class-level ``manifest`` feeds the accuracy
    #: gate, the config schema and the profile sets, without instantiating anything.
    enricher_classes: Callable[[], Sequence[type]] = _none
    #: Deterministic enricher instances, registered wherever the platform registers its own.
    deterministic: Callable[[], Sequence[Any]] = _none
    #: ``--with-ml`` wiring: ``(enricher_registry, enricher_set) -> None``.
    ml_wiring: Callable[[Any, Any], None] | None = None
    #: WEB-tier enricher instances (registered always; profile membership decides if they run).
    web: Callable[[], Sequence[Any]] = _none
    #: Query enricher instances, built per search registry: ``(corpus_root_provider) -> [...]``.
    query_enrichers: Callable[[Callable[[], Path]], Sequence[Any]] = _no_query_enrichers
    #: Accuracy scorer instances for the eval gate.
    scorers: Callable[[], Sequence[Any]] = _none
    #: Registers the extension's provider types on the global provider-type registry.
    provider_types: Callable[[], None] | None = None


#: ``(corpus_root, entity_id) -> (path, media_type)`` of an image the extension hosts, or None.
HostedImage = Callable[[Path, str], "tuple[Path, str] | None"]


@dataclass(frozen=True)
class ShareCardContribution:
    """What the public share cards (OG images) draw from an extension; each part is optional."""

    #: ``(corpus_root, kind) -> {entity_id: (velocity, weekly_series)}`` over the past year.
    trends: Callable[[Path, str], Mapping[str, tuple[float, tuple[float, ...]]]] | None = None
    person_image_path: HostedImage | None = None
    org_logo_path: HostedImage | None = None


@dataclass(frozen=True)
class DbModule:
    """The tables an extension owns, with their own Alembic history (ADR-172).

    ``name`` prefixes every table and every revision id (``<name>_…``) and names the version table
    (``alembic_version_<name>``) in each plane schema in ``planes``. Tables carry no schema; they
    may reference kernel tables (``users`` with ``ON DELETE CASCADE``), never the other way round.
    The engine places them only in Core statements built from the tables; raw ``text()`` SQL is
    sent as written, so an extension never names its tables in raw SQL (ADR-172 decision 4).
    ``scripts`` is the history's directory: an ``env.py`` that calls
    ``podcast_scraper.db.migrations._env.run(metadata)`` and a ``versions/`` folder.
    ``importers`` returns ``podcast_scraper.db.importers.Importer`` objects, run after the kernel's.
    """

    name: str
    scripts: Path
    #: The ``sqlalchemy.MetaData`` the history migrates to; compare it with ``migrate.with_kernel``,
    #: since its tables reference kernel tables it does not hold.
    metadata: Any
    planes: tuple[str, ...] = ("player", "operator")
    #: Modules whose histories must run first on a plane, because this one's tables reference
    #: theirs. Each must be installed on every plane listed.
    after: tuple[str, ...] = ()
    importers: Callable[[], Sequence[Any]] = _none


@dataclass(frozen=True)
class CorpusScoreboard:
    """The corpus change method's yardstick (``docs/guides/CORPUS_CHANGE_METHOD.md`` §3), from the
    package whose artifacts it counts. The change gate and the outcome hook read it through
    :mod:`podcast_scraper.quality.scoreboard`."""

    #: ``(metadata path) -> {"language": str, "counts": {metric: int}}``, or ``None`` when the
    #: metadata cannot be read.
    score_episode: Callable[[Path], Mapping[str, Any] | None]
    #: The metrics whose move makes a migration FULL, and whose per-episode change the outcome
    #: hook holds to the clone's.
    gating_metrics: Sequence[str]
    #: Every counter ``score_episode`` emits, written out with zeros in a corpus total.
    keys: Sequence[str] = ()


@dataclass(frozen=True)
class CliCommand:
    """A ``podcast_scraper <name>`` subcommand. ``parse(argv)`` returns the namespace (with
    ``command`` set to the name); ``run(args, log)`` returns the exit code. Both import lazily."""

    parse: Callable[[Sequence[str]], Any]
    run: Callable[[Any, logging.Logger], int]


#: ``(written id -> label) -> document``: what an extension knows about who is who among the
#: organisation ids an identity build writes; ``{}`` when it knows nothing. The document's schema,
#: and what of it is used, are in :mod:`podcast_scraper.identity.evidence` (RFC-146).
IdentityEvidenceHook = Callable[[Mapping[str, str]], Mapping[str, Any]]


@dataclass(frozen=True)
class Extension:
    """What one installed package adds to the platform. Every part is optional."""

    name: str
    #: Called by the server only, so building the routers may import the web stack.
    routers: Callable[[], Sequence[RouterMount]] = _no_routers
    account_deleted: Sequence[AccountDeletedHook] = field(default_factory=tuple)
    account_created: Sequence[AccountCreatedHook] = field(default_factory=tuple)
    enrichment: EnrichmentContribution | None = None
    #: Themes and storylines: the read side, the index rows, the builder and the search operators.
    groupings: TopicGroupings | None = None
    share_cards: ShareCardContribution | None = None
    app_configured: Sequence[AppConfiguredHook] = field(default_factory=tuple)
    server_started: Sequence[ServerStartedHook] = field(default_factory=tuple)
    #: Scheduled-job kinds the extension runs, by the ``kind`` a ``scheduled_jobs:`` entry names.
    job_kinds: Mapping[str, JobRunner] = field(default_factory=dict)
    #: Data jobs by kind, run by the jobs worker (``podcast_scraper jobs run``) from its own
    #: schedule file, never by the server (RFC-141 §7).
    data_jobs: Mapping[str, DataJob] = field(default_factory=dict)
    cli_commands: Mapping[str, CliCommand] = field(default_factory=dict)
    engagement_series: EngagementSeries | None = None
    #: Sign-in providers by name (``APP_OAUTH_PROVIDER`` / ``APP_OAUTH_PROVIDERS``), each built
    #: from its own env: ``() -> OAuthProvider | None``.
    oauth_providers: Mapping[str, Callable[[], Any]] = field(default_factory=dict)
    #: Caches the extension keeps outside ``perf_cache``, by the key ``/api/ops/cache-stats``
    #: reports them under: ``() -> stats``.
    cache_stats: Mapping[str, Callable[[], Any]] = field(default_factory=dict)
    #: The files the extension keeps under ``APP_DATA_DIR``, as ``podcast_scraper.db.inventory``
    #: claims (``user_file``, ``root_file``, ``dir_files``). ``db import --from-files`` fails on a
    #: file nobody claims, so an installed extension names its own here.
    app_data_files: Callable[[], Sequence[Claim]] = _no_claims
    #: The extension's tables and their migration history; ``db upgrade`` runs it after the
    #: kernel's, and the start-up check covers it.
    database: DbModule | None = None
    #: The extension's corpus migrations (``podcast_scraper.upgrade.migration.Migration``
    #: instances), merged into the one registry by id. Ids are one sequence across every
    #: package (``NNNN_name``): a duplicate fails when the registry loads.
    corpus_migrations: Callable[[], Sequence[Any]] = _none
    #: What the module reports about itself on ``GET /api/version`` (admins only): ``() -> {...}``
    #: with at least ``version`` and ``git_sha`` and whatever refs it was built from. Cheap and
    #: free of I/O beyond a small file; a raising hook is reported as an error, never propagated.
    version_info: Callable[[], Mapping[str, Any]] | None = None
    #: The pipeline stages the extension owns, on the run's and the batch's stage hooks
    #: (``podcast_scraper.stage_hooks``).
    pipeline_hooks: PipelineHooks | None = None
    #: What the server's read side asks the extension (``podcast_scraper.read_hooks``).
    read_hooks: ReadHooks | None = None
    #: Directories of prompt templates (``<provider>/<task>/<name>.j2``), searched before this
    #: package's own (``podcast_scraper.prompts.store``). ``() -> [Path, ...]``.
    prompt_dirs: Callable[[], Sequence[Path]] = _none
    #: Content types the extension adds (``podcast_scraper.content_types.ContentType``), beside
    #: the built-in podcast type (ADR-177). ``() -> [ContentType, ...]``.
    content_types: Callable[[], Sequence[Any]] = _none
    #: Transports the extension adds (``podcast_scraper.content_types.Transport``): each lists a
    #: source's new items and owns its cursor, headers and rate limit. ``() -> [Transport, ...]``.
    transports: Callable[[], Sequence[Any]] = _none
    #: The corpus scoreboard over what the extension writes (the change method's yardstick).
    corpus_scoreboard: CorpusScoreboard | None = None
    #: The settings only this extension reads, as a pydantic model (ADR-182). Their keys stay
    #: flat in operator YAML, profiles and ``Config(...)``; loading hands them to this model,
    #: read back with ``cfg.extension(name)``.
    config_model: type | None = None
    #: Who is who among the ids an identity build writes (:data:`IdentityEvidenceHook`).
    identity_evidence: IdentityEvidenceHook | None = None
    #: Files of ontology modules the extension brings (``podcast_scraper.ontology``): the entity
    #: types and relationship types of its vertical, each name with the module's prefix
    #: (``security.technique``), and the questions they must answer. They are data: an installation
    #: is filled from them, and reads its ontology from the database.
    ontology: Sequence[Any] = ()
    #: Files of mappings for the extension's readers (``podcast_scraper.knowledge_mappings``):
    #: how each reads its source's own words in the ontology's terms. Data, as the ontology is.
    mappings: Sequence[Any] = ()
    #: Files of sources the extension brings (``podcast_scraper.knowledge_sources``): where its
    #: datasets are fetched from, on what ground each may assert, what its publisher allows.
    sources: Sequence[Any] = ()
    #: Reference lists the extension brings (``podcast_scraper.knowledge_reference``), by name:
    #: ``(form, file)``, the form being one the platform knows how to check, such as ``expected``.
    reference_lists: Mapping[str, Any] = field(default_factory=dict)
    #: Files of settings the extension declares (``podcast_scraper.knowledge_settings``): values
    #: a person may change, each with its kind, bounds and default.
    settings: Sequence[Any] = ()
    #: Dataset readers by name (``podcast_scraper.knowledge_data.Reader``): what
    #: ``podcast_scraper knowledge load`` turns a dataset's file into a release with.
    dataset_readers: Mapping[str, Any] = field(default_factory=dict)


def extension_config_models() -> list[tuple[str, type]]:
    """``(extension name, settings model)`` for each installed extension that declares one."""
    return [(ext.name, ext.config_model) for ext in load_extensions() if ext.config_model]


_override: list[Extension] | None = None
_discovered: list[Extension] | None = None


def _from_module(module_name: str) -> Extension | None:
    """``module_name.EXTENSION``, or ``None`` when the module is not installed. The private
    packages' tests load their extensions through it."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and module_name.startswith(exc.name):
            return None  # absent package, absent feature
        raise
    ext = getattr(module, "EXTENSION", None)
    if not isinstance(ext, Extension):
        raise TypeError(f"{module_name}.EXTENSION is not an Extension")
    return ext


def load_extensions() -> list[Extension]:
    """Every installed extension, installed packages before in-tree modules, one per name.
    Discovered once per process:
    read paths consult it per request, and a scan of the installed distributions costs ~17 ms."""
    global _discovered
    if _override is not None:
        return list(_override)
    if _discovered is None:
        _discovered = _discover()
    return list(_discovered)


def _discover() -> list[Extension]:
    # Installed packages first: an image that installs an extension must run it, not an in-tree
    # copy. An in-tree module only fills a name nothing installed provides. Either way each name
    # loads once, so no route registers twice.
    found: dict[str, Extension] = {}
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            ext = ep.load()
            if callable(ext) and not isinstance(ext, Extension):
                ext = ext()
        except Exception as exc:
            # The same exception, named: whoever catches it now still does.
            failed = f"extension entry point {ep.name} ({ep.value}) failed to load"
            logger.error("%s: %s: %s", failed, type(exc).__name__, exc)
            exc.add_note(failed)
            raise
        if not isinstance(ext, Extension):
            raise TypeError(f"entry point {ep.name} ({ep.value}) is not an Extension")
        if ext.name in found:
            logger.debug(
                "extension %s already installed; skipping entry point %s", ext.name, ep.value
            )
            continue
        found[ext.name] = ext
    for module_name in _IN_TREE:
        ext = _from_module(module_name)
        if ext is not None and ext.name not in found:
            found[ext.name] = ext
        elif ext is not None:
            logger.debug(
                "extension %s is installed; skipping the in-tree %s", ext.name, module_name
            )
    return list(found.values())


def enrichment_contributions() -> list[EnrichmentContribution]:
    """Every installed extension's enrichment contribution, in load order."""
    return [ext.enrichment for ext in load_extensions() if ext.enrichment is not None]


def corpus_scoreboards() -> list[CorpusScoreboard]:
    """Every installed extension's corpus scoreboard, in load order."""
    return [ext.corpus_scoreboard for ext in load_extensions() if ext.corpus_scoreboard is not None]


def share_card_contributions() -> list[ShareCardContribution]:
    """Every installed extension's share-card contribution, in load order."""
    return [ext.share_cards for ext in load_extensions() if ext.share_cards is not None]


def cli_command(name: str) -> CliCommand | None:
    """The installed subcommand called *name*, if any."""
    for ext in load_extensions():
        if name in ext.cli_commands:
            return ext.cli_commands[name]
    return None


def job_runner(kind: str) -> JobRunner | None:
    """The installed runner for scheduled jobs of *kind*, if any."""
    for ext in load_extensions():
        if kind in ext.job_kinds:
            return ext.job_kinds[kind]
    return None


def data_jobs() -> dict[str, DataJob]:
    """Every installed data job by kind. A kind two extensions declare, or one an extension
    also declares in ``job_kinds``, raises ``ValueError``: the worker refuses to start on it."""
    found: dict[str, DataJob] = {}
    job_kinds = {kind for ext in load_extensions() for kind in ext.job_kinds}
    for ext in load_extensions():
        for kind, job in ext.data_jobs.items():
            if kind in found:
                raise ValueError(f"data job kind {kind!r} is declared twice")
            if kind in job_kinds:
                raise ValueError(f"data job kind {kind!r} is also a scheduled job kind")
            found[kind] = job
    return found


def has_identity_evidence() -> bool:
    """Whether an installed extension has an ``identity_evidence`` hook."""
    return any(ext.identity_evidence is not None for ext in load_extensions())


class IdentityEvidenceFailed(RuntimeError):
    """An extension's ``identity_evidence`` hook raised, or did not answer in time. A build stops
    on it: one made without that evidence would undo what an earlier build joined."""


def _answer(name: str, hook: IdentityEvidenceHook, written: Mapping[str, str]) -> Any:
    """``hook``'s document, from a thread of its own, within
    :data:`IDENTITY_EVIDENCE_DEADLINE_SECONDS`: the build holds its leases while it waits.

    A thread cannot be stopped. Past the deadline the build fails and the hook runs on until it
    returns or the process ends: it keeps the connections it holds, anything it writes is still
    written, its result is discarded, and the next build of a long-lived process calls the hook
    again beside it. The thread is a daemon, so it does not keep a finished process alive."""
    said: list[tuple[bool, Any]] = []

    def call() -> None:
        try:
            said.append((True, hook(dict(written))))
        except BaseException as exc:  # noqa: BLE001 - raised again by the caller
            said.append((False, exc))

    context = contextvars.copy_context()
    thread = threading.Thread(
        target=context.run, args=(call,), name=f"identity-evidence-{name}", daemon=True
    )
    warn, deadline = IDENTITY_EVIDENCE_WARN_SECONDS, IDENTITY_EVIDENCE_DEADLINE_SECONDS
    thread.start()
    thread.join(min(warn, deadline))
    if thread.is_alive():
        logger.warning(
            "extension %s: identity_evidence has not answered in %g s; the build fails at %g s",
            name,
            warn,
            deadline,
        )
        thread.join(max(deadline - warn, 0))
    if thread.is_alive():
        raise IdentityEvidenceFailed(
            f"extension {name}: identity_evidence did not answer in {deadline:g} s"
        )
    answered, value = said[0]
    if not answered:
        raise value
    return value


def collect_identity_evidence(
    written: Mapping[str, str],
) -> list[identity_evidence_schema.IdentityEvidence]:
    """Each extension's validated evidence over ``written``, by extension name. An extension
    that has no hook, or whose hook says nothing, is not listed; one whose document was refused
    or lost entries is, with what was dropped."""
    out: list[identity_evidence_schema.IdentityEvidence] = []
    for ext in sorted(load_extensions(), key=lambda e: e.name):
        if ext.identity_evidence is None:
            continue
        try:
            raw = _answer(ext.name, ext.identity_evidence, written)
        except IdentityEvidenceFailed:
            raise
        except Exception as exc:
            said = cap_reason(identity_evidence_schema.shown(str(exc)), 500)
            raise IdentityEvidenceFailed(
                f"extension {ext.name}: identity_evidence failed: {type(exc).__name__}: {said}"
            ) from exc
        found = identity_evidence_schema.validate(ext.name, raw, written)
        if found.dropped:
            keys = sorted(d["key"] for d in found.dropped if "key" in d)
            logger.warning(
                "extension %s: %d identity evidence entries dropped: %s%s",
                ext.name,
                len(found.dropped),
                ", ".join(sorted({str(d["reason"]) for d in found.dropped})),
                f" (unknown keys: {', '.join(keys)})" if keys else "",
            )
        if found.supplies or found.dropped:
            out.append(found)
    return out


def extension_cache_stats() -> dict[str, Any]:
    """Every installed extension's caches kept outside ``perf_cache``, by key."""
    return {key: stats() for ext in load_extensions() for key, stats in ext.cache_stats.items()}


def extension_versions() -> list[dict[str, Any]]:
    """Each installed extension's ``version_info`` as ``{"name": ..., **info}``, in load order.

    An extension without the hook is listed by name alone; one whose hook raises carries an
    ``error`` instead, so a broken module shows up rather than vanishing.
    """
    out: list[dict[str, Any]] = []
    for ext in load_extensions():
        entry: dict[str, Any] = {"name": ext.name}
        if ext.version_info is not None:
            try:
                entry.update(ext.version_info())
            except Exception as exc:  # noqa: BLE001 — a module never breaks the endpoint
                logger.warning("extension %s: version_info failed: %s", ext.name, exc)
                entry["error"] = type(exc).__name__
        out.append(entry)
    return out


def engagement_series() -> EngagementSeries | None:
    """The installed listener-engagement source, if any."""
    for ext in load_extensions():
        if ext.engagement_series is not None:
            return ext.engagement_series
    return None


def run_app_configured(app: Any) -> None:
    """Every extension's ``app_configured`` hook, in load order; a failing one is logged."""
    for ext in load_extensions():
        for hook in ext.app_configured:
            try:
                hook(app)
            except Exception:  # noqa: BLE001 — an extension never breaks the platform's startup
                logger.exception("extension %s: app_configured hook failed", ext.name)


def run_server_started(app: Any) -> list[Callable[[], None]]:
    """Every extension's ``server_started`` hook; returns the stop callables to run at shutdown."""
    stops: list[Callable[[], None]] = []
    for ext in load_extensions():
        for hook in ext.server_started:
            try:
                stop = hook(app)
            except Exception:  # noqa: BLE001 — an extension never breaks the platform's startup
                logger.exception("extension %s: server_started hook failed", ext.name)
                continue
            if stop is not None:
                stops.append(stop)
    return stops


def run_account_created(data_dir: Path, user: User, provider: str) -> None:
    """Every extension's ``account_created`` hook, in load order."""
    for ext in load_extensions():
        for hook in ext.account_created:
            hook(data_dir, user, provider)


@contextmanager
def use_extensions(extensions: Sequence[Extension]) -> Iterator[None]:
    """Replace discovery with *extensions* for the duration (tests: a fake app, or none)."""
    global _override
    previous = _override
    _override = list(extensions)
    try:
        yield
    finally:
        _override = previous


__all__ = [
    "AccountCreatedHook",
    "AccountDeletedHook",
    "AppConfiguredHook",
    "CliCommand",
    "DataJob",
    "EngagementSeries",
    "JobRun",
    "JobRunner",
    "JobSkipped",
    "SKIP_REASON_MAX",
    "ServerStartedHook",
    "ENTRY_POINT_GROUP",
    "EnrichmentContribution",
    "Extension",
    "HostedImage",
    "IdentityEvidenceFailed",
    "IdentityEvidenceHook",
    "Plane",
    "RouterMount",
    "ShareCardContribution",
    "cli_command",
    "collect_identity_evidence",
    "data_jobs",
    "engagement_series",
    "enrichment_contributions",
    "extension_versions",
    "has_identity_evidence",
    "job_runner",
    "load_extensions",
    "run_account_created",
    "run_app_configured",
    "run_server_started",
    "share_card_contributions",
    "use_extensions",
]
