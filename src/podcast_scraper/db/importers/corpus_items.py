"""A corpus root's sources, items and documents as rows (CRFC-005 §3.1, §3.5; tracker s-importer).

:func:`import_corpus` reads the corpus the way the catalog does and writes it in the caller's
transaction:

- Membership is the catalog's: ``search.corpus_scope.discover_metadata_files`` (every feed and
  source run, the newest run per episode), news sources included. An episode the pipeline could
  not complete is written too, with ``served`` 0 (``corpus_rows.served_for``): which items are
  served is the read side's.
- A source's columns are ``corpus_rows.source_row_for`` over its served items in
  ``metadata_relpath`` order (the catalog's rule); a source with no served item takes them from all
  its items. Each column comes from the newest item that states it.
- Each item is ``corpus_rows.item_row`` under its source.
- Each item's transcript files (a podcast) or article files (news, ``kind`` article, with the
  metadata's ``fetched_at`` and ``body_sha256``) are written by
  ``importers.corpus_documents.import_documents``.
- Each episode the catalog shows gets its item's ``has_gi``, ``has_kg`` and ``has_moments`` flags
  (``corpus_flags.item_flags``, the functions today's card is built by). There is no card table.
- Each item's KG file next to its metadata gives its entities, ``item_entities`` and
  ``person_roles`` (``importers.corpus_kg.import_kg``).
- Each feed's audio fingerprint file gives its ``audio_fingerprints`` rows, under the source of
  the items in that feed's directory (``importers.corpus_fingerprints.import_fingerprints``).
- The enrichers' outputs (``importers.corpus_enrichments.import_enrichments``) and the clustering's
  groups (``importers.corpus_groupings.import_groupings``), each one published build. An insight
  cluster's members are insights and a theme's are topics, and an enricher output names
  entities, so they need the identity and GI rows written first: the cut-over runs
  ``import_corpus(..., derived=False)``, then the identity and GI imports, then
  :func:`import_derived` (Common's ``import-intelligence``). Written here as well by default,
  for a corpus whose groupings and enrichers name only what this import writes (the tests).

What cannot be written is refused, never guessed: an item whose keys cannot be derived, whose
documents cannot be named one way or do not cut, or whose slug or ``(source, external id)`` another
item holds. A refused item is listed in the report with its reason and nothing of it is written;
the rest of the corpus is.

It runs into an empty database with the pipeline stopped (the cut-over runbook) and takes no job
lease. An item already present is left as it is when its row is equal and refused otherwise.
"""

from __future__ import annotations

import collections
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from sqlalchemy import and_, insert, or_, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.builders.bridge_artifact_paths import bridge_json_path_adjacent_to_metadata
from podcast_scraper.db import audience
from podcast_scraper.db.corpus_flags import item_flags
from podcast_scraper.db.corpus_keys import is_news, KeyNotDerivable, source_natural_id
from podcast_scraper.db.corpus_rows import (
    _instant,
    item_row,
    NOT_SERVED,
    SERVED,
    served_for,
    source_attrs,
    source_row_for,
)
from podcast_scraper.db.corpus_writer import (
    item_written_type,
    mark_has_transcript,
    publisher_entity_id,
)
from podcast_scraper.db.importers.corpus_documents import (
    ARTICLE,
    DocumentRefused,
    import_documents,
    ImportedDocument,
    TRANSCRIPT,
    transcript_files,
)
from podcast_scraper.db.importers.corpus_enrichments import import_enrichments
from podcast_scraper.db.importers.corpus_fingerprints import import_fingerprints
from podcast_scraper.db.importers.corpus_groupings import import_groupings
from podcast_scraper.db.importers.corpus_kg import import_kg, KgWritten, read_kg
from podcast_scraper.db.importers.corpus_meta import import_corpus_meta
from podcast_scraper.db.importers.podcast_modules import (
    import_bridge_sidecar,
    import_item_sidecars,
    import_podcast_modules,
    read_time_maps,
    read_translation,
)
from podcast_scraper.db.schema import content_items, sources
from podcast_scraper.languages import episode_language
from podcast_scraper.news_items import superseded_copies
from podcast_scraper.publishers import load_registry, Registry
from podcast_scraper.search.corpus_scope import discover_metadata_files
from podcast_scraper.translation.english import show_translation

_SUFFIX = ".metadata.json"


class UnlistedSource(ValueError):
    """A source the import would insert has no audience: no declared spec entry states one and
    the caller named none for an unlisted source. A default here once put every show of a
    restore with no spec in review, which empties every public read (RFC-138 §2)."""


@dataclass
class ImportReport:
    """What one :func:`import_corpus` wrote and refused."""

    sources: int = 0
    items: int = 0
    documents: int = 0
    segments: int = 0
    # Segments that absorbed entries without a cut of their own, and those entries
    # (``document_cut``): a body that drifted from its segment list shows here.
    absorbed: int = 0
    absorbed_entries: int = 0
    flagged: int = 0
    entities: int = 0
    entity_edges: int = 0
    person_roles: int = 0
    fingerprints: int = 0
    groups: int = 0
    group_members: int = 0
    enrichment_outputs: int = 0
    entity_pairs: int = 0
    enrichment_runs: int = 0
    runs: int = 0
    word_timings: int = 0
    ad_maps: int = 0
    sidecars: int = 0
    meta_keys: int = 0
    by_kind: collections.Counter[str] = field(default_factory=collections.Counter)
    #: KG edges of a type no row holds, by type (``corpus_kg.KgWritten.unstored``).
    kg_edges_unstored: collections.Counter[str] = field(default_factory=collections.Counter)
    refused: list[tuple[str, str]] = field(default_factory=list)
    #: Optional per-item files left out, with why; their item was imported.
    skipped: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class _Member:
    relpath: str
    path: Path
    doc: Mapping[str, Any]


def _write_flags(conn: Connection, root: Path, member: _Member, item_id: int) -> int:
    """The item's ``has_gi``, ``has_kg`` and ``has_moments`` flags; 1 when the catalog shows the
    episode (a news item has none yet)."""
    if is_news(member.doc):
        return 0
    flags = item_flags(root, member.relpath)
    if flags is None:
        return 0
    conn.execute(update(content_items).where(content_items.c.item_id == item_id).values(**flags))
    return 1


def _flags_from_rows(conn: Connection) -> None:
    """The ``has_gi`` and ``has_kg`` of each podcast episode the catalog does not show (``served``
    0: :func:`_write_flags` gives it none), and of every item of another type but news
    (:func:`_write_flags` reads a podcast's files alone), as the rows they summarise, an insight and
    an ``item_nodes`` row: check-corpus's ``item_flags`` rule (plan row 20). ``served`` is what
    hides an item, so an unusable episode still states its GI and KG (2 on the 11-29 rehearsal held
    insights and nodes with both flags false). A served episode keeps the catalog's flags: they
    agree with the rows on prod data (3,610 episodes on the 11-29 rehearsal), and a public-only
    corpus carries no insight rows (the GI import is Common's), so its GI flag must come from the
    files (database, 2026-12-01). Run after the rows are written: the KG nodes here, the insights by
    the GI import, before :func:`import_derived`."""
    from podcast_scraper.db.schema import insights, item_nodes

    has_gi = (
        select(insights.c.insight_id).where(insights.c.item_id == content_items.c.item_id).exists()
    )
    has_kg = (
        select(item_nodes.c.item_id).where(item_nodes.c.item_id == content_items.c.item_id).exists()
    )
    conn.execute(
        update(content_items)
        .where(
            or_(
                and_(
                    content_items.c.content_type == "podcast_episode", content_items.c.served == 0
                ),
                content_items.c.content_type.not_in(["podcast_episode", "news_article"]),
            ),
            or_(
                content_items.c.has_gi.is_distinct_from(has_gi),
                content_items.c.has_kg.is_distinct_from(has_kg),
            ),
        )
        .values(has_gi=has_gi, has_kg=has_kg)
    )


def _write_kg(
    conn: Connection, member: _Member, item_id: int, item: dict[str, Any]
) -> Optional[KgWritten]:
    """The item's KG file next to its metadata as rows, or ``None`` when it has none."""
    path = member.path.with_name(member.path.name[: -len(_SUFFIX)] + ".kg.json")
    if not path.is_file():
        return None
    return import_kg(
        conn,
        item_id,
        read_kg(path),
        published_at=item["published_at"],
        content_type=item["content_type"],
    )


def _members(root: Path) -> tuple[list[_Member], list[tuple[str, str]]]:
    members: list[_Member] = []
    refused: list[tuple[str, str]] = []
    # A news item's copy that decides it (the newest fetch, which may withhold it), not the first
    # by path: a superseded copy is not a row (corpus_rows), and written second it would be refused
    # as the same item with other columns. Only a copy another copy decides is skipped: one with
    # no item_id is refused, as any metadata that cannot be keyed is.
    superseded = superseded_copies(root)
    for path in discover_metadata_files(root, include_sources=True, include_unserved=True):
        relpath = path.relative_to(root).as_posix()
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            refused.append((relpath, f"unreadable metadata: {exc}"))
            continue
        if not isinstance(doc, dict):
            refused.append((relpath, "metadata is not an object"))
            continue
        if relpath in superseded:
            continue
        members.append(_Member(relpath, path, doc))
    members.sort(key=lambda m: m.relpath)
    return members, refused


def _transcripts_of(member: _Member) -> tuple[Path, str]:
    """The episode's transcripts directory and base name, the files ``corpus_writer`` is handed.

    An episode that names its transcript (``content.transcript_file_path``) is found by that path:
    the metadata's own name can truncate the title while the transcripts carry it whole, and a
    later run can reuse an earlier run's transcript, so the path may lead into a sibling run of
    the same feed. A relative path is read from the run directory; an absolute one is the path in
    the container that wrote it (``/app/output/feeds/<feed>/...``) and is read from what follows
    its ``feeds/<this feed>/``. A path leading out of the feed is refused. An episode that names
    none is found by the metadata's name in its run's ``transcripts/``."""
    run = member.path.parent.parent
    feed = run.parent
    content = member.doc.get("content")
    named = content.get("transcript_file_path") if isinstance(content, Mapping) else None
    if isinstance(named, str) and named.strip() and not is_news(member.doc):
        stated = Path(named.strip())
        if stated.is_absolute():
            parts = stated.parts
            starts = [
                i + 2
                for i in range(len(parts) - 2)
                if parts[i] == "feeds" and parts[i + 1] == feed.name
            ]
            if not starts:
                raise DocumentRefused(f"its transcript path {named!r} leads out of its feed")
            stated = feed / Path(*parts[starts[-1] :])
        path = Path(os.path.normpath(run / stated))
        if not path.is_relative_to(feed):
            raise DocumentRefused(f"its transcript path {named!r} leads out of its feed")
        return path.parent, path.name.rsplit(".", 1)[0]
    return run / "transcripts", member.path.name[: -len(_SUFFIX)]


def _own_str(doc: Mapping[str, Any], name: str) -> Optional[str]:
    own = doc.get("news_article")
    value = own.get(name) if isinstance(own, Mapping) else None
    return value if isinstance(value, str) and value else None


def _write_sidecars(
    conn: Connection, item_id: int, member: _Member, time_map: Any
) -> tuple[int, list[str]]:
    """An item's ``item_sidecars`` rows and skipped sidecars: its bridge, an episode's or a news
    item's (:func:`import_bridge_sidecar`), and an episode's others
    (:func:`import_item_sidecars`)."""
    written, skipped = import_bridge_sidecar(conn, item_id, member.path)
    if is_news(member.doc):
        return written, skipped
    directory, base = _transcripts_of(member)
    more, more_skipped = import_item_sidecars(conn, item_id, directory, base, member.path, time_map)
    return written + more, skipped + more_skipped


def _write_documents(
    conn: Connection, item_id: int, member: _Member
) -> tuple[list[ImportedDocument], str, tuple[int, int]]:
    """``(documents, kind, (word timing rows, ad map rows))`` written for the item."""
    directory, base = _transcripts_of(member)
    if not directory.is_dir():
        return [], "", (0, 0)
    modules = (0, 0)
    written_type = None if is_news(member.doc) else item_written_type(conn, item_id, member.doc)
    if written_type is not None:
        # As the pipeline's writer (corpus_writer.sync_rows): its first declared kind, cut as
        # written text, and none of a podcast's audio rows.
        files = transcript_files(directory, base, episode_language(dict(member.doc)))
        kind = written_type.document_kinds[0]
        return import_documents(conn, item_id, files, kind=kind), kind, modules
    if is_news(member.doc):
        files = transcript_files(directory, base, member.doc.get("language"))
        written = import_documents(
            conn,
            item_id,
            files,
            kind=ARTICLE,
            fetched_at=_instant(member.doc.get("fetched_at")),
            body_sha256=member.doc.get("body_sha256"),
            extraction=_own_str(member.doc, "extraction"),
            extractor_version=_own_str(member.doc, "extractor_version"),
        )
        kind = ARTICLE
    else:
        files = transcript_files(directory, base, episode_language(dict(member.doc)))
        written = import_documents(conn, item_id, files)
        live = [f for f in files if f.variant in {d.variant for d in written}]
        modules = import_podcast_modules(conn, item_id, live, written)
        kind = TRANSCRIPT
    return written, kind, modules


def _upsert_item(conn: Connection, row: dict[str, Any]) -> int:
    stored = (
        conn.execute(select(content_items).where(content_items.c.natural_id == row["natural_id"]))
        .mappings()
        .first()
    )
    if stored is not None:
        if stored["rolled_back"]:
            # The files state the item served; the operator's rollback (corpus_0050) is not in
            # them, and a re-import keeps it.
            row = {**row, "served": NOT_SERVED}
        differs = sorted(column for column, value in row.items() if stored[column] != value)
        if differs:
            raise DocumentRefused(f"already present with other {', '.join(differs)}")
        item_id: int = stored["item_id"]
        return item_id
    clash = conn.execute(
        select(content_items.c.natural_id).where(
            (content_items.c.slug == row["slug"])
            | (
                (content_items.c.source_id == row["source_id"])
                & (content_items.c.external_item_id == row["external_item_id"])
            )
        )
    ).scalar_one_or_none()
    if clash is not None:
        raise DocumentRefused(f"its slug or (source, external id) is {clash}'s")
    item_id = conn.execute(
        insert(content_items)
        .values(**row, audience=audience.of_source(row["source_id"]))
        .returning(content_items.c.item_id)
    ).scalar_one()
    return item_id


def _source_id(
    conn: Connection, row: dict[str, Any], *, unlisted: Optional[str]
) -> tuple[int, bool]:
    """The source's id, inserting it when missing with its declared spec entry's audience
    (``audience.declare``), else ``unlisted`` (RFC-138 §2); with neither, :class:`UnlistedSource`.
    A stored source keeps its own."""
    found = conn.execute(
        select(sources.c.source_id).where(sources.c.natural_id == row["natural_id"])
    ).scalar_one_or_none()
    if found is not None:
        return found, False
    named = audience.declared_for(row) or unlisted
    if named is None:
        raise UnlistedSource(
            f"source {row['natural_id']} is new and no feeds spec entry names its audience: "
            "pass the stamped spec (--feeds-spec) or the audience of a source no entry names "
            "(--unlisted public|review)"
        )
    source_id: int = conn.execute(
        insert(sources).values(**row, audience=named).returning(sources.c.source_id)
    ).scalar_one()
    return source_id, True


def import_corpus(
    conn: Connection,
    corpus_root: Path,
    *,
    registry: Optional[Registry] = None,
    derived: bool = True,
    unlisted: Optional[str] = None,
) -> ImportReport:
    """Write the corpus at ``corpus_root`` as sources, items and documents, in the caller's
    transaction; returns what was written and refused. ``derived`` False leaves the enricher
    outputs and the groupings to :func:`import_derived`, run after the identity and GI imports;
    with ``derived`` the ``corpus_rows_imported`` stage hooks write those (Common's) first. A
    source it inserts is in its declared spec entry's audience, else ``unlisted``; with neither,
    :class:`UnlistedSource` is raised and the caller's transaction writes nothing."""
    root = Path(corpus_root)
    report = ImportReport()
    members, report.refused = _members(root)
    registry = registry if registry is not None else load_registry()
    time_maps = read_time_maps(root)

    sources_by_relpath: dict[str, int] = {}
    source_keys: dict[str, int] = {}
    by_source: dict[str, list[_Member]] = collections.defaultdict(list)
    for member in members:
        try:
            by_source[source_natural_id(member.doc)].append(member)
        except KeyNotDerivable as exc:
            report.refused.append((member.relpath, f"no source key: {exc}"))

    for source_key in sorted(by_source):
        group = by_source[source_key]
        served = [m.doc for m in group if served_for(m.doc) == SERVED]
        # One feed, one show file (#2776): its English name, description and category.
        show = None if is_news(group[0].doc) else show_translation(group[0].path)
        try:
            row = source_row_for(served or [m.doc for m in group], registry=registry, show=show)
        except ValueError as exc:
            report.refused.extend((m.relpath, f"source {source_key}: {exc}") for m in group)
            continue
        source_id, inserted = _source_id(conn, row, unlisted=unlisted)
        source_keys[source_key] = source_id
        report.sources += int(inserted)
        sources_by_relpath.update((m.relpath, source_id) for m in group)
        for member in group:
            savepoint = conn.begin_nested()
            try:
                item = {
                    **item_row(
                        member.doc,
                        metadata_relpath=member.relpath,
                        has_bridge=os.path.isfile(
                            bridge_json_path_adjacent_to_metadata(str(member.path))
                        ),
                        translation=(
                            None
                            if is_news(member.doc)
                            else read_translation(*_transcripts_of(member))
                        ),
                    )
                }
                item["source_id"] = source_id
                # The source columns this item states: the pipeline's writer merges a source again
                # from its items' source_attrs, so an imported item must carry its own.
                item["source_attrs"] = source_attrs(member.doc, registry=registry, show=show)
                item_id = _upsert_item(conn, item)
                written, kind, modules = _write_documents(conn, item_id, member)
                sidecars, skipped = _write_sidecars(
                    conn, item_id, member, time_maps.get(member.relpath)
                )
                mark_has_transcript(conn, item_id)
                report.flagged += _write_flags(conn, root, member, item_id)
                written_kg = _write_kg(conn, member, item_id, item)
            except (DocumentRefused, KeyNotDerivable, ValueError) as exc:
                savepoint.rollback()
                report.refused.append((member.relpath, str(exc)))
                continue
            savepoint.commit()
            report.items += 1
            documents = len(written)
            report.documents += documents
            report.segments += sum(d.segments for d in written)
            report.absorbed += sum(d.absorbed for d in written)
            report.absorbed_entries += sum(d.absorbed_entries for d in written)
            report.word_timings += modules[0]
            report.ad_maps += modules[1]
            report.sidecars += sidecars
            report.skipped.extend((member.relpath, why) for why in skipped)
            if written_kg is not None:
                report.entities += written_kg.entities
                report.entity_edges += written_kg.edges
                report.person_roles += written_kg.roles
                report.kg_edges_unstored.update(written_kg.unstored)
            if kind:
                report.by_kind[kind] += documents
    # After the items' KG, which writes the publishers' org entities: as the pipeline's writer
    # sets it (corpus_writer.merge_source), so a restore does not bring the NULLs back.
    for source_key, source_id in sorted(source_keys.items()):
        conn.execute(
            update(sources)
            .where(sources.c.source_id == source_id)
            .values(publisher_id=publisher_entity_id(conn, registry, source_key))
        )
    fingerprints = import_fingerprints(conn, root, sources_by_relpath)
    report.fingerprints = fingerprints.rows
    report.refused.extend(fingerprints.refused)
    meta = import_corpus_meta(conn, root)
    report.meta_keys = len(meta.keys)
    report.refused.extend(meta.refused)
    if derived:
        from podcast_scraper import stage_hooks

        stage_hooks.corpus_rows_imported(conn, root)
        _write_derived(conn, root, sources_by_relpath, report)
    _flags_from_rows(conn)
    if report.items:
        from podcast_scraper.upgrade.rows import bump_corpus_revision

        # An item's KG rows are replaced, not compared, so an equal item row can still carry
        # new nodes: the catalog token reads the revision, and the KG index is cached on it.
        bump_corpus_revision(conn)
    return report


def import_derived(conn: Connection, corpus_root: Path) -> ImportReport:
    """The enricher outputs and the groupings of the corpus at ``corpus_root``, in the caller's
    transaction, over the same metadata files :func:`import_corpus` selects (each one whose
    source key derives). Run after ``import_corpus(..., derived=False)`` and the identity and GI
    imports, so every entity and insight they name has its row. The report holds only the
    derived counts and their refusals."""
    root = Path(corpus_root)
    report = ImportReport()
    members, _ = _members(root)
    selected = []
    for member in members:
        try:
            source_natural_id(member.doc)
        except KeyNotDerivable:
            continue
        selected.append(member.relpath)
    _write_derived(conn, root, selected, report)
    _flags_from_rows(conn)
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    # What is served changed (groupings, outputs, flags): last in the transaction (rule 7).
    bump_corpus_revision(conn)
    return report


def _write_derived(
    conn: Connection, root: Path, metadata_relpaths: Iterable[str], report: ImportReport
) -> None:
    enrichments = import_enrichments(conn, root, metadata_relpaths)
    report.enrichment_outputs = sum(enrichments.outputs.values())
    report.entity_pairs = sum(enrichments.pairs.values())
    report.refused.extend(enrichments.refused)
    from podcast_scraper.db.enrichment_runs import import_run_summary

    report.enrichment_runs, refused_runs = import_run_summary(conn, root)
    report.refused.extend(refused_runs)
    from podcast_scraper.db.ingestion_runs import import_runs

    report.runs, skipped_runs = import_runs(conn, root)
    report.skipped.extend(skipped_runs)
    groupings = import_groupings(conn, root)
    report.groups = sum(groupings.groups.values())
    report.group_members = groupings.members
    report.refused.extend(groupings.refused)
