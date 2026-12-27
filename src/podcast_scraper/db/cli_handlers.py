"""CLI for the database (ADR-169): ``podcast_scraper db upgrade | status | check | import |
import-corpus | import-assets | seed-enrichment-inputs | build-projections | check-corpus |
artwork-downscales``.

- ``upgrade --plane P``: bring ``shared``, ``corpus`` and plane ``P``'s schema to head. The prod
  migrate step; the API never does this at start. ``--sql`` prints the SQL it would run (from the
  plane's current revision, or ``--from REV``) and executes nothing.
- ``status --plane P``: current vs head. Exit **2** when behind (distinct from error=1), so a
  boot script can gate on it.
- ``check``: whether ``corpus`` is at head or ahead, read-only through
  ``PODCAST_DATABASE_CORPUS_RO_URL`` (the role the API reads the corpus as). Exit 0 at head or
  ahead, **2** behind or at a revision this code does not know, 1 on error: a start gate before
  the API that needs no migrating role.
- ``import --from-files DIR --plane P [--only STORE] [--dry-run]``: read the file stores into the
  database through the registered importers and report every file under DIR by class. Exit 1 on
  any mismatch or any UNCLAIMED file (a dry run included).
- ``import-corpus --root DIR [--dry-run] [--no-derived]``: write the file corpus at DIR into the
  ``corpus`` schema with ``importers.corpus_items.import_corpus`` in one transaction, and print
  what it wrote and refused (``--dry-run`` rolls the transaction back), holding the ``corpus``
  lease exclusive; exit 1 when another holder refuses it. Exit 0 when it ran,
  refusals included: they are printed for the caller's own assertions. After the commit (not a
  ``--dry-run``) it runs ``ANALYZE`` on every corpus table the transaction wrote, so the planner
  has statistics for rows autovacuum has not seen, and prints ``analyzed: N tables``; a role that
  may not ``ANALYZE`` one of them refuses the import before the commit (exit 1).
  ``--no-derived`` leaves the enricher outputs and groupings to Common's ``import-intelligence``,
  which writes them after the identity and GI imports (the cut-over's order).
- ``import-assets --from DIR [--dry-run]``: copy the corpus's binaries (artwork, person images,
  org logos) and its episodes' audio references (``*.audioref.json``) from the corpus at DIR to
  ``PODCAST_ASSETS_ROOT`` and register them as ``corpus.assets`` rows
  (``importers.corpus_assets.import_assets``) in one transaction, holding the ``corpus`` lease
  exclusive. Idempotent: a file already there with the same size and sha256 is left, and no
  source file is moved or deleted. ``--dry-run`` copies nothing and rolls back. Any refusal (a
  file that differs at its destination, a missing file, an unreadable sidecar) is listed, rolls
  the rows back and exits 1, the files copied staying: the corpus dir is served empty after it,
  so a binary left behind is a broken image, not a warning. An image whose slug has no entity,
  and no single merge target of its kind, is listed as SKIPPED (no surface can show it) and does
  not change the exit.
- ``seed-enrichment-inputs [--schema-version V] [--replace] [--dry-run]``: write, beside each
  published enrichment build whose inputs map is absent or names another build, the input
  fingerprint of each of its items computed from the rows as the staleness gate computes it
  (``enrichment_rows.seed_enrichment_inputs``), holding the ``corpus`` lease exclusive. The
  cut-over runs it after every rows migration and the index, once, last before the first nightly
  (the fingerprint covers the GI and KG rows those steps change), so the first nightly over rows
  re-runs only the episodes whose inputs changed. ``--replace`` also overwrites a map already
  written for the published build: for a cut-over retry after an earlier seed only, as in normal
  operation it would mark real input changes current. Prints the items seeded per enricher and
  each map overwritten with the build it named; ``--dry-run`` rolls back. ``--schema-version`` is
  the executor's ``enricher_schema_version`` (default ``1.0``). It also writes the delta cursor of
  person_web and org_web (``enrichment_rows.CURSOR_SEEDED``) when absent, or with ``--replace``,
  so their first nightly is a delta, not a full pass; it prints them on their own line.
- ``build-projections [--dry-run]``: build and publish one projections build
  (``db.projections.build``, its leases taken), and print its id and counts. ``--dry-run`` builds
  it in a transaction rolled back, with no lease (the cut-over runs with every writer stopped).
- ``check-corpus [--only NAME,NAME] [--list]``: run ``db.corpus_checks`` (one SQL assertion per
  invariant of the corpus rows) in one read-only repeatable-read transaction. One line per check,
  ``PASS name`` or ``FAIL name: N e.g. id, id`` (up to five ids), then ``CHECK-CORPUS: PASS`` or
  ``CHECK-CORPUS: FAIL``. Exit 0 only when every check passes, 1 on a failure or an unknown name.
  ``--list`` prints the names and reasons, with no database.
- ``artwork-downscales --corpus DIR --kind small|thumb|medium [--dry-run]``: write the missing
  downscale of that kind for every original in the art store the readers serve
  (``corpus_artwork.art_store_dir``: under ``PODCAST_ASSETS_ROOT`` when it is set), each written
  to a temp file and renamed. Prints originals seen, downscales present, written (``--dry-run``:
  to write, nothing written) and unreadable originals, which keep being served whole. Touches no
  database; idempotent. Exit 0 unless it fails outright.

The database is ``PODCAST_DATABASE_URL`` (the migrating role in the migrate step).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from sqlalchemy import create_engine

from podcast_scraper.db import inventory, migrate
from podcast_scraper.db.engines import read_connection, unbounded_connect_args
from podcast_scraper.db.importers import registry
from podcast_scraper.db.schema import CORPUS_SCHEMA, SHARED_SCHEMA
from podcast_scraper.db.settings import (
    CorpusSettings,
    DatabaseSettings,
    DEFAULT_PLANE,
    ENV_PLANE,
    ENV_URL,
    normalize_url,
    PipelineSettings,
    PLANES,
)


def _add_plane(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--plane",
        choices=PLANES,
        default=os.getenv(ENV_PLANE) or DEFAULT_PLANE,
        help=f"API plane (schema). Defaults to ${ENV_PLANE}, else {DEFAULT_PLANE}.",
    )


def parse_db_argv(argv: Sequence[str]) -> argparse.Namespace:
    """Parse ``db`` subcommand args into a namespace with ``command='db'``."""
    parser = argparse.ArgumentParser(prog="podcast_scraper db")
    sub = parser.add_subparsers(dest="db_subcommand", required=True, help="Command")
    up = sub.add_parser("upgrade", help="Bring a plane's schema to head")
    _add_plane(up)
    up.add_argument(
        "--sql",
        action="store_true",
        help="Print the SQL the upgrade would run and execute nothing (a dry run).",
    )
    up.add_argument(
        "--from",
        dest="from_revision",
        default=None,
        help="With --sql: start from this revision instead of the plane's current one.",
    )
    _add_plane(sub.add_parser("status", help="Show a plane's current vs head revision"))
    sub.add_parser("check", help="Exit 0 when the corpus schema is at head (read-only, corpus_ro)")
    imp = sub.add_parser("import", help="Import file stores into the database and verify")
    _add_plane(imp)
    imp.add_argument("--from-files", required=True, type=Path, help="The APP_DATA_DIR to read.")
    imp.add_argument(
        "--only", default=None, help="Run only this store's importer (the inventory still runs)."
    )
    imp.add_argument("--dry-run", action="store_true", help="Write nothing; report and verify.")
    corpus = sub.add_parser("import-corpus", help="Import a file corpus into the corpus schema")
    corpus.add_argument("--root", required=True, type=Path, help="The corpus root to read.")
    corpus.add_argument(
        "--dry-run", action="store_true", help="Roll the transaction back; report only."
    )
    corpus.add_argument(
        "--no-derived",
        action="store_true",
        help="Leave the enricher outputs and groupings to import-intelligence (the cut-over).",
    )
    corpus.add_argument(
        "--feeds-spec",
        type=Path,
        default=None,
        help="The spec whose entries name each new source's audience (default: the root's "
        "feeds.spec.yaml when there is one).",
    )
    corpus.add_argument(
        "--unlisted",
        choices=("review", "public"),
        default=None,
        help="The audience of a new source no spec entry states one for (RFC-138). With none, "
        "such a source refuses the import: a restore with no spec once put every show in review.",
    )
    assets = sub.add_parser(
        "import-assets", help="Copy the corpus binaries to the assets root and register them"
    )
    assets.add_argument("--from", dest="from_root", required=True, type=Path, help="The corpus.")
    assets.add_argument(
        "--dry-run", action="store_true", help="Copy nothing; roll the transaction back."
    )
    seed = sub.add_parser(
        "seed-enrichment-inputs",
        help="Record the rows input fingerprints of each published enrichment build",
    )
    seed.add_argument("--schema-version", default="1.0", help="The executor's schema version.")
    seed.add_argument(
        "--replace",
        action="store_true",
        help="Also overwrite a map already written for the published build. For a cut-over retry"
        " after an earlier seed only: in normal operation it marks real input changes current.",
    )
    seed.add_argument("--dry-run", action="store_true", help="Roll the transaction back.")
    projections = sub.add_parser(
        "build-projections", help="Build and publish one projections build (CRFC-005 §5)"
    )
    projections.add_argument(
        "--dry-run", action="store_true", help="Roll the transaction back; report only."
    )
    downscales = sub.add_parser(
        "artwork-downscales",
        help="Write the missing downscales of one kind for every stored cover (no database)",
    )
    downscales.add_argument(
        "--corpus",
        required=True,
        type=Path,
        help="The corpus (its art store, unless assets moved).",
    )
    downscales.add_argument(
        "--kind", required=True, choices=("small", "thumb", "medium"), help="The downscale kind."
    )
    downscales.add_argument(
        "--dry-run", action="store_true", help="Write nothing; print what a run would write."
    )
    check = sub.add_parser(
        "check-corpus", help="Check the corpus rows for consistency (read-only, one query each)"
    )
    check.add_argument("--only", default=None, help="Comma-separated check names to run.")
    check.add_argument("--list", action="store_true", help="Print the check names and exit.")
    args = parser.parse_args(list(argv))
    args.command = "db"
    return args


def _upgrade(args: argparse.Namespace, log: logging.Logger) -> int:
    if args.sql:
        url = (os.getenv(ENV_URL) or "").strip() or None
        print(migrate.upgrade_sql(url, args.plane, from_revision=args.from_revision), end="")
        return 0
    url = DatabaseSettings.from_env().rw_url
    try:
        applied = migrate.upgrade_all(url, args.plane)
    except migrate.LockWaitExhausted as exc:
        print(str(exc), file=sys.stderr)
        return 1
    shared_current, shared_head = migrate.shared_status(url)
    corpus_current, corpus_head = migrate.corpus_status(url)
    current, head = migrate.status(url, args.plane)
    found = [
        (f"schema {SHARED_SCHEMA}", shared_current, shared_head, applied[migrate.SHARED.name]),
        (f"schema {CORPUS_SCHEMA}", corpus_current, corpus_head, applied[migrate.CORPUS.name]),
        (f"plane {args.plane}", current, head, applied[migrate.KERNEL.name]),
    ]
    found += [
        (f"module {name} on plane {args.plane}", cur, hd, applied[name])
        for name, cur, hd in migrate.module_status(url, args.plane)
    ]
    for label, cur, hd, revs in found:
        print(f"{label}: {cur} (head {hd})")
        print(f"applied: {', '.join(revs) if revs else 'nothing'}")
    return 0 if all(cur == hd for _, cur, hd, _ in found) else 1


def _print_history(url: str, schema: str) -> None:
    for row in migrate.history_rows(url, schema):
        release = f" release {row['release']} ({row['release_source']})" if row["release"] else ""
        print(
            f"  {row['applied_at']:%Y-%m-%d %H:%M:%S}Z  {row['revision']}  "
            f"{row['duration_ms']} ms{release}"
        )


def _status(args: argparse.Namespace, log: logging.Logger) -> int:
    url = DatabaseSettings.from_env().rw_url
    current, head = migrate.status(url, args.plane)
    print(f"plane {args.plane}: current {current or 'none'}, head {head}")
    _print_history(url, args.plane)
    shared_current, shared_head = migrate.shared_status(url)
    print(f"schema {SHARED_SCHEMA}: current {shared_current or 'none'}, head {shared_head}")
    _print_history(url, SHARED_SCHEMA)
    corpus_current, corpus_head = migrate.corpus_status(url)
    print(f"schema {CORPUS_SCHEMA}: current {corpus_current or 'none'}, head {corpus_head}")
    _print_history(url, CORPUS_SCHEMA)
    behind = current != head or shared_current != shared_head or corpus_current != corpus_head
    for name, cur, hd in migrate.module_status(url, args.plane):
        print(f"module {name} on plane {args.plane}: current {cur or 'none'}, head {hd}")
        behind = behind or cur != hd
    return 2 if behind else 0


def _check(args: argparse.Namespace, log: logging.Logger) -> int:
    engine = create_engine(
        normalize_url(CorpusSettings.from_env().url),
        connect_args=unbounded_connect_args(read_only=True),
    )
    try:
        with read_connection(engine) as conn:
            state, current, head = migrate.readiness(conn, CORPUS_SCHEMA, migrate.CORPUS)
    finally:
        engine.dispose()
    print(f"schema {CORPUS_SCHEMA}: {state}, current {current or 'none'}, head {head}")
    return 0 if state in ("at_head", "ahead") else 2


def _import(args: argparse.Namespace, log: logging.Logger) -> int:
    data_dir: Path = args.from_files
    if not data_dir.is_dir():
        log.error("not a directory: %s", data_dir)
        return 1
    importers = registry(args.plane)
    if args.only is not None and args.only not in importers:
        log.error("unknown store %r; importers: %s", args.only, ", ".join(sorted(importers)))
        return 1
    selected = [importers[args.only]] if args.only else list(importers.values())

    engine = create_engine(
        DatabaseSettings.from_env().rw_url,
        connect_args=unbounded_connect_args(),
        execution_options={"schema_translate_map": {None: args.plane}},
    )
    failed = False
    try:
        for imp in selected:
            rep = imp.run(data_dir, engine, dry_run=args.dry_run)
            verb = "would insert" if args.dry_run else "inserted"
            print(
                f"store {rep.store}: read {rep.read}, {verb} {rep.inserted}, "
                f"already present {rep.already_present}, mismatched {len(rep.mismatches)}"
            )
            for m in rep.mismatches:
                print(f"  MISMATCH {m.record}: {m.detail}")
            failed = failed or bool(rep.mismatches)
    finally:
        engine.dispose()

    inv = inventory.scan(data_dir)
    print("inventory:")
    for kind, label in (
        ("imported", "imported by a store"),
        ("file", "still a file (not yet migrated)"),
        ("ignored", "ignored (lock files)"),
        ("retired", "retired (a removed store's data, not imported)"),
        ("ops", "ops backups and receipts (not app state)"),
    ):
        print(f"  {label}: {inv.by_class.get(kind, 0)}")
        for (k, owner), n in sorted(inv.by_owner.items()):
            if k == kind:
                print(f"    {owner}: {n}")
    print(f"  UNCLAIMED: {inv.by_class.get('unclaimed', 0)}")
    for rel in inv.unclaimed:
        print(f"    UNCLAIMED {rel}")
    return 1 if failed or inv.unclaimed else 0


def _corpus_writer_engine() -> Any:
    """The corpus imports' engine, as ``pipeline_rw`` (plan row 22 H4): the plane roles hold
    nothing in the corpus schema, and ``migrator`` is one connection with a two-connection role
    cap while the lease beats take a second; the imports write none of the ledger tables only
    ``migrator`` may write (``test_the_corpus_imports_write_no_ledger_table``). Raises
    ``DatabaseNotConfigured`` naming the variable when it is unset."""
    return create_engine(PipelineSettings.from_env().url, connect_args=unbounded_connect_args())


def _declare_import_audiences(args: argparse.Namespace, root: Path, log: logging.Logger) -> bool:
    """Declare the spec's entries (``--feeds-spec``, else the root's ``feeds.spec.yaml``), so a
    source the import inserts takes its entry's audience; False when a named spec is unreadable."""
    from podcast_scraper.db import audience
    from podcast_scraper.rss.feeds_spec import FEEDS_SPEC_DEFAULT_BASENAME, load_feeds_spec_file

    spec = getattr(args, "feeds_spec", None)
    if spec is None and (root / FEEDS_SPEC_DEFAULT_BASENAME).is_file():
        spec = root / FEEDS_SPEC_DEFAULT_BASENAME
    if spec is None:
        audience.declare([])
        log.info("import-corpus: no feeds spec; a new source is %s", args.unlisted or "refused")
        return True
    try:
        audience.declare(load_feeds_spec_file(str(spec)).feeds)
    except (OSError, ValueError) as exc:
        log.error("import-corpus: cannot read %s: %s", spec, exc)
        return False
    return True


def _import_corpus(args: argparse.Namespace, log: logging.Logger) -> int:
    from dataclasses import fields

    from podcast_scraper.db.importers.corpus_items import import_corpus, UnlistedSource
    from podcast_scraper.publishers import load_registry
    from podcast_scraper.search.two_tier_indexer import import_search_chunks

    root: Path = args.root
    if not root.is_dir():
        log.error("not a directory: %s", root)
        return 1
    if not _declare_import_audiences(args, root, log):
        return 1
    from podcast_scraper.db import analyze, leases

    engine = _corpus_writer_engine()
    analyzed: int | None = None
    holder = f"import-corpus:{os.getpid()}"
    try:
        # ``corpus`` exclusive, as a row migration holds it: the identity rows the
        # ``corpus_rows_imported`` hooks write need nothing else writing the corpus.
        try:
            held = leases.acquire(
                engine, [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)], holder
            )
        except leases.LeaseRefused as exc:
            log.error("import-corpus refused: %s", exc)
            return 1
        try:
            # The import is one transaction that can outlast the lease's TTL: the beats commit
            # on their own connection, and the import checks the lease only before its commit.
            with leases.kept_alive(engine, holder, held), engine.connect() as conn:
                tx = conn.begin()
                try:
                    report = import_corpus(
                        conn,
                        root.resolve(),
                        registry=load_registry(),
                        derived=not args.no_derived,
                        unlisted=args.unlisted,
                    )
                except UnlistedSource as exc:
                    tx.rollback()
                    log.error("import-corpus refused, nothing written: %s", exc)
                    return 1
                # The search rows hydration reads, chunked as the pipeline's build chunks them.
                chunks = import_search_chunks(conn, root.resolve())
                leases.heartbeat(conn, holder, held)
                if args.dry_run:
                    tx.rollback()
                else:
                    written = analyze.written_tables(conn)
                    try:
                        analyze.require_maintain(conn, written)
                    except analyze.AnalyzeRefused:
                        tx.rollback()
                        raise
                    tx.commit()
                    with conn.begin():
                        analyzed = analyze.analyze(conn, written)
        finally:
            leases.release(engine, holder)
    finally:
        engine.dispose()
    verb = "would write" if args.dry_run else "wrote"
    counts = [
        f"{f.name} {getattr(report, f.name)}"
        for f in fields(report)
        if f.name not in ("by_kind", "kg_edges_unstored", "refused", "skipped")
    ]
    print(f"corpus {root}: {verb} {', '.join(counts)}")
    if report.kg_edges_unstored:
        unstored = report.kg_edges_unstored
        print("KG edges not stored: " + ", ".join(f"{k} {unstored[k]}" for k in sorted(unstored)))
    print(f"refused: {len(report.refused)}, skipped: {len(report.skipped)}")
    print("search chunks: " + ", ".join(f"{k} {chunks[k]}" for k in sorted(chunks)))
    if analyzed is not None:
        print(f"analyzed: {analyzed} tables")
    for relpath, reason in report.refused:
        print(f"  REFUSED {relpath}: {reason}")
    for relpath, reason in report.skipped:
        print(f"  SKIPPED {relpath}: {reason}")
    return 0


def _import_assets(args: argparse.Namespace, log: logging.Logger) -> int:
    from podcast_scraper.db import leases
    from podcast_scraper.db.importers.corpus_assets import import_assets
    from podcast_scraper.db.settings import assets_root, ENV_ASSETS_ROOT

    root: Path = args.from_root
    if not root.is_dir():
        log.error("not a directory: %s", root)
        return 1
    target = assets_root()
    if target is None:
        log.error("set %s to the assets root", ENV_ASSETS_ROOT)
        return 1
    engine = _corpus_writer_engine()
    holder = f"import-assets:{os.getpid()}"
    try:
        try:
            held = leases.acquire(
                engine, [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)], holder
            )
        except leases.LeaseRefused as exc:
            log.error("import-assets refused: %s", exc)
            return 1
        try:
            with leases.kept_alive(engine, holder, held), engine.connect() as conn:
                tx = conn.begin()
                written = import_assets(conn, root.resolve(), target, dry_run=args.dry_run)
                leases.heartbeat(conn, holder, held)
                if args.dry_run or written.refused:
                    tx.rollback()
                else:
                    tx.commit()
        finally:
            leases.release(engine, holder)
    finally:
        engine.dispose()
    verb = "would copy" if args.dry_run else "copied"
    print(
        f"assets {root} -> {target}: {verb} {written.copied}, present {written.present}, "
        f"rows {written.rows}, sources linked {written.sources_linked}, "
        f"items linked {written.items_linked}, "
        f"merged {written.merged}, audio references {written.audiorefs}, "
        f"skipped {len(written.skipped)}, "
        f"refused {len(written.refused)}"
    )
    for relpath, reason in written.refused:
        print(f"  REFUSED {relpath}: {reason}")
    for relpath, reason in written.skipped:
        print(f"  SKIPPED {relpath}: {reason}")
    return 1 if written.refused else 0


def _seed_enrichment_inputs(args: argparse.Namespace, log: logging.Logger) -> int:
    from podcast_scraper.db import leases
    from podcast_scraper.db.enrichment_rows import seed_enrichment_inputs

    engine = _corpus_writer_engine()
    holder = f"seed-enrichment-inputs:{os.getpid()}"
    try:
        # ``corpus`` exclusive: no enricher publishes a build (and its map) meanwhile.
        try:
            held = leases.acquire(
                engine, [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)], holder
            )
        except leases.LeaseRefused as exc:
            log.error("seed-enrichment-inputs refused: %s", exc)
            return 1
        try:
            with leases.kept_alive(engine, holder, held), engine.connect() as conn:
                tx = conn.begin()
                seeded = seed_enrichment_inputs(
                    conn, schema_version=args.schema_version, replace=args.replace
                )
                leases.heartbeat(conn, holder, held)
                if args.dry_run:
                    tx.rollback()
                else:
                    tx.commit()
        finally:
            leases.release(engine, holder)
    finally:
        engine.dispose()
    verb, over = ("would seed", "would overwrite") if args.dry_run else ("seeded", "overwrote")
    named = []
    for eid in sorted(seeded.written):
        old = seeded.overwritten.get(eid)
        note = f" ({over} its map of build {old})" if old is not None else ""
        named.append(f"{eid} {seeded.written[eid]}{note}")
    print(f"enrichment inputs: {verb} {', '.join(named) or 'nothing'}")
    if seeded.cursors:
        cursors = ", ".join(f"{eid} {n}" for eid, n in sorted(seeded.cursors.items()))
        print(f"enrichment delta cursors: {verb} {cursors}")
    return 0


def _build_projections(args: argparse.Namespace, log: logging.Logger) -> int:
    from podcast_scraper.db import projections

    # The nightly's step, as the nightly's writer pipeline_rw (plan row 22 H4).
    engine = create_engine(PipelineSettings.from_env().url, connect_args=unbounded_connect_args())
    try:
        if args.dry_run:
            with engine.connect() as conn:
                tx = conn.begin()
                built = projections.build_in(conn)
                tx.rollback()
        else:
            built = projections.build(engine)
    finally:
        engine.dispose()
    verb = "would publish" if args.dry_run else "published"
    counts = ", ".join(f"{k} {built.stats[k]}" for k in sorted(built.stats))
    print(f"projections: {verb} build {built.build_id}: {counts}")
    return 0


def _check_corpus(args: argparse.Namespace, log: logging.Logger) -> int:
    from podcast_scraper.db import corpus_checks

    if args.list:
        for check in corpus_checks.CHECKS:
            print(f"{check.name}: {check.why}")
        return 0
    try:
        selected = corpus_checks.select_checks(
            [n.strip() for n in args.only.split(",") if n.strip()] if args.only else None
        )
    except ValueError as exc:
        log.error("check-corpus: %s", exc)
        print(f"check-corpus: {exc}", file=sys.stderr)
        return 1
    try:
        results = corpus_checks.run_on_corpus_db(selected)
    except corpus_checks.CheckRefused as exc:
        log.error("check-corpus: %s", exc)
        print(f"check-corpus: {exc}", file=sys.stderr)
        return 1
    for r in results:
        if r.passed:
            print(f"PASS {r.name}")
        else:
            print(f"FAIL {r.name}: {r.count} e.g. {', '.join(r.examples)}")
        log.debug("check-corpus %s: %.1f s", r.name, r.seconds)
    ok = all(r.passed for r in results)
    print(f"CHECK-CORPUS: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _artwork_downscales(args: argparse.Namespace, log: logging.Logger) -> int:
    from podcast_scraper.utils import corpus_artwork

    counts = corpus_artwork.backfill_downscales(args.corpus, args.kind, dry_run=args.dry_run)
    verb = "to write" if args.dry_run else "written"
    done = counts.to_write if args.dry_run else counts.written
    print(
        f"artwork-downscales {args.kind}: originals {counts.originals}, present {counts.present},"
        f" {verb} {done}, unreadable {len(counts.unreadable)}"
    )
    for path in counts.unreadable[:20]:
        print(f"  unreadable: {path}")
    return 0


def run_db_cli(args: argparse.Namespace, log: logging.Logger) -> int:
    """Run one ``db`` subcommand; 0 on success, 1 on error, 2 for ``status`` or ``check`` when
    behind."""
    handlers = {
        "upgrade": _upgrade,
        "status": _status,
        "check": _check,
        "import": _import,
        "import-corpus": _import_corpus,
        "import-assets": _import_assets,
        "seed-enrichment-inputs": _seed_enrichment_inputs,
        "build-projections": _build_projections,
        "check-corpus": _check_corpus,
        "artwork-downscales": _artwork_downscales,
    }
    try:
        return handlers[args.db_subcommand](args, log)
    except Exception as exc:  # noqa: BLE001 — a CLI reports, with the cause, and exits 1
        log.error("db %s failed: %s", args.db_subcommand, exc)
        print(f"db {args.db_subcommand} failed: {exc}", file=sys.stderr)
        return 1
