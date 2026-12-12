"""CLI for the corpus upgrade framework (#862): ``podcast upgrade ...``.

Subcommands give both on-demand and automated operation:

- ``status``  — current vs target version + pending migrations. Exit **2** when
  upgrades are pending (distinct from error=1), so boot scripts / CI can gate on it.
- ``list``    — every registered migration with applied|pending state.
- ``run``     — apply pending migrations. Interactive confirmation by default;
  ``--yes`` for automation, ``--dry-run`` to preview the plan, ``--to`` to stop at a
  version. Exit 1 if any step fails.
- ``verify``  — run each applied migration's verification. Exit 1 on any failure.
- ``rerun``   — apply an applied regime migration again for the episodes a file names, measured
  by the outcome hook against its outcome's rows for them; ``--dry-run`` shows the plan.
- ``run --database``, ``undo``, ``surfaces`` — migrations on rows (RFC-135, ``upgrade/rows.py``):
  apply the first pending one, undo one from its receipts, or run its after-commit surfaces again
  after an exit **6** (committed, an after-commit surface failed). Refused, or ``verify_rows``
  failed (rolled back): 1; outcome hook: 3/4, and 5 when the row scoreboard's deltas are not the
  clone's (applied, the undo is named; a dry run applies nothing). 5 outranks 6: the undo comes
  first, and both messages print.

``--json`` on any subcommand emits a machine-readable object for pipelines.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, TYPE_CHECKING

from .migration import MigrationContext, MigrationResult
from .runner import UpgradeRunner, UpgradeStatus
from .state import FilesystemStateStore

if TYPE_CHECKING:
    from .rows import RunOutcome


def _add_common(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--corpus-dir",
        default=os.getenv("CORPUS_DIR") or os.getenv("OUTPUT_DIR"),
        help="Corpus root (parent of feeds/). Defaults to $CORPUS_DIR / $OUTPUT_DIR.",
    )
    sub.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")


def parse_upgrade_argv(argv: Sequence[str]) -> argparse.Namespace:
    """Parse ``upgrade`` subcommand args into a namespace with ``command='upgrade'``."""
    parser = argparse.ArgumentParser(prog="podcast_scraper upgrade")
    subparsers = parser.add_subparsers(dest="upgrade_subcommand", required=True, help="Command")

    _add_common(subparsers.add_parser("status", help="Show version + pending migrations"))
    _add_common(subparsers.add_parser("list", help="List all migrations + their state"))
    verify_p = subparsers.add_parser("verify", help="Verify applied migrations")
    _add_common(verify_p)
    verify_p.add_argument(
        "--only",
        default=None,
        help="Comma-separated migration ids or number prefixes (e.g. 0038); check only these.",
    )

    run_p = subparsers.add_parser("run", help="Apply pending migrations")
    _add_common(run_p)
    run_p.add_argument("--to", dest="to_version", default=None, help="Stop at this version.")
    run_p.add_argument("--dry-run", action="store_true", help="Preview the plan; write nothing.")
    run_p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation (automation).")
    run_p.add_argument(
        "--snapshot-dir",
        default=None,
        help="Where to write the pre-upgrade corpus snapshot (default: a sibling of the "
        "corpus root). In a container, point this at a mounted/persistent path.",
    )
    run_p.add_argument(
        "--no-snapshot",
        action="store_true",
        help="Skip the pre-upgrade local snapshot. The migrations are in-place; without a "
        "snapshot, a partial failure can only be rolled back from an external backup.",
    )
    run_p.add_argument(
        "--accept-plan-diff",
        default=None,
        help="A plan-diff file from a stopped run, every entry given a cause and the operator's "
        "go: applies only if prod's plan still differs exactly so (upgrade/outcome_hook.py).",
    )
    run_p.add_argument(
        "--database",
        action="store_true",
        help="Apply the first pending migration on rows (RFC-135) as migrator, under the "
        "exclusive corpus lease; no snapshot (the pg_dump before the one-shot is the backstop).",
    )
    run_p.add_argument(
        "--search-index",
        type=Path,
        default=None,
        help="With --database: the LanceDB index directory a migration on rows reads "
        "(0055 seeds the embeddings table from its vectors).",
    )
    run_p.add_argument(
        "--feed-snapshot",
        type=Path,
        default=None,
        help="With --database: the copy of the feeds `upgrade feed-snapshot` made, which a "
        "migration on rows reads (0063 stores the shows' and episodes' Podcasting 2.0 tags).",
    )

    run_p.add_argument(
        "--reply-snapshot",
        type=Path,
        default=None,
        help="With --database: the copy of the stored summary replies `upgrade reply-snapshot` "
        "made, which a migration on rows reads (0068 rebuilds the summaries the sanitiser cut).",
    )

    reply_p = subparsers.add_parser(
        "reply-snapshot",
        help="Copy the stored reply of each item whose summary the old sanitiser cut, with a "
        "sha256 manifest (0068's evidence)",
    )
    reply_p.add_argument(
        "--replies", required=True, type=Path, help="The JSONL of Langfuse generations to read."
    )
    reply_p.add_argument("--out", required=True, type=Path, help="The directory to write to.")

    snap_p = subparsers.add_parser(
        "feed-snapshot",
        help="Copy every podcast source's feed once, with a sha256 manifest (0063's evidence)",
    )
    snap_p.add_argument("--out", required=True, type=Path, help="The directory to write to.")
    snap_p.add_argument("--timeout", type=int, default=60, help="Seconds per feed (default 60).")

    undo_p = subparsers.add_parser(
        "undo", help="Undo a migration on rows from its receipts, all or nothing (RFC-135 §4)"
    )
    undo_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    undo_p.add_argument("--migration", required=True, help="The applied migration's full id.")
    undo_p.add_argument("--dry-run", action="store_true", help="The undo rolled back.")
    undo_p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation (automation).")

    surfaces_p = subparsers.add_parser(
        "surfaces",
        help="Run a migration on rows' after-commit surfaces again (after an exit 6)",
    )
    surfaces_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    surfaces_p.add_argument("--migration", required=True, help="The migration's full id.")

    rerun_p = subparsers.add_parser(
        "rerun", help="Apply an applied migration again, for named episodes only (measured)"
    )
    _add_common(rerun_p)
    rerun_p.add_argument("--migration", required=True, help="The applied migration's full id.")
    rerun_p.add_argument(
        "--episodes",
        required=True,
        type=Path,
        help="A file with one served episode's metadata path (relative to the corpus root) "
        "per line.",
    )
    rerun_p.add_argument("--dry-run", action="store_true", help="Show the plan; write nothing.")
    rerun_p.add_argument(
        "--accept-plan-diff",
        default=None,
        help="The rerun's plan-diff file, every entry given a cause and the operator's go.",
    )

    args = parser.parse_args(list(argv))
    args.command = "upgrade"
    return args


def _resolve_corpus_root(args: argparse.Namespace, log: logging.Logger) -> Optional[Path]:
    if not args.corpus_dir:
        log.error("--corpus-dir is required (or set $CORPUS_DIR / $OUTPUT_DIR).")
        return None
    return Path(args.corpus_dir).expanduser().resolve()


def _runner_for(corpus_root: Path) -> UpgradeRunner:
    return UpgradeRunner(FilesystemStateStore(corpus_root))


def _status_payload(status: UpgradeStatus) -> dict:
    return {
        "current_version": status.current_version,
        "target_version": status.target_version,
        "applied": status.applied,
        "pending": [m.id for m in status.pending],
        "up_to_date": status.up_to_date,
    }


def _cmd_status(runner: UpgradeRunner, as_json: bool, log: logging.Logger) -> int:
    status = runner.status()
    if as_json:
        print(json.dumps(_status_payload(status), indent=2))
    else:
        print(f"Current version: {status.current_version or 'unstamped'}")
        print(f"Target version:  {status.target_version or 'n/a'}")
        print(f"Applied:         {', '.join(status.applied) or 'none'}")
        if status.pending:
            print(f"Pending ({len(status.pending)}):")
            for m in status.pending:
                print(f"  - {m.id} → {m.to_version}: {m.description}")
        else:
            print("Up to date — no pending migrations.")
    return 0 if status.up_to_date else 2  # 2 = action needed (distinct from error)


def _cmd_list(runner: UpgradeRunner, as_json: bool) -> int:
    applied = set(runner.state.applied_migration_ids())
    rows = [
        {
            "id": m.id,
            "to_version": m.to_version,
            "description": m.description,
            "state": "applied" if m.id in applied else "pending",
        }
        for m in runner.migrations
    ]
    if as_json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(f"  [{r['state']:7s}] {r['id']} → {r['to_version']}: {r['description']}")
    return 0


def _cmd_verify(
    runner: UpgradeRunner, ctx: MigrationContext, as_json: bool, only: Optional[str] = None
) -> int:
    wanted = [o.strip() for o in only.split(",") if o.strip()] if only else None
    if wanted:
        known = [m.id for m in runner.migrations]
        unknown = [o for o in wanted if not any(i == o or i.startswith(o + "_") for i in known)]
        if unknown:
            print(
                f"upgrade verify --only: no such migration: {', '.join(unknown)}", file=sys.stderr
            )
            return 2
    results: List[Tuple[str, bool, str]] = []
    for mid, ok, msg in runner.iter_verify(ctx, only=wanted):
        results.append((mid, ok, msg))
        if as_json:
            # Progress on stderr, one line per check, so a run killed part-way still says how far
            # it got; stdout keeps the one JSON array.
            print(f"verified {mid}: {'ok' if ok else 'FAIL'}", file=sys.stderr, flush=True)
        else:
            print(f"  [{'OK ' if ok else 'FAIL'}] {mid}: {msg}", flush=True)
    if as_json:
        print(json.dumps([{"id": i, "ok": ok, "message": m} for i, ok, m in results], indent=2))
    elif not results:
        print("No applied migrations to verify.")
    return 0 if all(ok for _, ok, _ in results) else 1


def _confirm(status: UpgradeStatus, log: logging.Logger) -> bool:
    if not sys.stdin.isatty():
        log.error("Refusing to apply without confirmation; pass --yes for automation.")
        return False
    names = ", ".join(m.id for m in status.pending)
    reply = input(f"Apply {len(status.pending)} migration(s) [{names}]? [y/N] ").strip().lower()
    return reply in ("y", "yes")


def _snapshot_corpus(
    corpus_root: Path,
    from_version: str,
    snapshot_dir: Optional[str],
    log: logging.Logger,
) -> Optional[Path]:
    """Copy the corpus to a pre-upgrade snapshot before the in-place migrations run.

    Placed OUTSIDE ``corpus_root`` (default: a sibling dir) so the migrations — which
    walk the corpus tree — never traverse or mutate the backup copy. In a container,
    pass ``--snapshot-dir`` pointing at a mounted/persistent path (a sibling of a
    volume mount is container-ephemeral). Returns the snapshot path, or ``None`` on
    failure so the caller aborts before mutating anything.
    """
    try:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        frm = str(from_version or "unstamped").replace("/", "_")
        base = Path(snapshot_dir).expanduser() if snapshot_dir else corpus_root.parent
        dest = base / f".corpus-upgrade-backup-{frm}-{ts}"
        corpus_res = corpus_root.resolve()
        dest_res = dest.resolve()
        # The snapshot must not sit inside the corpus root — else the migrations walk it.
        if dest_res == corpus_res or corpus_res in dest_res.parents:
            log.error(
                "snapshot-dir must be OUTSIDE the corpus root (%s); refusing %s",
                corpus_root,
                dest,
            )
            return None
        base.mkdir(parents=True, exist_ok=True)
        shutil.copytree(corpus_root, dest, symlinks=True)
        return dest
    except Exception:  # noqa: BLE001 — a snapshot failure must abort, never mutate
        log.exception("pre-upgrade snapshot failed")
        return None


def _prepare_regime(runner: UpgradeRunner, ctx: MigrationContext, args: argparse.Namespace) -> None:
    """The outcome hook's static and plan checks, inside the lock and before any snapshot.

    A run that holds a regime migration (0031 on) holds only that one (``--to`` selects it), so its
    plan is computed in the state its clone was measured from. A dry run prints the plan diff and
    writes nothing."""
    from . import outcome_hook

    ceiling = runner._as_version(args.to_version) if args.to_version else None
    pending = [
        m
        for m in runner.pending()
        if ceiling is None or runner._as_version(m.to_version) <= ceiling
    ]
    applied = runner.state.applied_migration_ids()
    accept = Path(args.accept_plan_diff) if getattr(args, "accept_plan_diff", None) else None
    for mig in (m for m in pending if outcome_hook.in_regime(m.id)):
        try:
            plan = outcome_hook.episode_plan(mig, ctx.corpus_root)
        except outcome_hook.HookError as exc:
            if args.dry_run:
                print(f"{mig.id}: outcome hook would refuse: {exc}", file=sys.stderr)
                continue
            raise
        if not plan:
            # Advisory: the runner decides again at the apply and says so there; a dry run never
            # reaches the apply, so only it prints here.
            if args.dry_run:
                print(f"{mig.id}: plan empty: nothing to measure", file=sys.stderr)
            continue
        if args.dry_run:
            try:
                prep = outcome_hook.prepare(
                    mig, ctx.corpus_root, [mig.id], applied, accept, write=False
                )
                print(
                    f"{mig.id}: outcome hook: plan diff {len(prep.diff)} episode(s)",
                    file=sys.stderr,
                )
            except outcome_hook.HookError as exc:
                print(f"{mig.id}: outcome hook would stop the run: {exc}", file=sys.stderr)
            continue
        if len(pending) != 1:
            raise outcome_hook.HookRefused(
                f"{mig.id} runs alone: pending in this run {[m.id for m in pending]}; "
                "apply the earlier ones first, then this one with --to its version"
            )
        runner.prepared[mig.id] = outcome_hook.prepare(
            mig, ctx.corpus_root, [mig.id], applied, accept
        )


def _snapshot_then_run(
    runner: UpgradeRunner, ctx: MigrationContext, args: argparse.Namespace, log: logging.Logger
) -> Optional[List[MigrationResult]]:
    """Snapshot the corpus and apply the migrations UNDER ONE LOCK. ``None`` if the snapshot failed.

    Both steps belong inside the same lock. The snapshot is a full ``copytree`` — minutes on a real
    corpus — and the caller tells the operator that directory IS the rollback. Taken outside the
    lock, an ingest writing during the copy yields an inconsistent rollback point, and the conflict
    only surfaces when the migrations refuse a moment later.

    ``runner.run(hold_lock=False)`` because we hold it: the lock is ``timeout=0``, so a second
    acquire in this process reads its own live PID from the holder file and refuses.

    Contention raises ``RuntimeError`` from the acquire; the caller turns that into an operator
    message. A dry run copies nothing and writes nothing, so it takes no lock.
    """
    with contextlib.ExitStack() as stack:
        if not args.dry_run:
            try:
                from ..utils.corpus_lock import corpus_parent_lock

                stack.enter_context(corpus_parent_lock(ctx.corpus_root))
            except (ImportError, OSError):
                pass

        _prepare_regime(runner, ctx, args)
        if not args.dry_run and not getattr(args, "no_snapshot", False):
            snap = _snapshot_corpus(
                ctx.corpus_root,
                runner.state.current_version() or "unstamped",
                getattr(args, "snapshot_dir", None),
                log,
            )
            if snap is None:
                return None
            runner.snapshot = str(snap)
            # To stderr, so ``--json`` stdout stays clean/parseable.
            print(f"Pre-upgrade snapshot: {snap}", file=sys.stderr)
            print(
                "  rollback = replace the corpus with this dir if the upgrade fails.",
                file=sys.stderr,
            )

        now = datetime.now(timezone.utc).isoformat()
        return runner.run(ctx, to_version=args.to_version, now=now, hold_lock=False)


def _cmd_run(
    runner: UpgradeRunner, ctx: MigrationContext, args: argparse.Namespace, log: logging.Logger
) -> int:
    status = runner.status()
    if not status.pending:
        print("Up to date — nothing to run.")
        return 0
    if not args.dry_run and not args.yes and not _confirm(status, log):
        print("Aborted.")
        return 1

    # Pre-upgrade local snapshot (defense-in-depth). The migrations are IN-PLACE and
    # the runner STOPS at the first failure, so a bad migration can leave a partially
    # migrated corpus. Snapshot the corpus first (outside the corpus root, so the
    # migrations never walk it) for an instant local rollback. Skippable via
    # --no-snapshot (fresh external backup + tight disk). Snapshot and migrations share
    # one corpus lock — see `_snapshot_then_run`.
    from . import outcome_hook

    try:
        results = _snapshot_then_run(runner, ctx, args, log)
    except outcome_hook.HookError as exc:
        log.error("Upgrade stopped by the outcome hook (exit %s): %s", exc.code, exc)
        print(f"OUTCOME HOOK: {exc}", file=sys.stderr)
        if isinstance(exc, outcome_hook.HookOutcomeFailed):
            # The apply stays, but the run stopped before its closing ledger refresh (0043 on prod,
            # 2026-11-05): say how to run it once the outcome is judged.
            print(
                "The ledger refresh this run ends with did not run. Once the outcome is judged: "
                f"podcast_scraper identity-ledger --output-dir {ctx.corpus_root} --dry-run, "
                "then without --dry-run.",
                file=sys.stderr,
            )
        return exc.code
    except RuntimeError as exc:
        # An ingest or another migration holds the corpus lock. Nothing has been copied or
        # written; stop that job and re-run rather than racing it.
        log.error("Upgrade refused — the corpus is in use: %s", exc)
        return 1
    if results is None:
        log.error(
            "Pre-upgrade snapshot failed — aborting before any migration runs. "
            "Fix --snapshot-dir (must be writable + outside the corpus), or pass "
            "--no-snapshot if you have a fresh external backup."
        )
        return 1
    payload: List[dict] = [
        {
            "id": r.migration_id,
            "applied": r.applied,
            "dry_run": r.dry_run,
            "message": r.message,
            "details": r.details,
        }
        for r in results
    ]
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for r in results:
            tag = "DRY-RUN" if r.dry_run else ("applied" if r.applied else "skipped")
            print(f"  [{tag}] {r.migration_id}: {r.message}")
        remaining = runner.pending()
        if not args.dry_run:
            print(
                f"\nNow at version {runner.state.current_version() or 'unstamped'}; "
                f"{len(remaining)} pending."
            )
    if not args.dry_run and any(r.applied for r in results):
        from .. import cli_hooks

        if not cli_hooks.ledger_refresh(ctx.corpus_root, after="upgrade run", log=log):
            print("identity ledger refresh FAILED after the upgrade; the previous ledger stays")
            return 4
    return 0


def _cmd_rerun(
    runner: UpgradeRunner, ctx: MigrationContext, args: argparse.Namespace, log: logging.Logger
) -> int:
    from . import outcome_hook

    try:
        episodes = args.episodes.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        log.error("upgrade rerun: the episodes file is unreadable: %s", exc)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    accept = Path(args.accept_plan_diff) if args.accept_plan_diff else None
    try:
        result = runner.rerun(args.migration, episodes, ctx, stamp=stamp, accept_path=accept)
    except outcome_hook.HookError as exc:
        print(f"OUTCOME HOOK: {exc}", file=sys.stderr)
        return exc.code
    except RuntimeError as exc:
        log.error("upgrade rerun refused: the corpus is in use: %s", exc)
        return 1
    payload = {
        "id": result.migration_id,
        "applied": result.applied,
        "dry_run": result.dry_run,
        "message": result.message,
        "details": result.details,
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        tag = "DRY-RUN" if result.dry_run else "rerun"
        print(f"  [{tag}] {result.migration_id}: {result.message}")
    if result.applied and not result.dry_run:
        print(
            "Not run by rerun, for the named episodes: the identity ledger refresh, the "
            "incremental search index, their enrichment."
        )
    return 0


#: Exit code when a migration on rows committed and an after-commit surface failed (RFC-135 §6);
#: 4 is taken on the one-shot path.
EXIT_AFTER_COMMIT = 6


def _row_migrations() -> list:
    from .registry import get_migrations
    from .rows import RowMigration

    return [m for m in get_migrations() if isinstance(m, RowMigration)]


def _confirm_rows(what: str, args: argparse.Namespace, log: logging.Logger) -> bool:
    if args.dry_run or args.yes:
        return True
    if not sys.stdin.isatty():
        log.error("Refusing to %s without confirmation; pass --yes for automation.", what)
        return False
    return input(f"{what}? [y/N] ").strip().lower() in ("y", "yes")


def _print_rows_outcome(outcome: RunOutcome, as_json: bool) -> None:
    if as_json:
        payload = asdict(outcome)
        payload["item_ids"] = sorted(outcome.item_ids)
        print(json.dumps(payload, indent=2, default=str))
        return
    print(
        f"  [{outcome.kind}] run {outcome.run_id}: {outcome.status}, "
        f"{outcome.receipts} receipt(s), {len(outcome.item_ids)} item(s)"
    )


def _after_commit_exit(natural_id: str, failed: List[str]) -> int:
    if not failed:
        return 0
    print(
        f"after-commit step(s) failed ({', '.join(failed)}); the migration stays committed; "
        f"re-run them: podcast_scraper upgrade surfaces --migration {natural_id}",
        file=sys.stderr,
    )
    return EXIT_AFTER_COMMIT


def _rows_call(
    fn: Callable[[], RunOutcome], log: logging.Logger
) -> Tuple[Optional[RunOutcome], int]:
    """Run ``fn`` (a call into ``upgrade.rows``); map its refusals to the CLI's exit codes."""
    from . import outcome_hook
    from .rows import RowsRefused, UndoRefused, VerifyFailed

    try:
        return fn(), 0
    except outcome_hook.HookError as exc:
        print(f"OUTCOME HOOK: {exc}", file=sys.stderr)
        return None, exc.code
    except UndoRefused as exc:
        print(f"UNDO REFUSED, nothing restored: {exc}", file=sys.stderr)
        for row in exc.refused:
            print(f"  changed since the apply: {row}", file=sys.stderr)
        return None, 1
    except RowsRefused as exc:
        log.error("Refused: %s", exc)
        return None, 1
    except VerifyFailed as exc:
        print(f"VERIFY FAILED, rolled back: {exc}", file=sys.stderr)
        return None, 1


def _cmd_run_rows(args: argparse.Namespace, log: logging.Logger) -> int:
    from .rows import DbStateStore, migrator_engine, prepare_regime, run_migration

    engine = migrator_engine()
    try:
        applied = DbStateStore(engine).applied_migration_ids()
        pending = [m for m in _row_migrations() if m.id not in applied]
        if not pending:
            print("Up to date — no pending migration on rows.")
            return 0
        mig = pending[0]
        if not _confirm_rows(f"Apply {mig.id} on rows", args, log):
            print("Aborted.")
            return 1
        accept = Path(args.accept_plan_diff) if args.accept_plan_diff else None

        def call() -> RunOutcome:
            regime = prepare_regime(mig, applied, [m.id for m in pending], accept_file=accept)
            options = {}
            if getattr(args, "search_index", None) is not None:
                options["search_index"] = str(args.search_index)
            if getattr(args, "feed_snapshot", None) is not None:
                options["feed_snapshot"] = str(args.feed_snapshot)
            if getattr(args, "reply_snapshot", None) is not None:
                options["reply_snapshot"] = str(args.reply_snapshot)
            if getattr(args, "corpus_dir", None):
                # 0079 reads the operations files under it (--corpus-dir, $CORPUS_DIR, $OUTPUT_DIR).
                options["corpus_dir"] = str(Path(args.corpus_dir).expanduser().resolve())
            return run_migration(engine, mig, dry_run=args.dry_run, regime=regime, options=options)

        outcome, code = _rows_call(call, log)
        if outcome is None:
            return code
        _print_rows_outcome(outcome, args.json)
        if len(pending) > 1:
            print(
                f"{len(pending) - 1} more pending on rows; each runs on its own.", file=sys.stderr
            )
        after = _after_commit_exit(mig.id, outcome.after_commit_failed)
        if outcome.outcome_failed:
            from . import outcome_hook

            if args.dry_run:
                print(
                    f"OUTCOME HOOK: {mig.id}: dry run: the outcome would not be the measured one "
                    f"({len(outcome.outcome_failed)}): {outcome.outcome_failed[:5]}; "
                    "nothing applied",
                    file=sys.stderr,
                )
                return outcome_hook.EXIT_OUTCOME
            print(
                f"OUTCOME HOOK: {mig.id}: applied, and the outcome is not the measured one "
                f"({len(outcome.outcome_failed)}): {outcome.outcome_failed[:5]}; "
                f"undo: podcast_scraper upgrade undo --migration {mig.id}",
                file=sys.stderr,
            )
            return outcome_hook.EXIT_OUTCOME
        return after
    finally:
        engine.dispose()


def _cmd_undo(args: argparse.Namespace, log: logging.Logger) -> int:
    from .rows import migrator_engine, undo_migration

    if not _confirm_rows(f"Undo {args.migration} on rows", args, log):
        print("Aborted.")
        return 1
    engine = migrator_engine()
    try:
        outcome, code = _rows_call(
            lambda: undo_migration(engine, args.migration, dry_run=args.dry_run), log
        )
        if outcome is None:
            return code
        _print_rows_outcome(outcome, args.json)
        return _after_commit_exit(args.migration, outcome.after_commit_failed)
    finally:
        engine.dispose()


def _cmd_surfaces(args: argparse.Namespace, log: logging.Logger) -> int:
    from .rows import migrator_engine, rerun_after_commit

    engine = migrator_engine()
    try:
        outcome, code = _rows_call(lambda: rerun_after_commit(engine, args.migration), log)
        if outcome is None:
            return code
        _print_rows_outcome(outcome, args.json)
        return _after_commit_exit(args.migration, outcome.after_commit_failed)
    finally:
        engine.dispose()


def _cmd_feed_snapshot(args: argparse.Namespace) -> int:
    from podcast_scraper.db.engines import corpus_ro_engine

    from .migrations.m0063_podcasting_tags import snapshot_feeds

    engine = corpus_ro_engine()
    try:
        manifest = snapshot_feeds(engine, args.out, timeout=args.timeout)
    finally:
        engine.dispose()
    sources = manifest["sources"]
    failed = sorted(k for k, e in sources.items() if not e.get("file"))
    print(f"{len(sources) - len(failed)} of {len(sources)} feeds copied to {args.out}")
    for natural_id in failed:
        print(f"  not copied: {natural_id}: {sources[natural_id].get('error')}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_reply_snapshot(args: argparse.Namespace) -> int:
    from podcast_scraper.db.engines import corpus_ro_engine

    from .migrations.m0068_summaries_from_stored_replies import make_reply_snapshot

    engine = corpus_ro_engine()
    try:
        manifest = make_reply_snapshot(engine, args.replies, args.out)
    finally:
        engine.dispose()
    print(f"{len(manifest['items'])} replies copied to {args.out}")
    for natural_id, reason in sorted(manifest["omitted"].items()):
        print(f"  left out: {natural_id}: {reason}", file=sys.stderr)
    return 0


def run_upgrade_cli(args: argparse.Namespace, log: logging.Logger) -> int:
    """Dispatch a parsed ``upgrade`` namespace to its subcommand handler."""
    from podcast_scraper.db.settings import DatabaseNotConfigured

    sub = args.upgrade_subcommand
    try:
        if sub == "run" and getattr(args, "database", False):
            return _cmd_run_rows(args, log)
        if sub == "undo":
            return _cmd_undo(args, log)
        if sub == "surfaces":
            return _cmd_surfaces(args, log)
        if sub == "feed-snapshot":
            return _cmd_feed_snapshot(args)
        if sub == "reply-snapshot":
            return _cmd_reply_snapshot(args)
    except DatabaseNotConfigured as exc:
        log.error("%s", exc)
        return 1
    corpus_root = _resolve_corpus_root(args, log)
    if corpus_root is None:
        return 1
    runner = _runner_for(corpus_root)
    ctx = MigrationContext(
        corpus_root=corpus_root,
        dry_run=getattr(args, "dry_run", False),
        logger=log,
    )

    sub = args.upgrade_subcommand
    if sub == "status":
        return _cmd_status(runner, args.json, log)
    if sub == "list":
        return _cmd_list(runner, args.json)
    if sub == "verify":
        return _cmd_verify(runner, ctx, args.json, getattr(args, "only", None))
    if sub == "run":
        return _cmd_run(runner, ctx, args, log)
    if sub == "rerun":
        return _cmd_rerun(runner, ctx, args, log)
    log.error("Unknown upgrade subcommand: %s", sub)
    return 1
