#!/usr/bin/env python3
"""Measure one migration on a copy of a snapshot clone and decide its class (the change gate).

    python scripts/measure/corpus_change_gate.py --migration 0031_named_voices_shown \\
        --clone <snapshot clone> --work <empty dir for the copy> \\
        --out docs/wip/changes/0031_named_voices_shown.gate.json

The clone is never written: it is copied to ``--work``, the scoreboard is taken on the clone, the
migration is applied to the copy alone (nothing else from the registry), its ``verify`` is read, the
scoreboard is taken again, and every file whose bytes changed is listed. The class is FULL when a
written file is a content file or changed a content key (``change_gate.classify_written``), or when
any gating scoreboard number moved (``change_gate.gating_moves``); otherwise LIGHT. The report is
what the landing check reads; a record that says light while this says full cannot land.

Bookkeeping the upgrade runner writes for every migration (``.podcast_scraper/``, the receipts
``*.jsonl`` at the corpus root) is not counted as the migration's output.

A migration on rows (RFC-135) is measured with ``--database-url`` on a restored copy of prod's
dump instead of ``--clone``/``--work``: the apply runs in a transaction that is rolled back, the
plan and the row scoreboard's deltas come from it, and any row written makes the class FULL.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from podcast_scraper.quality.change_gate import (  # noqa: E402
    classify_written,
    gating_moves,
    load_config,
)
from podcast_scraper.quality.scoreboard import (  # noqa: E402
    gating_metrics,
    require_scoreboard,
    score_corpus,
    ScoreboardMissing,
)
from podcast_scraper.upgrade import outcome_hook  # noqa: E402
from podcast_scraper.upgrade.migration import MigrationContext  # noqa: E402
from podcast_scraper.upgrade.registry import get_migrations  # noqa: E402
from podcast_scraper.upgrade.state import FilesystemStateStore  # noqa: E402
from podcast_scraper.utils.utc import utc_iso, utc_now  # noqa: E402


def _hashes(root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".podcast_scraper/") or ("/" not in rel and rel.endswith(".jsonl")):
            continue
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _verdicts_sha(migration: Any) -> Optional[str]:
    mod = importlib.import_module(type(migration).__module__)
    vf = getattr(mod, "verdicts_file", None)
    return (
        hashlib.sha256(vf().read_bytes()).hexdigest() if callable(vf) and vf().is_file() else None
    )


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def _read(path: Path) -> Optional[bytes]:
    return path.read_bytes() if path.is_file() else None


_COUNT = re.compile(r"(\d+)\s*([^\d,;:]*)")


def _message_counts(message: str) -> Dict[str, int]:
    """The counts a verify message carries. ``verify`` returns only ``(ok, message)``, so the
    numbers are read out of the text, each keyed by the words after it ("46 episode(s) refused"
    -> ``episode(s) refused``); a repeated key gets ``#2``, ``#3``."""
    out: Dict[str, int] = {}
    for num, label in _COUNT.findall(message):
        key = " ".join(label.split()) or "count"
        base, n = key, 1
        while key in out:
            n += 1
            key = f"{base} #{n}"
        out[key] = int(num)
    return out


def _count_moves(before: str, after: str) -> Dict[str, Dict[str, int]]:
    b, a = _message_counts(before), _message_counts(after)
    return {
        k: {"before": b[k], "after": a[k], "delta": a[k] - b[k]}
        for k in sorted(b.keys() & a.keys())
        if b[k] != a[k]
    }


def _verify_all(
    mid: str, applied: Any, clone: Path, work: Path
) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]]]:
    """``upgrade verify`` as prod runs it (runbook step 5): every migration in the clone's ledger
    plus this one, on the copy after the apply. A failing check is run again on the untouched
    clone, so a failure this migration caused (2026-10-27: 0035 left 0030's ad cut stale on 2
    episodes, seen only on prod) is told apart from one the snapshot already had. Report only;
    the exit code is unchanged."""
    out: List[Dict[str, Any]] = []
    regressions: List[str] = []
    moves: List[Dict[str, Any]] = []
    for m in get_migrations():
        if m.id not in applied and m.id != mid:
            continue
        ok, msg = m.verify(MigrationContext(corpus_root=work))
        row: Dict[str, Any] = {"id": m.id, "ok": ok, "message": msg}
        if not ok and m.id != mid:
            before_ok, before_msg = m.verify(MigrationContext(corpus_root=clone))
            row["on_clone"] = {"ok": before_ok, "message": before_msg}
            if before_ok:
                regressions.append(m.id)
            else:
                # failing on both sides: a worse count (0049: 46 -> 47 refused) is no flip
                # to ok -> failing, so it needs its own field; the reviewer judges it
                # any text change counts: a count seen on one side only, or a reworded message,
                # slips past the parsed deltas
                if before_msg != msg:
                    moves.append(
                        {
                            "migration": m.id,
                            "before_message": before_msg,
                            "after_message": msg,
                            "counts": _count_moves(before_msg, msg),
                        }
                    )
        out.append(row)
    return out, regressions, moves


def _targets(plan: Optional[List[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """What a plan still targets: its episodes and its counters summed. For a reviewed-list
    migration the counters are its listed voices, so before and after is the wrong-person row the
    gold cannot give for episodes it does not cover; ``None`` when there is no comparable plan."""
    if plan is None:
        return None
    counts: Dict[str, int] = {}
    for row in plan:
        for k, v in (row.get("counts") or {}).items():
            if k != "refused" and not k.startswith("refused: ") and isinstance(v, int):
                counts[k] = counts.get(k, 0) + v
    return {"episodes": len(plan), "counts": dict(sorted(counts.items()))}


def _plan_or_none(migration: Any, root: Path) -> Optional[List[Dict[str, Any]]]:
    try:
        rows: List[Dict[str, Any]] = outcome_hook.episode_plan(migration, root)
    except outcome_hook.HookError:
        return None
    return rows


def rows_gate(
    migration: Any,
    database_url: str,
    snapshot: str,
    out: Path,
    options: Optional[Dict[str, Any]] = None,
) -> int:
    """The gate for a migration on rows (RFC-135 §5): measured on a restored copy of prod's dump
    inside a transaction that is rolled back, so the copy is never written."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.upgrade import rows

    if not isinstance(migration, rows.RowMigration):
        print(f"{migration.id} is a migration on files: give --clone and --work", file=sys.stderr)
        return 2
    engine = create_engine(normalize_url(database_url))
    try:
        report = rows.gate_report(engine, migration, snapshot=snapshot, options=options)
    except rows.VerifyFailed as exc:
        print(f"VERIFY FAILED on the copy: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    report.update(
        measured_at=utc_iso(utc_now().replace(microsecond=0)),
        clone=make_url(normalize_url(database_url)).render_as_string(hide_password=True),
        code={"sha": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))},
    )
    # The per-key map the plan's inputs_sha256 hashes stays beside the report, git-ignored: the
    # report is committed with the record, and 0066's map is 40 MB.
    inputs = report.pop("plan_inputs")
    side = out.with_suffix(".inputs.json")
    side.write_text(json.dumps(inputs, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("computed_class", "gating_moves", "rows_changed")}))
    print(f"report: {out}")
    return 0


def missing_earlier(migration: Any, applied: set[str]) -> list[str]:
    """The files migrations before ``migration`` that the clone's ledger lacks. A rows migration
    records in the rows store, never in a files ledger (the runner skips it), so it is not
    asked for here."""
    return [
        m.id
        for m in get_migrations()
        if m.id < migration.id and getattr(m, "kind", None) != "rows" and m.id not in applied
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--migration", required=True, help="registered migration id")
    ap.add_argument("--clone", type=Path, help="snapshot clone (never written)")
    ap.add_argument("--work", type=Path, help="where the copy is made (must not exist)")
    ap.add_argument(
        "--database-url",
        default=None,
        help="a migration on rows: a restored copy of prod's dump, measured in a rolled-back "
        "transaction (never written); replaces --clone and --work",
    )
    ap.add_argument(
        "--search-index",
        type=Path,
        default=None,
        help="with --database-url: the copy of prod's LanceDB index taken with the dump, for a "
        "migration on rows that reads it (0055)",
    )
    ap.add_argument(
        "--feed-snapshot",
        type=Path,
        default=None,
        help="with --database-url: the copy of the feeds a migration on rows reads its tags from "
        "(0063; made by `upgrade feed-snapshot`)",
    )
    ap.add_argument(
        "--reply-snapshot",
        type=Path,
        default=None,
        help="with --database-url: the copy of the stored summary replies a migration on rows "
        "rebuilds summaries from (0068; made by `upgrade reply-snapshot`)",
    )
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="with --database-url: the copy of the corpus files a migration on rows reads its "
        "history from (0079; `upgrade run --corpus-dir`)",
    )
    ap.add_argument("--out", required=True, type=Path, help="gate report JSON")
    ap.add_argument("--snapshot", required=True, help="the snapshot id the clone was made from")
    args = ap.parse_args()

    config = load_config(REPO)
    migration = next((m for m in get_migrations() if m.id == args.migration), None)
    if migration is None:
        print(f"not registered: {args.migration}", file=sys.stderr)
        return 2
    if args.database_url:
        options = {"search_index": str(args.search_index)} if args.search_index else {}
        if args.feed_snapshot:
            options["feed_snapshot"] = str(args.feed_snapshot)
        if args.reply_snapshot:
            options["reply_snapshot"] = str(args.reply_snapshot)
        if args.corpus_dir:
            options["corpus_dir"] = str(args.corpus_dir)
        return rows_gate(migration, args.database_url, args.snapshot, args.out, options)
    if args.clone is None or args.work is None:
        print("--clone and --work are required (or --database-url for rows)", file=sys.stderr)
        return 2
    if getattr(migration, "kind", None) == "rows":
        print(f"{migration.id} is a migration on rows: give --database-url", file=sys.stderr)
        return 2
    if args.work.exists():
        print(f"--work must not exist: {args.work}", file=sys.stderr)
        return 2
    try:
        require_scoreboard(args.clone)
    except ScoreboardMissing as exc:
        print(str(exc), file=sys.stderr)
        return 2
    metrics = gating_metrics()
    # The outcome records the migrations the clone held; its ledger must say so truthfully (a
    # migration applied directly, as this script applies, is not in the ledger by itself).
    applied = FilesystemStateStore(args.clone).applied_migration_ids()
    earlier = missing_earlier(migration, set(applied))
    if earlier:
        print(f"the clone's ledger lacks {earlier}: record them first", file=sys.stderr)
        return 2
    shutil.copytree(args.clone, args.work, symlinks=True)
    print(f"copied {args.clone} -> {args.work}", flush=True)
    before_hash = _hashes(args.work)
    before = score_corpus(args.clone)["total"]
    before_ep = outcome_hook.score_by_episode(args.work)
    planned = _plan_or_none(migration, args.work)
    plan = planned if planned is not None else []
    if planned is None:
        print("no comparable plan: the migration has no usable dry_run_report", file=sys.stderr)
    result = migration.apply(MigrationContext(corpus_root=args.work))
    ok, message = migration.verify(MigrationContext(corpus_root=args.work))
    verify_all, regressions, count_moves = _verify_all(migration.id, applied, args.clone, args.work)
    left = _plan_or_none(migration, args.work)
    after = score_corpus(args.work)["total"]
    after_ep = outcome_hook.score_by_episode(args.work)
    after_hash = _hashes(args.work)
    changed = sorted(
        rel
        for rel in set(before_hash) | set(after_hash)
        if before_hash.get(rel) != after_hash.get(rel)
    )
    written = [(rel, _read(args.clone / rel), _read(args.work / rel)) for rel in changed]
    file_class, reasons = classify_written(written, config)
    moves = gating_moves(before, after, metrics)
    computed = "full" if file_class == "full" or moves else "light"
    by_suffix: Dict[str, int] = {}
    for rel in changed:
        name = rel.split("/")[-1]
        parts = name.split(".")
        suffix = "." + ".".join(parts[-2:]) if len(parts) > 2 else "." + parts[-1]
        by_suffix[suffix] = by_suffix.get(suffix, 0) + 1
    report = {
        "migration": args.migration,
        "measured_at": utc_iso(utc_now().replace(microsecond=0)),
        "computed_class": computed,
        "why": (reasons[:20] + [f"gating number moved: {k} {v:+d}" for k, v in moves.items()])
        or ["no content file or key written, no gating number moved"],
        "gating_moves": moves,
        "scoreboard_before": before,
        "scoreboard_after": after,
        "files_changed": len(changed),
        "files_changed_by_suffix": dict(sorted(by_suffix.items())),
        "apply_message": result.message,
        "verify": {"ok": ok, "message": message},
        "verify_all": verify_all,
        "verify_regressions": regressions,
        "verify_count_moves": count_moves,
        "clone": str(args.clone),
        "code": {"sha": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))},
        "snapshot": args.snapshot,
        "applied_before": sorted(applied),
        "code_digest": outcome_hook.migration_digest(migration),
        "verdicts_sha256": _verdicts_sha(migration),
        "gating_metrics": metrics,
        "episode_deltas": outcome_hook.deltas(before_ep, after_ep, metrics),
        "plan": plan,
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "targets": {"before": _targets(planned), "after": _targets(left)},
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("computed_class", "gating_moves", "files_changed")}))
    failing = [v["id"] for v in verify_all if not v["ok"]]
    print(f"upgrade verify, all applied: {len(verify_all) - len(failing)} ok, failing {failing}")
    print(f"targets before -> after: {report['targets']}")
    if regressions:
        print(f"VERIFY REGRESSIONS (ok on the clone, failing after this migration): {regressions}")
    if count_moves:
        print(
            f"VERIFY COUNT MOVES (failing on the clone and after, message differs): {count_moves}"
        )
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
