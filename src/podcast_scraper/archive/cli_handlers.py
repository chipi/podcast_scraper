"""``archive pull`` — fetch archived episode audio from the storage backend (#1199).

The #947 raw-audio archive is keyed by ``sha256(guid)``; the corpus metadata
carries ``episode.guid``, so this resolves episode -> key from the corpus and
downloads with human-meaningful names (``<feed>/<NNNN> - <title>.<ext>``) via the
same backend the pipeline writes with — local filesystem or an rclone remote
(Hetzner Storage Box / S3). Selectors scope the pull; ``--dry-run`` previews.

Standalone by design: the backend is built from explicit args (``--rclone-remote``
or ``--local-root``), not the full pipeline config, so it runs the same on a
laptop or the prod box.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from ..utils.utc import utc_day
from .offload import sweep_corpus

_SAFE = re.compile(r"[^A-Za-z0-9._ -]+")
_SIZE_RE = re.compile(r"[?&]size=(\d+)")


def _safe(name: str, fallback: str = "untitled") -> str:
    cleaned = _SAFE.sub("", str(name or "")).strip().strip(".") or fallback
    return cleaned[:120]


def _ext_from(media_url: str, media_type: str) -> str:
    for cand in (os.path.splitext((media_url or "").split("?")[0])[1], ""):
        if (
            cand
            and 1 < len(cand) <= 5
            and cand.lower()
            in (
                ".mp3",
                ".m4a",
                ".aac",
                ".ogg",
                ".opus",
                ".wav",
                ".flac",
                ".mp4",
            )
        ):
            return cand.lower()
    if "mp4" in (media_type or "") or "m4a" in (media_type or ""):
        return ".m4a"
    return ".mp3"


def _iter_corpus_episodes(
    corpus_dir: str, refused: Optional[List[Tuple[str, str]]] = None
) -> List[Dict[str, Any]]:
    """Unique episodes under ``corpus_dir``, each read from the guid's latest run.

    The latest run is the one whose dir name holds the greatest timestamp token
    (``runs.latest_record``); the whole name is not ordered, because a run id comes first and is
    a uuid on prod. A guid whose runs cannot be ordered is left out and appended to ``refused``
    as ``(guid, reason)``, never picked."""
    from .runs import _parse_stamp, latest_record, RunRecord

    pattern = os.path.join(corpus_dir, "feeds", "*", "run_*", "metadata", "*.metadata.json")
    records: Dict[str, List[RunRecord]] = {}
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        ep = doc.get("episode", {}) or {}
        guid = ep.get("guid")
        if not guid:
            continue
        feed = doc.get("feed", {}) or {}
        content = doc.get("content", {}) or {}
        episode = {
            "guid": guid,
            "episode_id": ep.get("episode_id") or guid,
            "title": ep.get("title") or "",
            "episode_number": ep.get("episode_number"),
            "published_date": ep.get("published_date") or "",
            "feed_title": feed.get("title") or feed.get("feed_id") or "feed",
            "feed_id": feed.get("feed_id") or "",
            "media_url": content.get("media_url") or "",
            "media_type": content.get("media_type") or "",
            "transcript_source": content.get("transcript_source"),
            "audio_relpath": content.get("audio_relpath"),
        }
        stamp = _parse_stamp((doc.get("processing") or {}).get("processing_timestamp"))
        run_dir = os.path.dirname(os.path.dirname(path))
        records.setdefault(guid, []).append(RunRecord(run_dir, stamp, None, episode))
    episodes: List[Dict[str, Any]] = []
    for guid, recs in records.items():
        latest, why = latest_record(recs)
        if latest is None:
            if refused is not None:
                refused.append((guid, why))
            continue
        episodes.append(latest.payload)
    return episodes


def _report_refused(label: str, refused: List[Tuple[str, str]]) -> None:
    """Say which episodes were left out because their runs cannot be ordered."""
    if not refused:
        return
    print(f"{label}: {len(refused)} episode(s) refused, the latest run cannot be told:")
    for guid, why in refused[:10]:
        print(f"  - guid={guid}: {why}")
    if len(refused) > 10:
        print(f"  ... and {len(refused) - 10} more")


def _select(episodes: List[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    out = episodes
    if getattr(args, "feed", None):
        needle = args.feed.lower()
        out = [e for e in out if needle in (e["feed_title"] + " " + e["feed_id"]).lower()]
    if getattr(args, "episode", None):
        out = [e for e in out if args.episode in (e["episode_id"], e["guid"])]
    if getattr(args, "since", None):
        out = [e for e in out if (utc_day(e["published_date"]) or "") >= args.since]
    return out


def _dest_path(dest_dir: str, ep: Dict[str, Any], idx: int) -> str:
    num = ep.get("episode_number")
    prefix = f"{int(num):04d}" if isinstance(num, int) else f"{idx:04d}"
    fname = f"{prefix} - {_safe(ep['title'])}{_ext_from(ep['media_url'], ep['media_type'])}"
    return os.path.join(dest_dir, _safe(ep["feed_title"], "feed"), fname)


def _backend_from_args(args: argparse.Namespace):
    from ..utils.storage_backend import LocalStorageBackend, RcloneStorageBackend

    if getattr(args, "rclone_remote", None):
        return RcloneStorageBackend(
            remote=args.rclone_remote,
            base_path=getattr(args, "base_path", "") or "",
            rclone_bin=getattr(args, "rclone_bin", "rclone") or "rclone",
        )
    if getattr(args, "local_root", None):
        from pathlib import Path

        return LocalStorageBackend(Path(args.local_root))
    raise SystemExit("archive: provide a backend — --rclone-remote NAME or --local-root PATH")


def run_archive(args: argparse.Namespace) -> int:
    """Dispatch ``archive <subcommand>``."""
    sub = getattr(args, "archive_subcommand", None)
    if sub == "backfill":
        return _run_backfill(args)
    if sub == "sweep":
        return _run_sweep(args)
    if sub == "strays":
        return _run_strays(args)
    if sub == "replace":
        return _run_replace(args)
    if sub != "pull":
        print(
            f"archive: unsupported subcommand {sub!r} "
            "(expected 'pull', 'backfill', 'sweep', 'strays' or 'replace')"
        )
        return 2
    return _run_pull(args)


def _run_replace(args: argparse.Namespace) -> int:
    """Execute ``archive replace``: list the keys whose latest-run local file differs from cold's
    object (group A) and those whose older-run local file does (group B, never written to cold);
    with ``--apply``, replace exactly the group A keys listed, each verified; with
    ``--remove-stale``, delete the group B files whose cold object holds the latest run's bytes,
    each re-checked and receipted. Exit 0 when the listing (and any replace or removal)
    completed, 1 if a replace or a removal failed or was refused."""
    from ..utils.storage_backend import StorageBackendError
    from . import replace

    backend = _backend_from_args(args)
    try:
        entries = replace.plan_replace(args.corpus, backend)
    except StorageBackendError as exc:
        print(f"archive replace: {exc}")
        return 2
    if args.apply:
        replace.apply_replace(args.corpus, backend, entries)
    removals = replace.remove_stale(args.corpus, backend, entries) if args.remove_stale else []
    print(
        replace.format_report(
            entries, applied=bool(args.apply), remove_stale=bool(args.remove_stale)
        )
    )
    bad = (replace.FAILED, replace.REFUSED) if args.apply else (replace.FAILED,)
    if any(e.group == replace.GROUP_A and e.status in bad for e in entries):
        return 1
    return 1 if any(e.status in (replace.FAILED, replace.REFUSED) for e in removals) else 0


def _run_strays(args: argparse.Namespace) -> int:
    """Execute ``archive strays``: list leftover upload objects, and with ``--apply`` delete
    exactly that list. Exit 0 when the listing (and any delete) completed, 1 if a delete
    failed, 2 if the backend cannot list."""
    from datetime import datetime, timezone

    from ..utils.storage_backend import StorageBackendError
    from . import strays

    backend = _backend_from_args(args)
    if not hasattr(backend, "list_strays"):
        print("archive strays: needs an rclone backend (--rclone-remote)")
        return 2
    try:
        entries = backend.list_strays()
    except StorageBackendError as exc:
        print(f"archive strays: {exc}")
        return 2
    report = strays.find_strays(
        entries, now=datetime.now(timezone.utc), min_age_s=int(args.min_age_hours * 3600)
    )
    for s in report.listed:
        print(f"  {s.size:>12}  {s.modtime}  {s.rel_key}")
    if args.apply:
        strays.remove_strays(backend, report)
        for s in report.failed:
            print(f"  NOT REMOVED  {s.rel_key}")
    print(
        ("archive strays: " if args.apply else "archive strays (list only): ")
        + report.summary(applied=bool(args.apply))
    )
    return 1 if report.failed else 0


def _run_sweep(args: argparse.Namespace) -> int:
    """Execute ``archive sweep``: reclaim local audio already confirmed in cold.

    This ran at the START OF EVERY PIPELINE RUN until 2026-08-21, where it walked the whole
    corpus — one rclone round trip per episode — before the run had even applied its
    ``--reprocess-episode-ids`` work-list. A one-episode repair paid a 678-episode cost and sat
    silent for ~16 minutes. Reclaiming stranded audio is maintenance; it is not a precondition
    of processing an episode, so it lives here now and runs when an operator asks for it.

    Exit 0 whenever the pass completed. Keeping a file is a normal, reported outcome (not in
    cold, size mismatch, unknowable size) — the guards are what make this safe to run at all,
    so tripping one is not a failure.
    """
    backend = _backend_from_args(args)
    report = sweep_corpus(
        args.corpus,
        backend,
        dry_run=bool(args.dry_run),
        on_progress=lambda line: print(f"  {line}", flush=True),
    )
    print(("archive sweep (dry-run): " if args.dry_run else "archive sweep: ") + report.summary())
    if report.kept_not_in_cold:
        print(
            f"  {report.kept_not_in_cold} episode(s) KEPT — not confirmed in cold. Run "
            "`archive backfill` to put them there, then sweep again."
        )
    return 0


def _run_backfill(args: argparse.Namespace) -> int:
    """Execute ``archive backfill``: store audio the archive is missing (#1631).

    Exit code is 0 whenever the pass completed, including when episodes rolled off — those are
    a normal, reported outcome, not a failure. A non-zero code is reserved for episodes that
    failed for a retryable reason, so a scheduled re-run has something honest to key on.
    """
    from . import backfill as bf

    refused: List[Tuple[str, str]] = []
    episodes = _select(_iter_corpus_episodes(args.corpus, refused), args)
    _report_refused("archive backfill", refused)
    if not episodes:
        print("archive backfill: no matching episodes in corpus")
        return 0

    backend = _backend_from_args(args)
    # Index local originals once (run media/ + audio-cache) — this is what makes backfill
    # "move what we already have" instead of re-downloading it.
    local_lookup = bf.build_local_lookup(args.corpus)

    if args.dry_run:
        print(bf.format_dry_run(bf.plan_backfill(episodes, backend, local_lookup=local_lookup)))
        # Preview the cleanup: what local media/ the reconcile would then reclaim (already in cold).
        print("  " + sweep_corpus(args.corpus, backend, dry_run=True).summary())
        return 0

    limiter = bf.HostRateLimiter(getattr(args, "rate_limit", bf.DEFAULT_RATE_LIMIT_S))
    report = bf.BackfillReport()
    for ep in episodes:
        outcome = bf.backfill_episode(
            ep,
            backend,
            corpus_dir=args.corpus,
            force=bool(getattr(args, "force", False)),
            timeout_s=int(getattr(args, "timeout", bf.DEFAULT_TIMEOUT_S)),
            limiter=limiter,
            local_lookup=local_lookup,
            max_attempts=int(getattr(args, "max_retries", bf.DEFAULT_MAX_RETRIES)),
        )
        report.outcomes.append(outcome)
        # Stream progress: a several-hundred-episode pass must be interruptible with the
        # operator knowing exactly how far it got, not silent until the summary.
        print(f"  {outcome.outcome:<15} [{outcome.feed_title[:28]}] {outcome.title[:50]}")
    print(bf.format_result(report))
    # Cleanup sweep: reclaim local media/ now confirmed in cold — the just-harvested copies AND
    # lingering garbage from earlier runs. Corpus-wide but safe (confirmed-in-cold + size-guard).
    print("  " + sweep_corpus(args.corpus, backend, dry_run=False).summary())
    return 1 if report.counts().get(bf.FETCH_FAILED, 0) else 0


def _run_pull(args: argparse.Namespace) -> int:
    """Execute ``archive pull``: select episodes, then fetch each from the backend."""
    from ..utils import audio_cache

    refused: List[Tuple[str, str]] = []
    episodes = _select(_iter_corpus_episodes(args.corpus, refused), args)
    _report_refused("archive pull", refused)
    if not episodes:
        print("archive pull: no matching episodes in corpus")
        return 1 if refused else 0

    if args.dry_run:
        total = sum(int(m.group(1)) for e in episodes if (m := _SIZE_RE.search(e["media_url"])))
        print(f"archive pull (dry-run): {len(episodes)} episode(s)")
        if total:
            print(f"  estimated size (from feed enclosure hints): {total / 1e9:.2f} GB")
        for i, e in enumerate(episodes):
            print(f"  - {_dest_path(args.dest, e, i)}  (guid={e['guid']})")
        return 1 if refused else 0

    backend = _backend_from_args(args)
    ok = miss = skipped = 0
    for i, e in enumerate(episodes):
        dest = _dest_path(args.dest, e, i)
        if not args.force and os.path.isfile(dest) and os.path.getsize(dest) > 0:
            skipped += 1
            continue
        if audio_cache.fetch_into(backend, e["guid"], dest):
            ok += 1
            print(f"  pulled {dest}")
        else:
            miss += 1
            print(f"  MISS   {e['title'][:60]} (guid={e['guid']}) — not in archive")
    print(f"archive pull: {ok} pulled, {skipped} skipped (exists), {miss} not-in-archive")
    return 0 if miss == 0 and not refused else 1


def _add_archive_source_args(p: argparse.ArgumentParser, *, label: str) -> None:
    """The backend selector, shared so ``pull`` and ``backfill`` name it identically."""
    src = p.add_argument_group(f"archive {label} (one required)")
    src.add_argument(
        "--rclone-remote", dest="rclone_remote", help="rclone remote name (remote archive)."
    )
    src.add_argument(
        "--base-path",
        dest="base_path",
        default="podcast-audio-archive",
        help="Base path under the rclone remote.",
    )
    src.add_argument("--rclone-bin", dest="rclone_bin", default="rclone", help="rclone binary.")
    src.add_argument("--local-root", dest="local_root", help="Local archive root (local backend).")


def _add_archive_selector_args(p: argparse.ArgumentParser) -> None:
    """Episode selectors, identical across subcommands so muscle memory transfers."""
    sel = p.add_argument_group("selectors (default: all)")
    sel.add_argument("--all", action="store_true", help="Every episode (default).")
    sel.add_argument("--feed", help="Only episodes whose feed title/id contains this.")
    sel.add_argument("--episode", help="Only this episode_id or guid.")
    sel.add_argument("--since", help="Only episodes published on/after YYYY-MM-DD.")


def parse_archive_argv(argv: List[str]) -> argparse.Namespace:
    """Parse ``archive <subcommand>``: ``pull`` (read), ``backfill`` + ``sweep`` (write),
    ``strays`` (lists; ``--apply`` deletes), ``replace`` (lists; ``--apply`` overwrites)."""
    parser = argparse.ArgumentParser(prog="podcast_scraper archive")
    sub = parser.add_subparsers(dest="archive_subcommand", required=True)

    pull = sub.add_parser("pull", help="Download archived episode audio to a local directory")
    pull.add_argument("--corpus", required=True, help="Corpus root (parent of feeds/).")
    pull.add_argument("--dest", required=True, help="Local output directory for pulled audio.")
    _add_archive_source_args(pull, label="source")
    _add_archive_selector_args(pull)
    pull.add_argument(
        "--dry-run", action="store_true", help="List what would be pulled + est. size."
    )
    pull.add_argument(
        "--force", action="store_true", help="Re-download even if the dest file exists."
    )

    back = sub.add_parser(
        "backfill",
        help="Fetch missing episode audio from publishers and store it in the archive",
        description=(
            "Reconcile episode audio into the cold archive (#1631, v2 #55). Local-first: for "
            "each episode, skip if already in cold; else if a local original exists (run media/ "
            "or the audio-cache) MOVE it into cold (byte-identical, no download); else DOWNLOAD "
            "from the publisher (bounded retry + backoff). A cleanup sweep then reclaims local "
            "media/ confirmed in cold. Idempotent: safe to interrupt and re-run. Episodes aged "
            "out of a publisher's feed window are reported 'rolled_off' — a normal outcome, not "
            "a failure. Downloaded audio is re-encoded by dynamic-ad feeds and is NOT "
            "byte-identical to the transcript's audio; harvested local originals ARE. Entries "
            "are stamped accordingly. Use --dry-run to see the move-vs-download split first."
        ),
    )
    back.add_argument("--corpus", required=True, help="Corpus root (parent of feeds/).")
    _add_archive_source_args(back, label="destination")
    _add_archive_selector_args(back)
    back.add_argument(
        "--dry-run",
        action="store_true",
        help="Report per feed what would be fetched, with an estimated size. Fetches nothing.",
    )
    back.add_argument(
        "--force",
        action="store_true",
        help=(
            "Does NOT overwrite. An episode whose key cold already holds is reported "
            "'refused_exists' and nothing is written, no provenance row either (the cold "
            "backends skip an upload to an existing key, so this flag used to report a store "
            "it had not made). To replace a cold object use `archive replace`."
        ),
    )
    back.add_argument(
        "--rate-limit",
        dest="rate_limit",
        type=float,
        default=None,
        help=(
            "Minimum seconds between requests to the SAME host (default 1.0). Backfill walks "
            "hundreds of episodes concentrated on a few CDNs; do not set this to 0 against a "
            "live publisher."
        ),
    )
    back.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Per-episode download timeout in seconds (default 300).",
    )
    back.add_argument(
        "--max-retries",
        dest="max_retries",
        type=int,
        default=None,
        help=(
            "Download attempts per episode before giving up (default 3), with exponential "
            "backoff between tries. 404/410 (rolled off) are never retried. Harvested local "
            "originals and cold hits do no network I/O and are unaffected."
        ),
    )

    sweep = sub.add_parser(
        "sweep",
        help="Reclaim local episode audio that the cold archive already holds",
        description=(
            "Walk every run dir under the corpus and delete local media/ for episodes CONFIRMED "
            "in cold (same key AND same byte size). Anything unconfirmed is kept and reported. "
            "Idempotent and interruptible.\n\n"
            "Until 2026-08-21 this ran at the start of every pipeline run, where it cost a "
            "whole-corpus pass of rclone round trips before the run applied its episode "
            "work-list — a one-episode repair waited ~16 minutes for maintenance it never asked "
            "for. Use --dry-run first: it reports exactly what would be reclaimed and deletes "
            "nothing."
        ),
    )
    sweep.add_argument("--corpus", required=True, help="Corpus root (parent of feeds/).")
    _add_archive_source_args(sweep, label="source")
    sweep.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be reclaimed and how much. Deletes nothing.",
    )

    strays_p = sub.add_parser(
        "strays",
        help="List leftover upload objects in the cold archive; --apply deletes that list",
        description=(
            "List every `.partial` rclone left and every attempt's `.upload` temporary under "
            "the base path that is older than --min-age-hours (#216). Without --apply nothing "
            "is deleted. With --apply, exactly the objects listed in this run are deleted, one "
            "at a time. Run --apply only on the operator's go, after reading the list."
        ),
    )
    _add_archive_source_args(strays_p, label="source")
    strays_p.add_argument(
        "--min-age-hours",
        dest="min_age_hours",
        type=float,
        default=24.0,
        help="List only objects older than this (default 24), so no live upload is touched.",
    )
    strays_p.add_argument(
        "--apply", action="store_true", help="Delete the listed objects. Default: list only."
    )

    replace_p = sub.add_parser(
        "replace",
        help="Replace cold objects with the latest run's local audio; dry run unless --apply",
        description=(
            "For each episode whose cold object differs in size from a local file: group A, the "
            "local file is the one the episode's LATEST run names; --apply overwrites the cold "
            "object with it through a temporary key, a size check and a sha256 check, and "
            "appends a receipt (old size and modtime, new size and sha256, the backup key) to "
            ".podcast_scraper/audio-archive-replacements.jsonl. Group B, the local file is an "
            "older run's: cold is never written for it. The plan checks cold against the latest "
            "run's file instead: when that file is on disk and its size and sha256 equal cold's, "
            "the older file is a stale copy (stale_local); otherwise it is refused, or reported "
            "when the latest run's file is not on disk. --remove-stale deletes the stale_local "
            "files, each re-checked right before the delete, and appends a receipt to "
            ".podcast_scraper/audio-archive-stale-removals.jsonl. An episode whose latest run "
            "cannot be told, or whose local file has another extension than the cold key, is "
            "refused. Without --apply and --remove-stale nothing is written. Run either only on "
            "the operator's go, after reading the list."
        ),
    )
    replace_p.add_argument("--corpus", required=True, help="Corpus root (parent of feeds/).")
    _add_archive_source_args(replace_p, label="destination")
    replace_p.add_argument(
        "--apply", action="store_true", help="Replace the listed group A objects. Default: list."
    )
    replace_p.add_argument(
        "--remove-stale",
        action="store_true",
        help=(
            "Delete the group B local files marked stale_local (cold holds the latest run's "
            "bytes), each re-checked right before the delete and receipted. Default: list."
        ),
    )

    ns = parser.parse_args(argv)
    if getattr(ns, "archive_subcommand", None) == "backfill":
        from .backfill import DEFAULT_MAX_RETRIES, DEFAULT_RATE_LIMIT_S, DEFAULT_TIMEOUT_S

        if ns.rate_limit is None:
            ns.rate_limit = DEFAULT_RATE_LIMIT_S
        if ns.timeout is None:
            ns.timeout = DEFAULT_TIMEOUT_S
        if ns.max_retries is None:
            ns.max_retries = DEFAULT_MAX_RETRIES
    ns.command = "archive"
    return ns
