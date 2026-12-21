"""0079 — the operations files' history becomes rows (batch 3 item 46's backfill, on rows).

Item 46 moved the readers of six operations files to rows when the pipeline database is
configured: the incident log, the parked state, the language refusals, the processing manifests,
the show events and the run indexes (``corpus-status``). Item 38's writers write the rows from the
deploy on; the history before it is only in the files. This copies it, each file kind into the
row its live writer (``db/operations_rows.py``) writes:

- ``corpus_incidents.jsonl`` at the corpus root and in run directories → ``corpus_incidents``;
- ``parked_episodes.json`` → ``parked_items``;
- ``.language_refusals/<sha1 of the episode id>.json`` whose id a metadata file holds →
  ``run_item_outcomes`` (``language_refused``);
- ``*.manifest.json`` → ``processing_manifests``, by (episode id, run directory name);
- ``show_events/*.jsonl`` → ``source_events``;
- each run ``index.json``'s ``ok`` and ``failed`` entries the run's status map held →
  ``run_item_outcomes``.

The corpus is ``upgrade run --database --corpus-dir PATH`` (``ctx.options["corpus_dir"]``); the
run is refused without it. Rows a pipeline job wrote before 0079 (live rows) are never changed:
history is added where no row stands for it, by natural key (park key; episode and run
directory; run, episode and outcome), and for incidents and show events, which have none, only
before the table's oldest row (a live job writes each one to its file and its row). The files are
only read. Undo deletes the rows from the receipts. Record:
``docs/wip/changes/0079_operations_rows_from_files.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import func, select
from sqlalchemy.engine import Connection

from ...db import operations_rows as ops
from ...db.corpus_keys import source_natural_id
from ...db.corpus_writer import item_id_for
from ...db.schema import (
    corpus_incidents,
    ingestion_runs,
    parked_items,
    processing_manifests,
    run_item_outcomes,
    source_events,
    sources,
)
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0079_operations_rows_from_files"
TABLES = (corpus_incidents, parked_items, processing_manifests, run_item_outcomes, source_events)
_RUN_UUID = re.compile(
    r"^run_([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_", re.IGNORECASE
)
#: An index entry the run's status map held names one of these (``run_index.py``, the entry).
_MAP_TRACE = ("error_type", "error_message", "error_stage")
_MANIFEST_DEFAULTS: Dict[str, Any] = {"stages": {}, "quality_flags": [], "cost_usd_total": 0}


def run_keys(run_dir: str, *first: Optional[str]) -> List[str]:
    """The ``ingestion_runs`` keys a run directory may be under: ``first`` (a key the file states),
    the uuid in its name (a run given ``--run-id``), then the name (``orchestration._run_key``)."""
    found = _RUN_UUID.match(run_dir)
    keys = [k for k in first if k] + ([found.group(1)] if found else []) + [run_dir]
    return list(dict.fromkeys(keys))


def _moment(raw: Any) -> Optional[datetime]:
    """An ISO time as a datetime (UTC when it states no offset), else ``None``."""
    if not raw:
        return None
    try:
        found = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return found if found.tzinfo else found.replace(tzinfo=timezone.utc)


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RowsRefused(f"{MIGRATION_ID}: {path} is not readable JSON ({exc})") from exc


def _lines(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """``(line number, record)`` of each non-blank line; a line that is not a JSON object refuses
    the run (the file reader skips none either: a line lost here would be lost silently)."""
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise RowsRefused(f"{MIGRATION_ID}: {path}:{n} is not JSON ({exc})") from exc
        if not isinstance(record, dict):
            raise RowsRefused(f"{MIGRATION_ID}: {path}:{n} is not a JSON object")
        yield n, record


@dataclass
class _Feed:
    """A ``feeds/<dir>``: its feed URL and source row from ``show.json`` (``None`` without it)."""

    url: Optional[str] = None
    source_id: Optional[int] = None


@dataclass
class _Expected:
    """What the table held before the run, what the apply wrote, and what the readers must read
    after it, for the verify."""

    counts: Dict[str, int] = field(default_factory=dict)
    #: table name → its rows before the run (the live rows), each kept byte-equal.
    live: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    #: the open park entries after the run: the live ones and the ones written.
    parked: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    refusals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    manifests: Dict[Tuple[str, str], Dict[str, Any]] = field(default_factory=dict)
    #: source natural id → its runs' events newest run first, live and written merged by time.
    events: Dict[str, List[List[Dict[str, Any]]]] = field(default_factory=dict)
    #: the runs outcomes were written for; each one's failed rows are checked against its summary.
    runs: Set[int] = field(default_factory=set)


#: The reasons a file entry is not written that the counts always name, 0 included.
_ALWAYS_COUNTED = (
    "incident_at_or_after_cutoff",
    "incident_undated",
    "event_at_or_after_cutoff",
    "event_undated",
    "parked_live_row",
    "manifest_live_row",
    "outcome_live_row",
)


def _snapshot(conn: Connection, table: Any) -> List[Dict[str, Any]]:
    keys = list(table.primary_key.columns)
    return [dict(r._mapping) for r in conn.execute(select(table).order_by(*keys))]


def _oldest(conn: Connection, table: Any) -> Optional[datetime]:
    found: Optional[datetime] = conn.execute(select(func.min(table.c.created_at))).scalar_one()
    return found


class OperationsRowsFromFilesMigration(RowMigration):
    """0079: the six operations files' history, as the rows their live writers write."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0078.
    to_version = "2.8.29"
    description = "Copy the operations files' history into their rows (item 46's backfill)"

    def __init__(self) -> None:
        self._expected = _Expected()
        self._runs: Dict[Tuple[Tuple[str, ...], Optional[str]], Optional[int]] = {}
        self._outcome_keys: Set[Tuple[int, str, str]] = set()

    # --- lookups

    def _run_id(
        self, conn: Connection, keys: Sequence[str], feed_url: Optional[str]
    ) -> Optional[int]:
        """The run row of the first key that has one, as the live writer resolves it."""
        cache = (tuple(keys), feed_url)
        if cache not in self._runs:
            found = None
            for key in keys:
                found = ops.resolve_run_id(conn, key, feed_url)
                if found is not None:
                    break
            self._runs[cache] = found
        return self._runs[cache]

    def _feeds(self, conn: Connection, corpus: Path) -> Dict[Path, _Feed]:
        out: Dict[Path, _Feed] = {}
        for feed_dir in sorted(p for p in (corpus / "feeds").glob("*") if p.is_dir()):
            show = feed_dir / "show.json"
            if not show.is_file():
                out[feed_dir] = _Feed()
                continue
            doc = _json(show)
            block = (doc.get("feed") or {}) if isinstance(doc, dict) else {}
            feed_id = block.get("feed_id")
            source_id = (
                conn.execute(
                    select(sources.c.source_id).where(
                        sources.c.natural_id == source_natural_id({"feed": {"feed_id": feed_id}})
                    )
                ).scalar_one_or_none()
                if feed_id
                else None
            )
            out[feed_dir] = _Feed(url=block.get("url"), source_id=source_id)
        return out

    # --- the apply

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Copy each file kind into its rows around the live rows (record, revision 1): a live row
        is never changed; history is added by natural key, and for incidents and events only
        before the table's oldest row. Refused without ``corpus_dir``."""
        raw = ctx.options.get("corpus_dir")
        if not raw:
            raise RowsRefused(f"{self.id}: needs the corpus (corpus_dir, --corpus-dir)")
        corpus = Path(str(raw))
        if not (corpus / "feeds").is_dir():
            raise RowsRefused(f"{self.id}: corpus_dir {corpus} has no feeds/")
        conn = ctx.conn
        self._expected, self._runs = _Expected(), {}
        self._expected.live = {t.name: _snapshot(conn, t) for t in TABLES}
        self._outcome_keys = {
            (int(r["run_id"]), str((r["detail"] or {}).get("episode_id")), str(r["outcome"]))
            for r in self._expected.live["run_item_outcomes"]
        }
        self._expected.parked = {
            key: {**entry, "parked_at": _moment(entry.get("parked_at"))}
            for key, entry in ops.park_entries(conn=conn).items()
        }
        feeds = self._feeds(conn, corpus)
        skipped: Dict[str, int] = dict.fromkeys(_ALWAYS_COUNTED, 0)

        def skip(reason: str, n: int = 1) -> None:
            skipped[reason] = skipped.get(reason, 0) + n

        self._incidents(ctx, corpus, feeds, skip)
        self._parked(ctx, corpus, skip)
        self._refusals(ctx, corpus, feeds, skip)
        self._manifests(ctx, corpus, skip)
        self._events(ctx, feeds, skip)
        self._outcomes(ctx, corpus, feeds, skip)
        counts = {t.name: self._expected.counts.get(t.name, 0) for t in TABLES}
        live = sum(len(rows) for rows in self._expected.live.values())
        written = ", ".join(f"{n} {name}" for name, n in counts.items())
        return RowResult(
            message=f"{written} copied from the files under {corpus}, around {live} live row(s)",
            counts={
                **counts,
                "live_rows_before": live,
                **{f"not_written_{k}": v for k, v in sorted(skipped.items())},
            },
        )

    def _wrote(self, table: str) -> None:
        self._expected.counts[table] = self._expected.counts.get(table, 0) + 1

    def _incidents(
        self, ctx: RowContext, corpus: Path, feeds: Mapping[Path, _Feed], skip: Any
    ) -> None:
        cutoff = _oldest(ctx.conn, corpus_incidents)
        found: List[Tuple[datetime, int, Dict[str, Any], Optional[int]]] = []
        root = corpus / "corpus_incidents.jsonl"
        files = ([(root, None)] if root.is_file() else []) + [
            (path, path.parent)
            for path in sorted((corpus / "feeds").glob("*/run_*/corpus_incidents.jsonl"))
        ]
        for path, run_dir in files:
            for _n, record in _lines(path):
                own = _moment(record.get("occurred_at"))
                moment = own or _mtime(path)
                if cutoff is not None and moment >= cutoff:
                    # Dated by a file written since the cutoff, a record with no time of its own is
                    # counted apart, so the dry run shows the history it drops.
                    skip("incident_at_or_after_cutoff" if own else "incident_undated")
                    continue
                run_id = None
                if run_dir is not None:
                    url = record.get("feed_url") or feeds.get(run_dir.parent, _Feed()).url
                    run_id = self._run_id(ctx.conn, run_keys(run_dir.name), url)
                    if run_id is None:
                        skip("incident_run_id_null")
                found.append((moment, len(found), record, run_id))
        for moment, _seq, record, run_id in sorted(found, key=lambda f: (f[0], f[1])):
            ctx.rows.insert(
                "corpus_incidents",
                {
                    "run_id": run_id,
                    "scope": record.get("scope"),
                    "category": record.get("category"),
                    "stage": record.get("stage"),
                    "exception_type": record.get("exception_type"),
                    "message": record.get("message"),
                    "feed_url": record.get("feed_url"),
                    "episode_id": record.get("episode_id"),
                    "episode_idx": ops._episode_idx(record.get("episode_idx")),
                    "created_at": moment,
                },
            )
            self._wrote("corpus_incidents")

    def _parked(self, ctx: RowContext, corpus: Path, skip: Any) -> None:
        path = corpus / "parked_episodes.json"
        if not path.is_file():
            return
        held = {r["park_key"] for r in self._expected.live["parked_items"]}
        entries = (_json(path) or {}).get("episodes") or {}
        for key, entry in sorted(entries.items()):
            if key in held:
                skip("parked_live_row")
                continue
            parked_at = entry.get("parked_at")
            failures = [dict(f) for f in entry.get("failures") or []]
            ctx.rows.insert(
                "parked_items",
                {
                    "park_key": key,
                    "feed_url": entry.get("feed_url"),
                    "stage": ops._park_stage(entry),
                    "failures": failures,
                    "parked_at": _moment(parked_at) if parked_at else None,
                    "released_at": None,
                },
            )
            self._expected.parked[key] = {
                "feed_url": entry.get("feed_url"),
                "failures": failures,
                "parked_at": _moment(parked_at) if parked_at else None,
            }
            self._wrote("parked_items")

    def _refusals(
        self, ctx: RowContext, corpus: Path, feeds: Mapping[Path, _Feed], skip: Any
    ) -> None:
        wanted = {p.stem: p for p in sorted((corpus / ".language_refusals").glob("*.json"))}
        if not wanted:
            return
        matched: Dict[str, Tuple[str, Path]] = {}
        for meta in sorted((corpus / "feeds").glob("*/run_*/metadata/*.metadata.json")):
            try:
                doc = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            episode_id = (
                (doc.get("episode") or {}).get("episode_id") if isinstance(doc, dict) else None
            )
            if not episode_id:
                continue
            # A refusal file is named by it (the skip gate's key): not a security use.
            digest = hashlib.sha1(
                str(episode_id).encode("utf-8"), usedforsecurity=False
            ).hexdigest()
            if digest in wanted and digest not in matched:
                matched[digest] = (str(episode_id), meta.parents[1])
        skip("refusal_unmatched", len(wanted) - len(matched))
        for digest, (episode_id, run_dir) in sorted(matched.items()):
            run_id = self._run_id(
                ctx.conn, run_keys(run_dir.name), feeds.get(run_dir.parent, _Feed()).url
            )
            if run_id is None:
                skip("refusal_no_run")
                continue
            if (run_id, episode_id, "language_refused") in self._outcome_keys:
                skip("outcome_live_row")
                continue
            path = wanted[digest]
            fields = _json(path)
            detail = {
                "episode_id": episode_id,
                **{k: v for k, v in fields.items() if k != "episode_id"},
            }
            moment = _mtime(path)
            ctx.rows.insert(
                "run_item_outcomes",
                {
                    "run_id": run_id,
                    "item_id": item_id_for(ctx.conn, episode_id),
                    "outcome": "language_refused",
                    "detail": detail,
                    "created_at": moment,
                },
            )
            # The skip gate reads the newest refusal by time: a newer live one of the episode, in
            # another run, stays the latest (the fable advisor's review, 2026-12-14).
            newest_live = max(
                (
                    r["created_at"]
                    for r in self._expected.live["run_item_outcomes"]
                    if r["outcome"] == "language_refused"
                    and (r["detail"] or {}).get("episode_id") == episode_id
                ),
                default=None,
            )
            if newest_live is None or moment > newest_live:
                self._expected.refusals[episode_id] = detail
            self._wrote("run_item_outcomes")

    def _manifests(self, ctx: RowContext, corpus: Path, skip: Any) -> None:
        held = {
            (r["episode_id"], r["run_dir"]) for r in self._expected.live["processing_manifests"]
        }
        groups: Dict[Tuple[str, str], List[Tuple[Path, Dict[str, Any]]]] = {}
        files = sorted((corpus / "feeds").glob("*/run_*/transcripts/*.manifest.json")) + sorted(
            (corpus / "sources").glob("*/*/run_*/transcripts/*.manifest.json")
        )
        for path in files:
            doc = _json(path)
            episode_id = doc.get("episode_id") if isinstance(doc, dict) else None
            if not episode_id:
                skip("manifest_no_episode_id")
                continue
            groups.setdefault((str(episode_id), path.parents[1].name), []).append((path, doc))
        for key, found in sorted(groups.items()):
            if key in held:
                skip("manifest_live_row")
                continue
            path, doc = self._kept(found)
            skip("manifest_left_behind", len(found) - 1)
            values = self._manifest_values(path, doc)
            ctx.rows.insert(
                "processing_manifests", {"episode_id": key[0], "run_dir": key[1], **values}
            )
            self._expected.manifests[key] = {"episode_id": key[0], **values}
            self._wrote("processing_manifests")

    @staticmethod
    def _kept(found: List[Tuple[Path, Dict[str, Any]]]) -> Tuple[Path, Dict[str, Any]]:
        """Of the files of one (episode, run directory): the one whose stem has a metadata file
        (the current transcript's; ``read_stage`` reads by its path), else the newest."""
        if len(found) == 1:
            return found[0]

        def has_metadata(path: Path) -> bool:
            stem = path.name[: -len(".manifest.json")]
            return (path.parents[1] / "metadata" / f"{stem}.metadata.json").is_file()

        never = datetime.min.replace(tzinfo=timezone.utc)
        return max(
            found,
            key=lambda f: (has_metadata(f[0]), _moment(f[1].get("updated_at")) or never, str(f[0])),
        )

    @staticmethod
    def _manifest_values(path: Path, doc: Mapping[str, Any]) -> Dict[str, Any]:
        values = {
            name: doc.get(name)
            for name in ops.MANIFEST_FIELDS
            if name not in ("episode_id", "generated_at", "updated_at")
        }
        for name, default in _MANIFEST_DEFAULTS.items():
            if values.get(name) is None:
                values[name] = default
        generated, updated = _moment(doc.get("generated_at")), _moment(doc.get("updated_at"))
        values["generated_at"] = generated or updated or _mtime(path)
        values["updated_at"] = updated or generated or _mtime(path)
        return values

    def _events(self, ctx: RowContext, feeds: Mapping[Path, _Feed], skip: Any) -> None:
        cutoff = _oldest(ctx.conn, source_events)
        found: List[Tuple[datetime, int, int, Dict[str, Any], Optional[int]]] = []
        for feed_dir, feed in feeds.items():
            files = sorted((feed_dir / "show_events").glob("*.jsonl"))
            if not files:
                continue
            if feed.source_id is None:
                skip("event_no_source", sum(1 for f in files for _ in _lines(f)))
                continue
            for path in files:
                for _n, event in _lines(path):
                    own = _moment(event.get("ts"))
                    moment = own or _mtime(path)
                    if cutoff is not None and moment >= cutoff:
                        skip("event_at_or_after_cutoff" if own else "event_undated")
                        continue
                    keys = run_keys(path.stem, event.get("run_id"))
                    run_id = self._run_id(ctx.conn, keys, feed.url)
                    found.append((moment, len(found), feed.source_id, event, run_id))
        # (source, run, created_at, order, event); a live row orders by its id, before every row
        # written here (whose ids are higher), as the reader's tiebreak does.
        merged: List[Tuple[int, Optional[int], datetime, Tuple[int, int], Dict[str, Any]]] = [
            (
                r["source_id"],
                r["run_id"],
                r["created_at"],
                (0, int(r["event_id"])),
                dict(r["event"]),
            )
            for r in self._expected.live["source_events"]
        ]
        for seq, (moment, _n, source_id, event, run_id) in enumerate(
            sorted(found, key=lambda f: (f[0], f[1]))
        ):
            ctx.rows.insert(
                "source_events",
                {
                    "source_id": source_id,
                    "run_id": run_id,
                    "event": dict(event),
                    "created_at": moment,
                },
            )
            self._wrote("source_events")
            merged.append((source_id, run_id, moment, (1, seq), dict(event)))
        by_source: Dict[int, Dict[Optional[int], List[Tuple[datetime, Tuple[int, int], Any]]]] = {}
        for source_id, run_id, moment, order, event in merged:
            by_source.setdefault(source_id, {}).setdefault(run_id, []).append(
                (moment, order, event)
            )
        natural = (
            dict(
                ctx.conn.execute(
                    select(sources.c.source_id, sources.c.natural_id).where(
                        sources.c.source_id.in_(list(by_source))
                    )
                ).all()
            )
            if found
            else {}
        )
        self._expected.events = {}
        for source_id, runs in by_source.items():
            if source_id not in natural:
                continue  # a source only live rows name: nothing of it was written
            ranked = sorted(
                runs.values(),
                key=lambda evs: (max(e[0] for e in evs), max(e[1] for e in evs)),
                reverse=True,
            )
            self._expected.events[natural[source_id]] = [
                [e[2] for e in sorted(evs, key=lambda e: (e[0], e[1]))] for evs in ranked
            ]

    def _outcomes(
        self, ctx: RowContext, corpus: Path, feeds: Mapping[Path, _Feed], skip: Any
    ) -> None:
        files = sorted((corpus / "feeds").glob("*/run_*/index.json")) + sorted(
            (corpus / "sources").glob("*/*/run_*/index.json")
        )
        for path in files:
            doc = _json(path)
            if not isinstance(doc, dict):
                skip("index_not_an_object")
                continue
            entries = [e for e in doc.get("episodes") or [] if isinstance(e, dict)]
            chosen = [e for e in entries if e.get("status") in ("ok", "failed")]
            skip("outcome_skipped_entry", len(entries) - len(chosen))
            traced = [e for e in chosen if any(e.get(k) for k in _MAP_TRACE)]
            skip("outcome_no_map_trace", len(chosen) - len(traced))
            if not traced:
                continue
            url = doc.get("feed_url") or feeds.get(path.parents[1], _Feed()).url
            run_id = self._run_id(ctx.conn, run_keys(path.parent.name), url)
            if run_id is None:
                skip("outcome_no_run", len(traced))
                continue
            created = _moment(doc.get("created_at"))
            for entry in traced:
                episode_id = str(entry.get("episode_id"))
                if (run_id, episode_id, str(entry["status"])) in self._outcome_keys:
                    skip("outcome_live_row")
                    continue
                values: Dict[str, Any] = {
                    "run_id": run_id,
                    "item_id": item_id_for(ctx.conn, episode_id),
                    "outcome": entry["status"],
                    "detail": {
                        "episode_id": episode_id,
                        "error_type": entry.get("error_type"),
                        "error_message": entry.get("error_message"),
                        "stage": entry.get("error_stage"),
                    },
                }
                if created is not None:
                    values["created_at"] = created
                ctx.rows.insert("run_item_outcomes", values)
                self._wrote("run_item_outcomes")
                self._expected.runs.add(run_id)

    # --- the verify

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: each table holds its live rows plus what was written, the
        live rows unchanged; each written run's failed rows name its own summary's failed episodes
        (a second source); the readers answer as the files and the live rows do."""
        exp = self._expected
        for table in TABLES:
            held = conn.execute(select(func.count()).select_from(table)).scalar_one()
            want = len(exp.live.get(table.name, [])) + exp.counts.get(table.name, 0)
            if held != want:
                return False, f"{table.name}: {held} row(s), {want} expected (live plus written)"
            live = exp.live.get(table.name) or []
            if live:
                keys = [c.name for c in table.primary_key.columns]
                now = {tuple(r[k] for k in keys): r for r in _snapshot(conn, table)}
                changed = [r for r in live if now.get(tuple(r[k] for k in keys)) != r]
                if changed:
                    return False, f"{table.name}: {len(changed)} live row(s) changed"
        failed: Dict[int, Set[str]] = {run_id: set() for run_id in exp.runs}
        if exp.runs:
            for run_id, episode_id in conn.execute(
                select(run_item_outcomes.c.run_id, run_item_outcomes.c.detail["episode_id"].astext)
                .where(run_item_outcomes.c.run_id.in_(list(exp.runs)))
                .where(run_item_outcomes.c.outcome == "failed")
            ).all():
                failed[run_id].add(episode_id)
        summaries = (
            dict(
                conn.execute(
                    select(ingestion_runs.c.run_id, ingestion_runs.c.summary).where(
                        ingestion_runs.c.run_id.in_(list(exp.runs))
                    )
                ).all()
            )
            if exp.runs
            else {}
        )
        differ = sorted(
            run_id
            for run_id, ids in failed.items()
            if set(
                ((summaries.get(run_id) or {}).get("failure_summary") or {}).get(
                    "failed_episode_ids"
                )
                or []
            )
            != ids
        )
        if differ:
            return False, (
                f"{len(differ)} run(s) whose failed rows are not their summary's failed episodes "
                f"(e.g. run_id {differ[:3]})"
            )
        parked = {
            key: {**entry, "parked_at": _moment(entry.get("parked_at"))}
            for key, entry in ops.park_entries(conn=conn).items()
        }
        if parked != exp.parked:
            return False, "park_entries does not read the live and the file's entries"
        for episode_id, detail in exp.refusals.items():
            if ops.latest_refusal(episode_id, conn=conn) != detail:
                return False, f"latest_refusal({episode_id!r}) is not its file's"
        for (episode_id, run_dir), want_doc in exp.manifests.items():
            doc = ops.manifest_of(episode_id, run_dir, conn=conn)
            got = (
                None
                if doc is None
                else {
                    **doc,
                    "generated_at": _moment(doc["generated_at"]),
                    "updated_at": _moment(doc["updated_at"]),
                }
            )
            if got != want_doc:
                return False, f"manifest_of({episode_id!r}, {run_dir!r}) is not the kept file"
        for natural_id, runs in exp.events.items():
            got_runs = [
                evs for _name, evs in ops.recent_source_events(natural_id, len(runs), conn=conn)
            ]
            if got_runs != runs:
                return False, f"recent_source_events({natural_id!r}) is not the merged order"
        n_live = sum(len(rows) for rows in exp.live.values())
        return True, (
            f"{sum(exp.counts.values())} row(s) written around {n_live} live row(s), the live rows "
            f"unchanged; {len(exp.runs)} run(s)' failed rows match their summaries; the readers "
            f"read {len(exp.parked)} parked, {len(exp.refusals)} refusal(s), "
            f"{len(exp.manifests)} manifest(s) and {len(exp.events)} source(s)' events as the "
            "files and the live rows hold them"
        )
