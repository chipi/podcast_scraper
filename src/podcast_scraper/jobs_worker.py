"""The jobs worker: runs extensions' data jobs on a schedule of its own (RFC-141 §7 phase 1a).

``podcast_scraper jobs run --schedule FILE --corpus-root DIR`` starts it. It mounts no route and
binds no port. It reads ``data_jobs:`` from its own schedule file, never the server's
``scheduled_jobs:``, and registers data kinds only (``Extension.data_jobs``), so a server without
the extension never parses these entries. The cron, misfire and missed-slot handling are
``server.scheduler.SchedulerService``'s, with the worker's own state file.

Each attempt is an ``ingestion_runs`` row (``db.job_runs``), claimed before the job runs. A failed
attempt is retried up to the job's ``max_attempts`` on a timer of its own, so the back-off never
holds the schedule's next slot. At start the worker marks stale the running rows its own entries
left; on SIGTERM it marks its in-flight rows stale before it exits. A heartbeat file stands in
for a health port.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import re
import signal
import socket
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from podcast_scraper.extensions import DataJob, JobRun, JobSkipped
from podcast_scraper.utils.atomic_io import write_json_atomic
from podcast_scraper.utils.log_redaction import redact_for_log, redact_urls
from podcast_scraper.utils.reason_text import cap_reason

logger = logging.getLogger(__name__)

#: The list a worker's schedule file holds; entries are ``name``, ``cron``, ``enabled``, ``kind``.
SCHEDULE_KEY = "data_jobs"
#: Beside the server's ``scheduler_state.json``, never the same file.
STATE_RELPATH = ".viewer/jobs_worker_state.json"
#: The summary ``trigger`` of an attempt the worker ran at start for a missed slot.
CATCH_UP_TRIGGER = "catch_up"
#: The summary ``trigger`` of a dependent's attempt, run or recorded after its upstream.
AFTER_TRIGGER = "after"
#: The summary ``trigger`` of the attempt that runs an interrupted slot once more at start (#2844).
RERUN_TRIGGER = "rerun"
#: The end reason ``_record_skipped`` writes: a dependent not run because its upstream ended so.
_AFTER_UPSTREAM_SKIP = re.compile(r"^after \S+ ended (failed|stale)$")
_SKIP_BEYOND_CATCH_UP = "beyond_catch_up"
#: The summary ``trigger`` of a ``missed`` row: a slot the schedule should have run and no worker
#: did. Its ``end_reason`` names why.
MISSED_TRIGGER = "missed"
_MISSED_DOWN = "missed while down"
_MISSED_INTERRUPTED = "interrupted, and a newer slot followed"
_MISSED_COALESCED = "coalesced: the scheduler named only a later slot"
#: The scheduler's reason words, as a missed row says them.
_MISSED_FROM_SCHEDULER = {"misfire": "misfire: past the scheduler's grace"}
HEARTBEAT_RELPATH = ".viewer/jobs_worker_heartbeat.json"
HEARTBEAT_EVERY_S = 30.0
#: How long an attempt may go without its worker's beat before another worker's sweep closes it
#: (#2843): five beats, so one slow beat never ends a live worker's attempt.
STALE_AFTER_S = 5 * HEARTBEAT_EVERY_S
#: The scheduler's misfire grace (``SchedulerService._add_apscheduler_job``): a fire is at most
#: this late, so its slot is the latest one inside it.
_SLOT_GRACE = timedelta(seconds=3600)
#: Widening look-backs for a hand run's default slot, so an every-minute cron stays under the
#: scheduler's scan limit and a monthly one is still found.
_HAND_SLOT_WINDOWS = (
    timedelta(hours=1),
    timedelta(days=1),
    timedelta(days=8),
    timedelta(days=32),
    timedelta(days=366),
)
#: A worker claiming the same slot between the count and the claim takes the number; try the next.
_HAND_CLAIM_TRIES = 5

#: ``jobs list --status`` choices: the ``ingestion_runs`` status check (corpus_0022, corpus_0044).
LIST_STATUSES = ("running", "succeeded", "failed", "stale", "skipped", "missed")
_LIST_HEADER = ("ENTRY", "SLOT", "ATTEMPT", "TRIGGER", "STATUS", "STARTED", "ERROR")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2
EXIT_SIGNAL = 143


class WorkerRefused(RuntimeError):
    """The worker cannot run: the message says why, and the command exits non-zero."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _emit_failed(
    run_id: str, summary: Mapping[str, Any], trigger: Optional[str], error_type: str, *, final: bool
) -> None:
    """``data_job.failed`` for an attempt that ended ``failed``; ``final`` when no retry follows.
    The error's message is the row's only: it is the job's text, and may carry its data."""
    from podcast_scraper.obs.events import emit_event

    emit_event(
        "data_job.failed",
        entry=summary["entry"],
        kind=summary["job_kind"],
        slot_at=summary["slot"],
        attempt=summary["attempt"],
        max_attempts=summary["max_attempts"],
        final=final,
        trigger=trigger or "schedule",
        run_id=run_id,
        error_type=error_type,
    )


def _open_planes() -> None:
    """The plane engines (RFC-141 §7, \"Engines the worker opens\"): an extension's own tables
    are plane tables, so the worker opens the plane named in the environment and checks every
    module history on it is at head (``init_engines``); it raises when it cannot."""
    from podcast_scraper.db import engines

    engines.init_engines()


class JobsWorker:
    """One worker over one schedule file. ``start`` refuses (``WorkerRefused``) rather than run
    nothing; ``stop(signalled=True)`` marks the in-flight attempts before the scheduler stops."""

    def __init__(
        self,
        schedule: Path,
        corpus_root: Path,
        *,
        engine: Callable[[], Any],
        jobs: Mapping[str, DataJob],
        heartbeat: Optional[Path] = None,
        heartbeat_every_s: float = HEARTBEAT_EVERY_S,
        clock: Callable[[], datetime] = _utc_now,
        planes: Callable[[], None] = _open_planes,
        stale_after_s: float = STALE_AFTER_S,
    ) -> None:
        self._schedule = schedule
        self._corpus_root = corpus_root
        self._engine_factory = engine
        self._engine: Any = None
        self._jobs = dict(jobs)
        self._heartbeat = heartbeat or corpus_root / HEARTBEAT_RELPATH
        self._heartbeat_every_s = heartbeat_every_s
        self._clock = clock
        self._planes = planes
        self._stale_after_s = stale_after_s
        #: Written to each attempt this worker claims, so another worker's sweep can tell it from
        #: a dead worker's (#2843).
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self._entries: dict[str, Any] = {}
        #: Each entry's enabled ``after`` dependents, in file order.
        self._dependents: dict[str, list[str]] = {}
        self._service: Any = None
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._timers: set[threading.Timer] = set()
        #: Retry timers that fired and are running their attempt, joined by ``wait_ended``.
        self._retrying: set[threading.Timer] = set()
        self._stopped = threading.Event()
        self._beat: Optional[threading.Thread] = None
        #: The catch-up thread of the start and each beat's rerun thread, every one joined by
        #: ``wait_catch_up``.
        self._catching_up: list[threading.Thread] = []
        #: Per entry, the newest slot the start accounted for (run by the catch-up, or recorded
        #: missed), so a fire before the catch-up has run does not count its slots as a gap.
        self._accounted: dict[str, datetime] = {}
        #: Per entry, when it was last enabled with its cron (the state file's record), so a
        #: disabled period or another cron's slots are never counted missed.
        self._since: dict[str, datetime] = {}
        #: The scheduler's missed slots still too young to record (another worker may be about to
        #: claim them): ``(entry, slot, reason)``, recorded at a beat once older than the
        #: stale-after if they still have no row.
        self._pending_missed: list[tuple[str, datetime, str]] = []
        #: The reason of the last attempt this worker ended ``skipped``, for ``jobs once``.
        self.last_skip_reason: Optional[str] = None

    # --- start and stop -------------------------------------------------

    def load(self) -> list[Any]:
        """The schedule's entries, every kind checked against the installed data jobs."""
        from podcast_scraper.server.scheduler import parse_scheduled_jobs, ScheduledJobsParseError

        try:
            text = self._schedule.read_text(encoding="utf-8")
        except OSError as exc:
            raise WorkerRefused(f"cannot read the schedule {self._schedule}: {exc}") from exc
        try:
            return parse_scheduled_jobs(text, key=SCHEDULE_KEY, kinds=frozenset(self._jobs))
        except ScheduledJobsParseError as exc:
            raise WorkerRefused(f"schedule {self._schedule}: {exc}") from exc

    def _prepare(self) -> list[Any]:
        try:
            import apscheduler  # noqa: F401
        except ImportError as exc:
            raise WorkerRefused(f"the scheduling library is not installed ({exc})") from exc
        if not self._jobs:
            raise WorkerRefused("no installed extension declares a data job")
        entries = self.load()
        self._entries = {e.name: e for e in entries}
        self._check_chains()
        self._dependents = {}
        for e in entries:
            if e.after is not None and e.enabled:
                self._dependents.setdefault(e.after, []).append(e.name)
        return entries

    def _check_chains(self) -> None:
        for e in self._entries.values():
            if e.after is not None and e.after not in self._entries:
                raise WorkerRefused(
                    f"schedule {self._schedule}: {e.name}: after: {e.after} names no entry"
                )
        for e in self._entries.values():
            seen = [e.name]
            cur = e
            while cur.after is not None:
                if cur.after in seen:
                    loop = " -> ".join([*seen, cur.after])
                    raise WorkerRefused(f"schedule {self._schedule}: an after cycle: {loop}")
                seen.append(cur.after)
                cur = self._entries[cur.after]

    def _root(self, name: str) -> Any:
        """The cron entry at the head of ``name``'s ``after`` chain (``name``'s own when it has
        a cron): a dependent's slots are its head's."""
        cfg = self._entries[name]
        while cfg.after is not None:
            cfg = self._entries[cfg.after]
        return cfg

    def _open_engine(self) -> None:
        try:
            self._engine = self._engine_factory()
        except Exception as exc:  # noqa: BLE001 - not configured, unreachable or not at head
            raise WorkerRefused(f"no pipeline engine: {type(exc).__name__}: {exc}") from exc
        try:
            self._planes()
        except Exception as exc:  # noqa: BLE001 - not configured, unreachable or not at head
            raise WorkerRefused(f"no plane engines: {type(exc).__name__}: {exc}") from exc

    def start(self) -> int:
        """Check, sweep, then schedule. Returns the number of rows the sweep marked stale."""
        entries = self._prepare()
        if not any(e.enabled for e in entries):
            raise WorkerRefused(f"no enabled entry under {SCHEDULE_KEY}: in {self._schedule}")
        self._open_engine()

        from podcast_scraper.server.scheduler import SchedulerService

        swept = self._sweep()
        if swept:
            logger.warning("jobs worker: marked %d attempt(s) left running as stale", swept)
        self._record_interrupted(entries)
        self._record_lost_hand_ons(entries)
        self._service = SchedulerService(
            self._corpus_root,
            self._schedule,
            self._fire,
            load_jobs=lambda _path: [e for e in entries if e.cron],
            state_relpath=STATE_RELPATH,
            on_missed=self._on_missed,
        )
        reruns = self._plan_reruns(entries)
        plan = self._plan_catch_up(entries)
        self._service.start()
        if not self._service.running:
            raise WorkerRefused("the scheduler did not start (see the log above)")
        if reruns or plan:
            self._spawn_catch_up(plan, reruns, "jobs-catch-up")
        self._write_heartbeat()
        self._beat = threading.Thread(target=self._beat_loop, name="jobs-heartbeat", daemon=True)
        self._beat.start()
        logger.info(
            "jobs worker: %d enabled entr(ies) of %d data kind(s)",
            sum(1 for e in entries if e.enabled),
            len(self._jobs),
        )
        return swept

    def stop(self, *, signalled: bool = False) -> int:
        """Stop the schedule and any pending retry. With ``signalled``, first close the in-flight
        attempts as ``stale`` (ended by a signal), which a job still running cannot undo: an
        attempt's end only writes a row that is still running. Returns the number marked."""
        from podcast_scraper.db.job_runs import end_attempt, STALE

        self._stopped.set()
        with self._lock:
            timers = list(self._timers)
            self._timers.clear()
            in_flight = sorted(self._in_flight)
        for timer in timers:
            timer.cancel()
        marked = 0
        if signalled:
            for natural_id in in_flight:
                if end_attempt(self._engine, natural_id, STALE, {"ended_by": "signal"}):
                    marked += 1
        if self._service is not None:
            self._service.shutdown()
        return marked

    def wait_catch_up(self, timeout: Optional[float] = None) -> bool:
        """Block until the start's catch-up and every rerun a beat started have run; ``True``
        when they have (or there were none). ``timeout`` bounds the whole wait."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in list(self._catching_up):
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            thread.join(left)
        return not any(t.is_alive() for t in self._catching_up)

    def wait_ended(self, timeout: Optional[float] = None) -> bool:
        """After ``stop``: block until every attempt this worker started has ended, whatever
        started it (the scheduler, the start's catch-up, a beat's rerun, a retry's timer, or a
        hand-on to a dependent); ``True`` when they have. ``timeout`` bounds the whole wait."""
        deadline = None if timeout is None else time.monotonic() + timeout

        def left() -> Optional[float]:
            return None if deadline is None else max(0.0, deadline - time.monotonic())

        self.wait_catch_up(left())
        with self._lock:
            retrying = list(self._retrying)
        for timer in retrying:
            timer.join(left())
        while self.in_flight:
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return self.wait_catch_up(0) and not any(t.is_alive() for t in retrying)

    def _spawn_catch_up(self, plan: Sequence[Any], reruns: Sequence[Any], name: str) -> None:
        thread = threading.Thread(
            target=self._catch_up, args=(plan, reruns), name=name, daemon=True
        )
        self._catching_up.append(thread)
        thread.start()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until ``stop`` is called or *timeout* passes; ``True`` when it was called."""
        return self._stopped.wait(timeout)

    @property
    def in_flight(self) -> list[str]:
        with self._lock:
            return sorted(self._in_flight)

    # --- missed slots ---------------------------------------------------

    def _missed_slots(self, cfg: Any) -> list[datetime]:
        """``cfg``'s slots after its newest row, or after it was last enabled with this cron when
        that is later (with neither, after this state file first saw it), and strictly before
        now, oldest first, every one: each is run or gets a row."""
        from podcast_scraper.db.job_runs import newest_slot

        known = [t for t in (newest_slot(self._engine, cfg.name), self._since.get(cfg.name)) if t]
        anchor = max(known) if known else self._service.first_seen(cfg.name)
        if anchor is None:
            return []
        trigger = self._trigger(cfg.name)
        end = self._clock()
        out: list[datetime] = []
        slot = trigger.get_next_fire_time(None, anchor + timedelta(microseconds=1))
        while slot is not None and slot < end:
            out.append(slot.astimezone(timezone.utc))
            slot = trigger.get_next_fire_time(slot, slot + timedelta(microseconds=1))
        return out

    def _plan_catch_up(self, entries: Sequence[Any]) -> list[tuple[str, str, list[datetime]]]:
        """Before the scheduler starts: each enabled entry's newest ``catch_up`` missed slots to
        run. Every other missed slot gets a ``missed`` row (``beyond_catch_up``, or ``missed
        while down`` for an entry without ``catch_up``), as does each entry after it for those
        slots, and all of them are marked so the start's own report skips them."""
        plan = []
        now = self._clock().astimezone(timezone.utc)
        for cfg in entries:
            if not cfg.cron:
                continue
            since = self._service.track_entry(cfg.name, cfg.cron, bool(cfg.enabled), now)
            if since is not None:
                self._since[cfg.name] = since
            if not cfg.enabled:
                continue
            missed = self._missed_slots(cfg)
            if not missed:
                continue
            run = missed[len(missed) - cfg.catch_up :] if cfg.catch_up else []
            # A slot younger than the stale-after may still be claimed by another worker: it is
            # left to the gap check of a later fire, which records it if it still has no row.
            cut = now - timedelta(seconds=self._stale_after_s)
            lost = [slot for slot in missed[: len(missed) - len(run)] if slot <= cut]
            if lost:
                reason = _SKIP_BEYOND_CATCH_UP if cfg.catch_up else _MISSED_DOWN
                self._record_missed(cfg.name, [(slot, 1) for slot in lost], reason)
            self._service.mark_reported(cfg.name, missed[-1])
            if run or lost:
                self._accounted[cfg.name] = max(run + lost)
            if run:
                plan.append((cfg.name, cfg.kind, run))
        return plan

    # --- slots no worker ran --------------------------------------------

    def _record_missed(
        self, name: str, attempts: Sequence[tuple[datetime, int]], reason: str
    ) -> int:
        """A ``missed`` row with ``reason`` for each ``(slot, attempt)`` of ``name``, one statement,
        and one for each entry after it down the chain (attempt 1, ``after <name> missed``); an
        id already taken stands. Each row written emits ``pipeline_run.skipped`` naming it.
        Returns the rows written for ``name``."""
        from podcast_scraper.db import job_runs
        from podcast_scraper.server.scheduler import _emit_skipped

        kind = self._entries[name].kind
        written = job_runs.record_missed(
            self._engine,
            name,
            kind,
            attempts,
            reason,
            trigger=MISSED_TRIGGER,
            worker=self.worker_id,
        )
        for run_id, slot in written:
            _emit_skipped(name, kind, slot, reason, run_id=run_id)
        slots = sorted({slot for slot, _ in attempts})
        for dep in self._dependents.get(name, ()):
            self._record_missed(dep, [(slot, 1) for slot in slots], f"after {name} missed")
        return len(written)

    def _on_missed(self, name: str, slot: datetime, reason: str) -> None:
        """The scheduler's call for a slot it did not run: past its grace, or refused while the
        entry's previous run still ran."""
        if name not in self._entries:
            return
        slot = slot.astimezone(timezone.utc)
        reason = _MISSED_FROM_SCHEDULER.get(reason, reason)
        if slot > self._clock() - timedelta(seconds=self._stale_after_s):
            with self._lock:
                self._pending_missed.append((name, slot, reason))
            return
        self._record_scheduler_missed(name, slot, reason)

    def _record_scheduler_missed(self, name: str, slot: datetime, reason: str) -> None:
        """A slot the scheduler did not run, old enough that no worker is still claiming it: the
        slots it coalesced before it first (the listener names only the newest), then the slot
        itself, as attempt 1, only when it has no row at all."""
        from podcast_scraper.db import job_runs

        self._record_gap(name, slot)
        if not job_runs.slots_with_rows(self._engine, name, [slot]):
            self._record_missed(name, [(slot, 1)], reason)

    def _flush_pending_missed(self) -> None:
        """At a beat: record each pending scheduler slot now older than the stale-after."""
        cut = self._clock() - timedelta(seconds=self._stale_after_s)
        with self._lock:
            due = [p for p in self._pending_missed if p[1] <= cut]
            self._pending_missed = [p for p in self._pending_missed if p[1] > cut]
        for name, slot, reason in due:
            self._record_scheduler_missed(name, slot, reason)

    def _record_gap(self, name: str, slot: datetime) -> int:
        """Before a scheduled fire of ``slot``: each slot of ``name`` after its newest row (or
        what the start accounted for) and before ``slot`` is one the scheduler coalesced into
        this fire, which it reports to no listener."""
        from podcast_scraper.db import job_runs

        floors = [
            job_runs.newest_slot(self._engine, name),
            self._accounted.get(name),
            self._since.get(name),
        ]
        known = [f for f in floors if f is not None]
        if not known or max(known) >= slot:
            return 0
        trigger = self._trigger(name)
        # A slot younger than the stale-after may still be claimed by another worker.
        cut = self._clock() - timedelta(seconds=self._stale_after_s)
        gap: list[datetime] = []
        at = trigger.get_next_fire_time(None, max(known) + timedelta(microseconds=1))
        while at is not None and at.astimezone(timezone.utc) < slot:
            if at.astimezone(timezone.utc) <= cut:
                gap.append(at.astimezone(timezone.utc))
            at = trigger.get_next_fire_time(at, at + timedelta(microseconds=1))
        if not gap:
            return 0
        return self._record_missed(name, [(g, 1) for g in gap], _MISSED_COALESCED)

    def _record_interrupted(self, entries: Sequence[Any]) -> int:
        """Each enabled entry's slots older than its chain's newest whose newest attempt ended
        ``stale``: only the newest slot runs again, so each of these gets a ``missed`` row as its
        next attempt, and the entries after it rows for the slot."""
        from podcast_scraper.db import job_runs

        written = 0
        for cfg in entries:
            if not cfg.enabled:
                continue
            newest = job_runs.newest_slot(self._engine, self._root(cfg.name).name)
            if newest is None:
                continue
            ended = job_runs.slots_ending(self._engine, cfg.name, job_runs.STALE)
            rows = [
                (slot, attempt + 1)
                for slot, (attempt, status, _age) in sorted(ended.items())
                if status == job_runs.STALE and slot < newest
            ]
            if rows:
                written += self._record_missed(cfg.name, rows, _MISSED_INTERRUPTED)
        return written

    def _record_lost_hand_ons(self, entries: Sequence[Any]) -> int:
        """Each enabled entry's slots whose newest attempt ended ``failed`` longer ago than its
        back-off and the stale-after, with no row since: the retry, or the hand-on of the last
        attempt, was lost with its process. Each entry after it with no row for the slot gets
        one: ``missed`` when a retry was left, else the ``skipped`` record the hand-on writes."""
        from podcast_scraper.db import job_runs

        written = 0
        for cfg in entries:
            deps = self._dependents.get(cfg.name, ())
            job = self._jobs.get(cfg.kind)
            if not cfg.enabled or not deps or job is None:
                continue
            lost: list[datetime] = []
            final: list[tuple[datetime, int]] = []
            ended = job_runs.slots_ending(self._engine, cfg.name, job_runs.FAILED)
            for slot, (attempt, status, age) in sorted(ended.items()):
                if status != job_runs.FAILED or age is None:
                    continue
                if age <= job.backoff_s + self._stale_after_s:
                    continue
                if attempt < job.max_attempts:
                    lost.append(slot)
                else:
                    final.append((slot, attempt))
            for dep in deps:
                have = job_runs.slots_with_rows(
                    self._engine, dep, lost + [slot for slot, _ in final]
                )
                todo = [slot for slot in lost if slot not in have]
                if todo:
                    written += self._record_missed(
                        dep,
                        [(slot, 1) for slot in todo],
                        f"after {cfg.name}'s retry was lost: the process ended",
                    )
                for slot, attempt in final:
                    if slot not in have:
                        self._record_skipped(
                            dep,
                            self._entries[dep].kind,
                            slot,
                            f"after {cfg.name} ended {job_runs.FAILED}",
                            job_runs.attempt_natural_id(cfg.name, slot, attempt),
                        )
                        written += 1
        return written

    def _plan_reruns(self, entries: Sequence[Any]) -> list[tuple[str, str, datetime, int]]:
        """After the sweep: each enabled entry whose newest slot's newest attempt ended ``stale``
        (a signal, or this start's sweep), to run once more as that slot's next attempt (#2844).
        Only the newest slot: an older one is not run again. A dependent also runs for its
        root's newest slot when its upstream handed on for that slot (succeeded, or the job
        skipped it) and its hand-on never ran it: no row, a stale one, or the record of an
        earlier upstream's failure. A worker that dies while handing on to one dependent leaves
        the next with no row. A dependent is left out when an entry it runs after is planned for
        the same slot, which hands on to it."""
        from podcast_scraper.db import job_runs

        planned: dict[str, tuple[str, str, datetime, int]] = {}
        for cfg in entries:
            if not cfg.enabled:
                continue
            slot = job_runs.newest_slot(self._engine, cfg.name)
            if slot is None:
                continue
            attempts = job_runs.slot_attempts(self._engine, cfg.name, slot)
            if attempts and attempts[-1][1] == job_runs.STALE:
                planned[cfg.name] = (cfg.name, cfg.kind, slot, attempts[-1][0] + 1)
        for cfg in entries:
            if not cfg.enabled or cfg.after is None or cfg.name in planned:
                continue
            slot = job_runs.newest_slot(self._engine, self._root(cfg.name).name)
            if slot is None or not self._handed_on(cfg.after, slot):
                continue
            attempt = self._dependent_attempt(cfg.name, slot)
            if attempt is not None:
                planned[cfg.name] = (cfg.name, cfg.kind, slot, attempt)

        def upstream_planned(name: str, slot: datetime) -> bool:
            up = self._entries[name].after
            while up is not None:
                if up in planned and planned[up][2] == slot:
                    return True
                up = self._entries[up].after
            return False

        return [p for name, p in planned.items() if not upstream_planned(name, p[2])]

    def _catch_up(
        self,
        plan: Sequence[tuple[str, str, list[datetime]]],
        reruns: Sequence[tuple[str, str, datetime, int]] = (),
    ) -> None:
        for name, kind, slot, attempt in reruns:
            if self._stopped.is_set():
                return
            try:
                self.run_attempt(name, kind, slot, attempt, trigger=RERUN_TRIGGER)
            except Exception:  # noqa: BLE001 - one slot's record error never stops the rest
                logger.exception("jobs worker: re-run of %s at %s failed", name, slot)
        for name, kind, slots in plan:
            for slot in slots:
                if self._stopped.is_set():
                    return
                try:
                    self.run_attempt(name, kind, slot, 1, trigger=CATCH_UP_TRIGGER)
                except Exception:  # noqa: BLE001 - one slot's record error never stops the rest
                    logger.exception("jobs worker: catch-up of %s at %s failed", name, slot)

    # --- one slot, one attempt -----------------------------------------

    def slot_of(self, name: str) -> datetime:
        """The scheduled time a fire of ``name`` now stands for: its latest cron slot at or
        before now, in UTC. The scheduling library passes the fire no slot."""
        from apscheduler.triggers.cron import CronTrigger

        from podcast_scraper.server.scheduler import _last_slot_between, _scheduler_timezone

        now = self._clock()
        trigger = CronTrigger.from_crontab(self._root(name).cron, timezone=_scheduler_timezone())
        slot = _last_slot_between(trigger, now - _SLOT_GRACE, now + timedelta(seconds=1))
        return (slot or now.replace(microsecond=0)).astimezone(timezone.utc)

    def _fire(self, name: str, _corpus_root: Path, _schedule: Path, kind: str) -> None:
        """The scheduler's four-argument spawn: record the slots it coalesced into this fire,
        then run the slot's first attempt."""
        slot = self.slot_of(name)
        try:
            self._record_gap(name, slot)
        except Exception:  # noqa: BLE001 - a lost record never stops the slot's own run
            logger.exception("jobs worker: the coalesced slots of %s before %s", name, slot)
        self.run_attempt(name, kind, slot, 1)

    def _trigger(self, name: str) -> Any:
        from apscheduler.triggers.cron import CronTrigger

        from podcast_scraper.server.scheduler import _scheduler_timezone

        return CronTrigger.from_crontab(self._root(name).cron, timezone=_scheduler_timezone())

    def _latest_slot(self, name: str) -> datetime:
        from podcast_scraper.server.scheduler import _last_slot_between

        trigger = self._trigger(name)
        now = self._clock()
        for back in _HAND_SLOT_WINDOWS:
            slot = _last_slot_between(trigger, now - back, now + timedelta(seconds=1))
            if slot is not None:
                return slot.astimezone(timezone.utc)
        raise WorkerRefused(f"{name} has no slot in the last year; name one with --slot")

    def _check_slot(self, name: str, slot: datetime) -> datetime:
        from podcast_scraper.server.scheduler import _last_slot_between

        if _last_slot_between(self._trigger(name), slot, slot + timedelta(seconds=1)) != slot:
            raise WorkerRefused(
                f"{slot.isoformat()} is not a slot of {name} ({self._entries[name].cron})"
            )
        return slot.astimezone(timezone.utc)

    def run_once(self, name: str, *, slot: Optional[datetime] = None) -> str:
        """Run one attempt of entry ``name`` now, in the foreground, as a hand run: the slot's
        next attempt (``slot``, else the entry's latest slot at or before now), with no retry.
        A disabled entry runs too. Returns how the attempt ended, as ``run_attempt`` does."""
        from podcast_scraper.db import job_runs

        self._prepare()
        entry = self._entries.get(name)
        if entry is None:
            raise WorkerRefused(f"no entry {name!r} under {SCHEDULE_KEY}: in {self._schedule}")
        when = self._latest_slot(name) if slot is None else self._check_slot(name, slot)
        self._open_engine()
        # A hand run beats its attempt as a worker does, so a worker running the same schedule
        # leaves it (#2843).
        done = threading.Event()
        beat = threading.Thread(
            target=self._attempts_beat, args=(done,), name="jobs-once-beat", daemon=True
        )
        beat.start()
        try:
            for _ in range(_HAND_CLAIM_TRIES):
                attempt = job_runs.next_attempt(self._engine, name, when)
                outcome = self.run_attempt(
                    name, entry.kind, when, attempt, trigger="hand", retry=False
                )
                if outcome != "taken":
                    return outcome
            return "taken"
        finally:
            done.set()
            beat.join(10.0)

    def _attempts_beat(self, done: threading.Event) -> None:
        """Stamp the in-flight attempts every beat until ``done``; a lost stamp is retried."""
        from podcast_scraper.db.job_runs import beat_attempts

        while not done.wait(self._heartbeat_every_s):
            try:
                beat_attempts(self._engine, self.in_flight)
            except Exception:  # noqa: BLE001 - a lost beat is retried at the next one
                logger.exception("jobs worker: the hand run's beat failed")

    def run_attempt(
        self,
        name: str,
        kind: str,
        slot: datetime,
        attempt: int,
        *,
        trigger: Optional[str] = None,
        retry: bool = True,
        after: Optional[str] = None,
    ) -> str:
        """Claim, run and close one attempt; on a failure with attempts left and ``retry``, set
        the retry's timer. Returns the attempt's end: ``succeeded``, ``failed``, ``stale`` or
        ``taken``. ``trigger`` is written to the summary when given (``hand``); a scheduled
        attempt's summary has none."""
        from podcast_scraper.db import job_runs

        if self._stopped.is_set():
            return "stopped"
        job = self._jobs[kind]
        run_id = job_runs.attempt_natural_id(name, slot, attempt)
        first = job_runs.attempt_natural_id(name, slot, 1)
        summary = {
            "job_kind": kind,
            "entry": name,
            "slot": job_runs.slot_iso(slot),
            "attempt": attempt,
            "max_attempts": job.max_attempts,
            "first_attempt": first,
        }
        if trigger is not None:
            summary["trigger"] = trigger
        if after is not None:
            summary["after"] = after
        summary[job_runs.WORKER_KEY] = self.worker_id
        if not job_runs.claim_attempt(self._engine, run_id, kind, summary):
            logger.info("jobs worker: %s is already claimed; not run", run_id)
            return "taken"
        with self._lock:
            self._in_flight.add(run_id)
        counts: dict[str, Any] = {}
        retries = False

        def record(more: Mapping[str, Any]) -> None:
            counts.update(more)
            job_runs.merge_summary(self._engine, run_id, {"counts": dict(counts)})

        run = JobRun(
            name=name,
            kind=kind,
            corpus_root=self._corpus_root,
            slot=slot,
            attempt=attempt,
            run_id=run_id,
            first_run_id=first,
            record=record,
            outcome=functools.partial(job_runs.add_outcome, self._engine, run_id),
        )
        try:
            job.run(run)
        except JobSkipped as skip:
            logger.info("jobs worker: %s skipped: %s", run_id, skip.reason)
            closed = job_runs.end_attempt(
                self._engine,
                run_id,
                job_runs.SKIPPED,
                {"end_reason": skip.reason, "counts": counts},
                end_reason=skip.reason,
            )
            outcome = job_runs.SKIPPED if closed else job_runs.STALE
            if closed:
                self.last_skip_reason = skip.reason
        except Exception as exc:  # noqa: BLE001 - a job's failure is its row's, never the worker's
            logger.warning("jobs worker: %s failed: %s", run_id, type(exc).__name__)
            # The job's text may carry a request URL with its key, or a token (#2842).
            message = cap_reason(redact_for_log(redact_urls(str(exc))), 500)
            error = {"type": type(exc).__name__, "message": message}
            closed = job_runs.end_attempt(
                self._engine, run_id, job_runs.FAILED, {"error": error, "counts": counts}
            )
            outcome = job_runs.FAILED if closed else job_runs.STALE
            retries = closed and retry and attempt < job.max_attempts
            if closed:
                _emit_failed(run_id, summary, trigger, type(exc).__name__, final=not retries)
            if retries:
                self._retry_later(name, kind, slot, attempt + 1, job.backoff_s)
        else:
            closed = job_runs.end_attempt(
                self._engine, run_id, job_runs.SUCCEEDED, {"counts": counts}
            )
            outcome = job_runs.SUCCEEDED if closed else job_runs.STALE
        finally:
            with self._lock:
                self._in_flight.discard(run_id)
        if not retries:
            self._hand_on(name, slot, outcome, run_id)
        return outcome

    def _hand_on(self, name: str, slot: datetime, outcome: str, run_id: str) -> None:
        """After ``name``'s slot has ended: run its dependents for the slot when it succeeded or
        the job skipped it; record them ``skipped`` when it failed or went stale."""
        from podcast_scraper.db import job_runs

        for dep in self._dependents.get(name, ()):
            if self._stopped.is_set():
                return
            kind = self._entries[dep].kind
            if outcome in (job_runs.SUCCEEDED, job_runs.SKIPPED):
                attempt = self._dependent_attempt(dep, slot)
                if attempt is not None:
                    self.run_attempt(dep, kind, slot, attempt, trigger=AFTER_TRIGGER, after=run_id)
            elif outcome in (job_runs.FAILED, job_runs.STALE):
                self._record_skipped(dep, kind, slot, f"after {name} ended {outcome}", run_id)

    def _dependent_attempt(self, dep: str, slot: datetime) -> Optional[int]:
        """The attempt to run ``dep`` as for ``slot`` once its upstream has: 1 with no row; the
        next when its newest row ended ``stale`` (it was interrupted, and the rerun at start left
        it to this hand-on so that it runs after its upstream), is ``missed`` (no worker ran it,
        and its upstream's slot has now ended) or is the ``skipped`` record of an upstream that
        ended failed or stale (#2844); else ``None``: it succeeded, the job itself skipped the
        slot, or its own attempts stand."""
        from podcast_scraper.db import job_runs

        attempts = job_runs.slot_attempts(self._engine, dep, slot)
        if not attempts:
            return 1
        if any(status == job_runs.SUCCEEDED for _, status, _ in attempts):
            return None
        attempt, status, reason = attempts[-1]
        if status in (job_runs.STALE, job_runs.MISSED):
            return attempt + 1
        if status == job_runs.SKIPPED and _AFTER_UPSTREAM_SKIP.match(reason or ""):
            return attempt + 1
        return None

    def _handed_on(self, name: str, slot: datetime) -> bool:
        """Whether ``name``'s slot ended so that ``_hand_on`` runs its dependents: an attempt
        succeeded, or the newest is the job's own skip (not the record of an upstream's end)."""
        from podcast_scraper.db import job_runs

        attempts = job_runs.slot_attempts(self._engine, name, slot)
        if any(status == job_runs.SUCCEEDED for _, status, _ in attempts):
            return True
        if not attempts:
            return False
        _, status, reason = attempts[-1]
        return status == job_runs.SKIPPED and not _AFTER_UPSTREAM_SKIP.match(reason or "")

    def _record_skipped(
        self, name: str, kind: str, slot: datetime, reason: str, upstream: str
    ) -> None:
        """A ``skipped`` row for ``name``'s slot without running it, and the same for its own
        dependents: a record, not an alert (the upstream's failure already alerted)."""
        from podcast_scraper.db import job_runs

        run_id = job_runs.attempt_natural_id(name, slot, 1)
        summary = {
            "job_kind": kind,
            "entry": name,
            "slot": job_runs.slot_iso(slot),
            "attempt": 1,
            "first_attempt": run_id,
            "trigger": AFTER_TRIGGER,
            "after": upstream,
            job_runs.WORKER_KEY: self.worker_id,
        }
        if not job_runs.claim_attempt(self._engine, run_id, kind, summary):
            return
        job_runs.end_attempt(
            self._engine, run_id, job_runs.SKIPPED, {"end_reason": reason}, end_reason=reason
        )
        for dep in self._dependents.get(name, ()):
            self._record_skipped(dep, self._entries[dep].kind, slot, reason, run_id)

    def _retry_later(
        self, name: str, kind: str, slot: datetime, attempt: int, delay: float
    ) -> None:
        def _run() -> None:
            with self._lock:
                self._timers.discard(timer)
                self._retrying.add(timer)
            try:
                self.run_attempt(name, kind, slot, attempt)
            except Exception:  # noqa: BLE001 - a timer thread has nobody to raise to
                logger.exception("jobs worker: retry %d of %s failed to run", attempt, name)
            finally:
                with self._lock:
                    self._retrying.discard(timer)

        timer = threading.Timer(delay, _run)
        timer.daemon = True
        timer.name = f"jobs-retry-{name}-{attempt}"
        with self._lock:
            if self._stopped.is_set():
                return
            self._timers.add(timer)
        timer.start()

    # --- heartbeat ------------------------------------------------------

    def _sweep(self) -> int:
        """Close what a dead worker left running under this schedule's entries: attempts whose
        worker's beat (else claim) is older than the stale-after; never this worker's in-flight
        ones. Age alone decides: a fresh row of this worker's that is not in flight yet is one
        being claimed."""
        from podcast_scraper.db.job_runs import mark_entries_stale

        return mark_entries_stale(
            self._engine,
            list(self._entries),
            stale_after_s=self._stale_after_s,
            keep=self.in_flight,
        )

    def _tick(self) -> None:
        """One beat: the heartbeat file, the in-flight attempts' beat, and the sweep again, so an
        attempt whose worker died after this one started is closed and its slot run once more."""
        from podcast_scraper.db.job_runs import beat_attempts

        # The whole beat is guarded: a beat thread that died would leave this worker's attempts
        # unstamped, and every other worker would close them.
        try:
            self._write_heartbeat()
            beat_attempts(self._engine, self.in_flight)
            swept = self._sweep()
            entries = list(self._entries.values())
            self._record_lost_hand_ons(entries)
            self._flush_pending_missed()
            if not swept:
                return
            logger.warning("jobs worker: marked %d attempt(s) whose worker stopped as stale", swept)
            self._record_interrupted(entries)
            reruns = self._plan_reruns(entries)
            if reruns and not self._stopped.is_set():
                self._spawn_catch_up((), reruns, "jobs-rerun")
        except Exception:  # noqa: BLE001 - a lost beat is retried at the next one
            logger.exception("jobs worker: the beat failed; the next one tries again")

    def _beat_loop(self) -> None:
        while not self._stopped.wait(self._heartbeat_every_s):
            self._tick()

    def _write_heartbeat(self) -> None:
        """``{"at", "pid", "entries", "in_flight"}``; a health check reads ``at``."""
        body = {
            "at": self._clock().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pid": os.getpid(),
            "worker": self.worker_id,
            "entries": sorted(n for n, e in self._entries.items() if e.enabled),
            "in_flight": self.in_flight,
        }
        path = self._heartbeat
        try:
            write_json_atomic(path, body, sort_keys=True)
        except OSError as exc:
            logger.warning("jobs worker: heartbeat %s not written (%s)", path, type(exc).__name__)


# --- the ``jobs`` command ---------------------------------------------------


def _utc_slot(text: str) -> datetime:
    try:
        slot = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not an ISO-8601 time (2026-12-25T04:00:00Z)"
        ) from exc
    if slot.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{text!r} has no UTC offset; add Z or +HH:MM")
    return slot


def _schedule_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--schedule",
        required=True,
        type=Path,
        help=f"The worker's own schedule file: a YAML list under {SCHEDULE_KEY}:.",
    )
    parser.add_argument("--corpus-root", required=True, type=Path, help="The corpus directory.")


def _logging_parent() -> argparse.ArgumentParser:
    """``--log-level``, ``--log-file`` and ``--json-logs``, named as the pipeline names them."""
    from podcast_scraper import config

    logs = argparse.ArgumentParser(add_help=False)
    logs.add_argument(
        "--log-level",
        default=config.DEFAULT_LOG_LEVEL,
        type=str.upper,
        help="Logging level (e.g., DEBUG, INFO).",
    )
    logs.add_argument("--log-file", default=None, help="Also write the log to this file.")
    logs.add_argument(
        "--json-logs", action="store_true", dest="json_logs", help="Structured JSON logs."
    )
    return logs


def parse_jobs_argv(argv: Sequence[str]) -> argparse.Namespace:
    """``jobs run --schedule FILE --corpus-root DIR [--heartbeat FILE]`` and ``jobs once
    --schedule FILE --corpus-root DIR --entry NAME [--slot TIME]``. ``--config`` is the
    pipeline's config in this CLI, so the schedule has a flag of its own."""
    parser = argparse.ArgumentParser(
        prog="podcast_scraper jobs",
        description="Run installed extensions' data jobs on a schedule (no port).",
    )
    # The CLI's logging options, on every command, applied before it runs (#2846).
    logs = _logging_parent()
    sub = parser.add_subparsers(dest="jobs_command", required=True)
    once = sub.add_parser(
        "once",
        parents=[logs],
        help="Run one attempt of a schedule entry now, in the foreground, with no retry.",
    )
    _schedule_args(once)
    once.add_argument("--entry", required=True, help=f"The entry's name under {SCHEDULE_KEY}:.")
    once.add_argument(
        "--slot",
        type=_utc_slot,
        default=None,
        help="The slot the attempt belongs to, ISO-8601 with an offset "
        "(default: the entry's latest slot at or before now).",
    )
    listing = sub.add_parser(
        "list", parents=[logs], help="Print the data job attempts' rows, newest first (read-only)."
    )
    listing.add_argument("--entry", default=None, help="Only this schedule entry's attempts.")
    listing.add_argument(
        "--status", default=None, choices=LIST_STATUSES, help="Only attempts that ended so."
    )
    listing.add_argument("--limit", type=int, default=50, help="At most this many rows (50).")
    listing.add_argument(
        "--json", action="store_true", help="One JSON object per row instead of a table."
    )
    outcomes = sub.add_parser(
        "outcomes",
        parents=[logs],
        help="Print one attempt's per-unit outcomes, in the order written (read-only).",
    )
    outcomes.add_argument("--run-id", required=True, help="The attempt's natural id (jobs list).")
    outcomes.add_argument(
        "--json", action="store_true", help="One JSON object per row instead of a table."
    )
    run = sub.add_parser(
        "run", parents=[logs], help="Start the jobs worker; it runs until SIGTERM or SIGINT."
    )
    _schedule_args(run)
    run.add_argument(
        "--heartbeat",
        type=Path,
        default=None,
        help=f"Heartbeat file (default <corpus-root>/{HEARTBEAT_RELPATH}).",
    )
    args = parser.parse_args(list(argv))
    args.command = "jobs"
    return args


def _pipeline_engine() -> Any:
    """The run-record engine: ``jobs_rw`` when its URL is set, else ``pipeline_rw``."""
    from podcast_scraper.db import engines, settings

    jobs_rw = settings.jobs_rw_settings()
    if jobs_rw is not None:
        return engines.open_jobs_rw_engine(jobs_rw)
    engines.init_pipeline_engine()
    return engines.pipeline_rw_engine()


def _corpus_writers(jobs: Mapping[str, DataJob], log: logging.Logger) -> bool:
    """On ``jobs_rw``: open ``pipeline_rw`` when an installed job writes the corpus, else refuse
    it to the process. ``False`` when a writer is installed and ``pipeline_rw`` cannot open."""
    from podcast_scraper.db import engines, settings

    if settings.jobs_rw_settings() is None:
        return True
    writers = sorted(k for k, j in jobs.items() if j.writes_corpus)
    if not writers:
        engines.refuse_pipeline_engine(
            "this jobs worker writes its records as jobs_rw, and no installed data job "
            "declares writes_corpus=True, so none may open pipeline_rw"
        )
        return True
    try:
        engines.init_pipeline_engine()
    except Exception as exc:  # noqa: BLE001 - not configured, unreachable or not at head
        log.error(
            "jobs: %s write the corpus and pipeline_rw did not open: %s: %s",
            ", ".join(writers),
            type(exc).__name__,
            exc,
        )
        return False
    return True


def run_jobs_cli(
    args: argparse.Namespace,
    log: logging.Logger,
    *,
    engine: Callable[[], Any] = _pipeline_engine,
    install_signals: bool = True,
) -> int:
    """``run``: the worker until a signal; ``2`` when it cannot run, ``143`` after SIGTERM.
    ``once``: ``0`` when the attempt succeeded, ``1`` when it did not, ``2`` when it cannot run,
    ``143`` after SIGTERM (its row closed ``stale``). ``list``: ``0``, or ``2`` with no
    pipeline database."""
    if args.jobs_command == "list":
        return _list(args, log, engine=engine)
    if args.jobs_command == "outcomes":
        return _outcomes(args, log, engine=engine)
    try:
        from podcast_scraper.extensions import data_jobs

        jobs = data_jobs()
    except Exception as exc:  # noqa: BLE001 - a broken entry point raises while loading
        log.error("jobs: the installed extensions did not load: %s: %s", type(exc).__name__, exc)
        return EXIT_REFUSED
    if not _corpus_writers(jobs, log):
        return EXIT_REFUSED
    worker = JobsWorker(
        args.schedule,
        args.corpus_root,
        engine=engine,
        jobs=jobs,
        heartbeat=getattr(args, "heartbeat", None),
    )
    if args.jobs_command == "once":
        return _run_once(worker, args, log, install_signals=install_signals)
    received: list[int] = []

    def _on_signal(signum: int, _frame: Any) -> None:
        received.append(signum)
        worker.stop(signalled=True)

    # Before start: the heartbeat and the first attempts begin inside it, so a signal from then
    # on must end the worker by its handler, not by the default action.
    if install_signals:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    try:
        worker.start()
    except WorkerRefused as exc:
        log.error("jobs: %s", exc)
        return EXIT_REFUSED
    if received:
        # Signalled while starting: stop again, for what start set going after the first stop.
        worker.stop(signalled=True)
    while not worker.wait(1.0):
        pass
    # One stop rule for every trigger: the attempts in flight run to their end (their rows are
    # already closed stale), and the command returns after them.
    if worker.in_flight:
        log.info("jobs: waiting for %d attempt(s) in flight to end", len(worker.in_flight))
    worker.wait_ended()
    if received and received[0] == signal.SIGTERM:
        return EXIT_SIGNAL
    return EXIT_OK


def _run_once(
    worker: JobsWorker, args: argparse.Namespace, log: logging.Logger, *, install_signals: bool
) -> int:
    def _on_signal(signum: int, _frame: Any) -> None:
        worker.stop(signalled=True)
        raise SystemExit(EXIT_SIGNAL)

    if install_signals:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    try:
        outcome = worker.run_once(args.entry, slot=args.slot)
    except WorkerRefused as exc:
        log.error("jobs: %s", exc)
        return EXIT_REFUSED
    log.info("jobs: %s ended %s", args.entry, outcome)
    if outcome == "skipped":
        print(f"skipped: {worker.last_skip_reason}")
    return EXIT_OK if outcome in ("succeeded", "skipped") else EXIT_FAILED


def _utc_text(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _list_cells(row: Mapping[str, Any]) -> tuple[str, ...]:
    summary = row["summary"] or {}
    error = summary.get("error") or {}
    return (
        str(summary.get("entry", "-")),
        str(summary.get("slot", "-")),
        str(summary.get("attempt", "-")),
        str(summary.get("trigger", "schedule")),
        str(row["status"]),
        _utc_text(row["created_at"]) or "-",
        str(row.get("end_reason") or error.get("type", "-")),
    )


def _list(args: argparse.Namespace, log: logging.Logger, *, engine: Callable[[], Any]) -> int:
    from podcast_scraper.db.job_runs import list_attempts, outcome_counts

    try:
        db = engine()
        rows = list_attempts(db, entry=args.entry, status=args.status, limit=args.limit)
    except Exception as exc:  # noqa: BLE001 - not configured, unreachable or not at head
        log.error("jobs: no pipeline database: %s: %s", type(exc).__name__, exc)
        return EXIT_REFUSED
    if args.json:
        counts = outcome_counts(db, [r["natural_id"] for r in rows])
        for row in rows:
            body = dict(row)
            body["outcomes"] = counts.get(row["natural_id"], {})
            body["created_at"] = _utc_text(row["created_at"])
            body["finished_at"] = _utc_text(row["finished_at"])
            print(json.dumps(body, sort_keys=True))
        return EXIT_OK
    table = [_LIST_HEADER, *(_list_cells(r) for r in rows)]
    widths = [max(len(line[i]) for line in table) for i in range(len(_LIST_HEADER))]
    for line in table:
        print("  ".join(cell.ljust(w) for cell, w in zip(line, widths)).rstrip())
    return EXIT_OK


_OUTCOMES_HEADER = ("KEY", "OUTCOME", "ITEM")


def _outcomes(args: argparse.Namespace, log: logging.Logger, *, engine: Callable[[], Any]) -> int:
    from podcast_scraper.db.job_runs import outcomes_of

    try:
        rows = outcomes_of(engine(), args.run_id)
    except Exception as exc:  # noqa: BLE001 - not configured, unreachable or not at head
        log.error("jobs: no pipeline database: %s: %s", type(exc).__name__, exc)
        return EXIT_REFUSED
    if rows is None:
        log.error("jobs: no job attempt %s", args.run_id)
        return EXIT_REFUSED
    if args.json:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
        return EXIT_OK
    table = [
        _OUTCOMES_HEADER,
        *(
            (str(r["key"]), r["outcome"], "-" if r["item_id"] is None else str(r["item_id"]))
            for r in rows
        ),
    ]
    widths = [max(len(line[i]) for line in table) for i in range(len(_OUTCOMES_HEADER))]
    for line in table:
        print("  ".join(cell.ljust(w) for cell, w in zip(line, widths)).rstrip())
    return EXIT_OK
