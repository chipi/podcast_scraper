"""Did the repair repair what it was asked to repair?

WHY THIS EXISTS (2026-08-18). A run was dispatched to fix 32 named episodes. It ran for six
hours, re-transcribed roughly 181 OTHER episodes, repaired none of the 32, and reported nothing
that made any of that visible. Establishing "it repaired zero of thirty-two" took a separate
audit against the live corpus API, after the money was gone.

The denominator is the whole point. A run that says ``repaired 32/32`` and a run that says
``repaired 0/32, unmatched: [...]`` are the same log line with different numbers, and one of them
is an incident. Without the line, the two are indistinguishable without an audit.

SCOPE, and why this is process-scoped like the run budget: a work-list is corpus-wide but the
pipeline runs once per feed, each with its own config and output directory. A 32-episode list
drawn from two feeds matches nothing in the other twelve — normal, not an error — so no single
feed can tell whether the batch as a whole succeeded. Only the process can.

WHAT "MATCHED" MEANS, precisely. It means selection found the episode on disk and included it in
the run. It does NOT mean the episode was successfully reprocessed: an episode can be selected
and then fail in transcription or enrichment. Matched-but-not-completed is reported separately
rather than folded in, because a report that overstates what it verified is how the last one
became invisible.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class WorklistReport:
    """What was asked for, what selection found, and what actually finished."""

    requested: Set[str] = field(default_factory=set)
    matched: Set[str] = field(default_factory=set)
    completed: Set[str] = field(default_factory=set)
    # Requested episodes that needed nothing: counted as completed (the request was met) but said
    # apart, because "repaired 5/5" over a corpus the stage did not touch is the overstatement this
    # module exists to avoid. Always a subset of ``completed``.
    already_right: Set[str] = field(default_factory=set)
    # Requested episodes the stage looked at and, BY DESIGN, left as they were: id -> the reason
    # (``NoWindowAccepted`` when every repair window failed the guards, ``PlainTranscript``, ...).
    # NOT completed -- the episode is still wrong, so a run of only these still repaired nothing --
    # but not "did NOT finish" either: they finished, and the guards said no. 2026-10-15: 17 of a
    # 24-episode ``repunctuate_only`` were refused and logged at ERROR as unfinished, which reads
    # (and files) as a crash.
    declined: Dict[str, str] = field(default_factory=dict)
    # Requested episodes refused outright and withdrawn from what is served: id -> the reason
    # (``TranscriptLanguageMismatch``, #2375). Counted as completed -- refused and not served is the
    # state the request asked for -- but said apart, like ``already_right``. 2026-10-16: a reprocess
    # of the two Turkish episodes refused and withdrew both, as designed, and exited 1 as
    # "repaired 0/2 · 2 selected but did NOT finish".
    refused: Dict[str, str] = field(default_factory=dict)
    # 2026-08-28: "NOT FOUND in any feed's corpus" was claimed even when the batch halted
    # (cost cap) before some feeds ever ran selection — an episode in an unsearched feed is
    # not absent, it is unsearched. The batch driver declares how many feeds it PLANS; each
    # feed's selection pass marks itself searched; the summary only claims corpus-wide
    # absence when every planned feed was actually searched.
    feeds_planned: int = 0
    feeds_searched: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @staticmethod
    def _clean(ids: Iterable[Any]) -> Set[str]:
        """Normalise a list of ids, dropping empties.

        The None check is explicit and NOT `if str(i).strip()`: str(None) is "None", a perfectly
        truthy five-character string, so the naive form silently invents an episode called
        "None" and then reports it forever as NOT FOUND.
        """
        out: Set[str] = set()
        for i in ids:
            if i is None:
                continue
            key = str(i).strip()
            if key:
                out.add(key)
        return out

    def set_feeds_planned(self, n: int) -> None:
        """Declare the batch's feed count (call once, before the per-feed loop)."""
        with self._lock:
            self.feeds_planned = max(int(n), 0)

    def mark_feed_searched(self) -> None:
        """One feed's selection pass ran to the point of consulting the work-list."""
        with self._lock:
            self.feeds_searched += 1

    def request(self, ids: Iterable[Any]) -> None:
        """Record the ids this run was asked to repair. Idempotent across feeds."""
        with self._lock:
            self.requested.update(self._clean(ids))

    def mark_matched(self, ids: Iterable[Any]) -> None:
        """Record ids that selection found on disk and included in the run."""
        with self._lock:
            self.matched.update(self._clean(ids))

    def mark_completed(self, episode_id: Optional[str], guid: Optional[str] = None) -> None:
        """Record that a requested episode finished its pipeline.

        Accepts either identifier because the work-list is matched on both: detectors emit
        whichever the artifact carries, so a list can name episode_ids, guids, or a mix.
        """
        with self._lock:
            for candidate in (episode_id, guid):
                key = str(candidate or "").strip()
                if key and key in self.requested:
                    self.completed.add(key)

    def mark_already_right(self, episode_id: Optional[str], guid: Optional[str] = None) -> None:
        """Record that a requested episode needed no work: complete, but not repaired.

        For a reprocess whose goal state may already hold (``repunctuate_only`` on an episode with
        no unpunctuated window). Without it a repeat of a finished repair would read "repaired 0/N"
        and fail the run, which is wrong: nothing is left unrepaired.
        """
        with self._lock:
            for candidate in (episode_id, guid):
                key = str(candidate or "").strip()
                if key and key in self.requested:
                    self.completed.add(key)
                    self.already_right.add(key)

    def mark_declined(
        self, episode_id: Optional[str], guid: Optional[str] = None, *, reason: str
    ) -> None:
        """Record that a requested episode ran and the stage, by design, changed nothing.

        Not completed (see ``declined``). A later ``mark_completed`` for the same id wins: an
        episode the stage both refused and finished is finished.
        """
        with self._lock:
            for candidate in (episode_id, guid):
                key = str(candidate or "").strip()
                if key and key in self.requested:
                    self.declined[key] = reason

    def mark_refused(
        self, episode_id: Optional[str], guid: Optional[str] = None, *, reason: str
    ) -> None:
        """Record that a requested episode was refused and is not served: complete, not repaired."""
        with self._lock:
            for candidate in (episode_id, guid):
                key = str(candidate or "").strip()
                if key and key in self.requested:
                    self.completed.add(key)
                    self.refused[key] = reason

    @property
    def active(self) -> bool:
        """True only when this run was given a work-list; otherwise there is nothing to report."""
        with self._lock:
            return bool(self.requested)

    @property
    def unmatched(self) -> List[str]:
        """Requested episodes that selection never found — the silent-failure case."""
        with self._lock:
            return sorted(self.requested - self.matched)

    @property
    def matched_nothing(self) -> bool:
        """Given a work-list, and selection found NONE of it — the run did no requested work.

        This is the case that must FAIL the run, not merely log (#50). It is deliberately narrower
        than "anything unmatched": a few stale ids beside real repairs is #1855's WARNING case and
        stays a success. Only the total miss turns into a nonzero exit.
        """
        with self._lock:
            return bool(self.requested) and not self.matched

    @property
    def repaired_nothing(self) -> bool:
        """Given a work-list, and NOT ONE requested episode finished — whatever the reason.

        ``matched_nothing`` is one way to get here; the other is selection finding every episode and
        each of them then refusing or failing. Prod, 2026-09-29: a ``rederive_only`` for two
        omnycontent episodes matched both, refused both ("found metadata but no transcript"), and
        exited 0 — a repair of 0/2 recorded as ``succeeded``. The run-level outcome is the same as
        the total miss, so the exit code is too.

        A PARTIAL repair still succeeds (and logs the unfinished ids at ERROR): failing a batch that
        repaired 19 of 20 would bury the 19 behind a red status.
        """
        with self._lock:
            return bool(self.requested) and not self.completed

    @property
    def incomplete(self) -> List[str]:
        """Selected but never finished: started and then failed, rather than never started."""
        with self._lock:
            return sorted(self.matched - self.completed - set(self.declined))

    @property
    def declined_ids(self) -> List[str]:
        """Selected, ran, and left as they were by design (not completed, not failed)."""
        with self._lock:
            return sorted(set(self.declined) - self.completed)

    def summary(self, *, max_listed: int = 20) -> str:
        """The line an operator should be able to read instead of running an audit."""
        with self._lock:
            total = len(self.requested)
            done = len(self.completed)
            line = f"work-list: repaired {done}/{total}"
            if self.already_right:
                line += f" ({len(self.already_right)} of them already right, nothing to repair)"
            if self.refused:
                counts: Dict[str, int] = {}
                for reason in self.refused.values():
                    counts[reason] = counts.get(reason, 0) + 1
                why = ", ".join(f"{r} {n}" for r, n in sorted(counts.items()))
                ids = sorted(self.refused)
                shown = ", ".join(ids[:max_listed])
                more = f" (+{len(ids) - max_listed} more)" if len(ids) > max_listed else ""
                line += f" · {len(ids)} of them refused and not served ({why}): [{shown}]{more}"
            unmatched = sorted(self.requested - self.matched)
            declined = sorted(set(self.declined) - self.completed)
            incomplete = sorted(self.matched - self.completed - set(declined))
            if unmatched:
                shown = ", ".join(unmatched[:max_listed])
                more = (
                    f" (+{len(unmatched) - max_listed} more)" if len(unmatched) > max_listed else ""
                )
                if 0 < self.feeds_searched < self.feeds_planned:
                    # The batch halted (cost cap / hard failure) before some feeds ran
                    # selection — an unsearched feed proves nothing about absence.
                    line += (
                        f" · {len(unmatched)} not found in the {self.feeds_searched} of "
                        f"{self.feeds_planned} feeds searched (batch halted before the rest — "
                        f"absence NOT established): [{shown}]{more}"
                    )
                else:
                    line += f" · {len(unmatched)} NOT FOUND in any feed's corpus: [{shown}]{more}"
            if incomplete:
                shown = ", ".join(incomplete[:max_listed])
                more = (
                    f" (+{len(incomplete) - max_listed} more)"
                    if len(incomplete) > max_listed
                    else ""
                )
                line += f" · {len(incomplete)} selected but did NOT finish: [{shown}]{more}"
            if declined:
                reasons: Dict[str, int] = {}
                for key in declined:
                    reasons[self.declined[key]] = reasons.get(self.declined[key], 0) + 1
                why = ", ".join(f"{r} {n}" for r, n in sorted(reasons.items()))
                shown = ", ".join(declined[:max_listed])
                more = (
                    f" (+{len(declined) - max_listed} more)" if len(declined) > max_listed else ""
                )
                line += f" · {len(declined)} left as they were by design ({why}): [{shown}]{more}"
            if not unmatched and not incomplete and not declined and not self.refused and total:
                line += " · all requested episodes repaired"
            return line

    def as_dict(self) -> Dict[str, Any]:
        """Machine-readable form for the run summary document."""
        with self._lock:
            return {
                "requested": len(self.requested),
                "matched": len(self.matched),
                "completed": len(self.completed),
                "already_right": len(self.already_right),
                "unmatched_ids": sorted(self.requested - self.matched),
                "incomplete_ids": sorted(self.matched - self.completed - set(self.declined)),
                "declined": {
                    k: v for k, v in sorted(self.declined.items()) if k not in self.completed
                },
                "refused": dict(sorted(self.refused.items())),
                "feeds_planned": self.feeds_planned,
                "feeds_searched": self.feeds_searched,
            }


_report = WorklistReport()
_report_lock = threading.Lock()


def get_worklist_report() -> WorklistReport:
    """The report for this process."""
    return _report


def rss_guid(episode: Any) -> Optional[str]:
    """The ``<guid>`` of an episode's RSS item, or ``None`` when it has none."""
    item = getattr(episode, "item", None)
    guid = item.find("guid") if item is not None else None
    text: Optional[str] = getattr(guid, "text", None) if guid is not None else None
    return text


def mark_worklist_completed(episode_id: Optional[str], guid: Optional[str]) -> None:
    """:meth:`WorklistReport.mark_completed` on this process's report; never raises, as reporting
    must never fail an episode."""
    try:
        _report.mark_completed(episode_id, guid)
    except Exception:  # noqa: BLE001
        logger.debug("work-list completion not recorded", exc_info=True)


def reset_worklist_report() -> WorklistReport:
    """Start a fresh report. For tests, and for a genuinely new batch within one process."""
    global _report
    with _report_lock:
        _report = WorklistReport()
    return _report


def log_worklist_outcome() -> Optional[str]:
    """Emit the outcome line at the end of a run. Returns it, or None when no work-list was given.

    Severity tracks WHAT is missing, not merely that something is (#1855):

    - ``incomplete`` — an episode whose repair STARTED and then failed. This is the partial-repair
      the loud level exists to catch, so ERROR (survives a log level that hides INFO).
    - ``unmatched`` with ZERO matched — the work-list matched NOTHING in any feed. This is the
      2026-08-18 incident: a run that quietly does nothing while costing money, learned about from a
      corpus audit two days later. It must be LOUD, so ERROR (the ``THE_INCIDENT`` tests capture at
      ERROR precisely to pin this).
    - ``unmatched`` while SOME matched — a few stale / orphaned ids alongside real repairs. Nothing
      lost: every repairable item repaired. So WARNING — visible, but not an error the signal-fleet
      auto-files as a bug on every sweep that carries one stale id.
    - ``declined`` — episodes the stage ran on and left as they were by design (the repair guards
      refused every window). Still wrong, so not completed, but nothing crashed. WARNING.
    - ``refused`` — episodes refused outright and withdrawn (a language the corpus does not
      enable). The request is met, but an episode was not ingested, so WARNING, not INFO.

    The zero-matched carve-out is why this is not simply "any unmatched → WARNING": collapsing the
    total miss into the stale-id case re-buries the exact incident this guard exists to keep loud.
    """
    report = get_worklist_report()
    if not report.active:
        return None
    line = report.summary()
    if report.incomplete or (report.unmatched and not report.matched):
        logger.error("%s", line)
    elif report.unmatched or report.declined_ids or report.refused:
        logger.warning("%s", line)
    else:
        logger.info("%s", line)
    return line
