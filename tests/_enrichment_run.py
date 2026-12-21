"""An enrichment run's status, asserted with what failed in it.

``assert result.status == "ok", result.run_summary`` printed only the summary's first keys: pytest
cuts a dict that long, so Common's CI run 49644788652 said 'failed' and named no enricher. This
names each enricher with a failed attempt, with its errors and wall time.

A row's ``status`` is its last attempt's (``run_summary.py``, ``last_run_status``), while the run
fails on any failed, timed-out or quarantined attempt (``executor._aggregate_run_status``). So an
enricher is named by its counts, not its status: CI run 49662179297 printed 'run failed:' alone when
this read the status."""

from __future__ import annotations

from typing import Any

_FAILED = ("runs_failed", "runs_timeout", "runs_quarantined", "runs_cancelled")
_RUN_FIELDS = ("run_id", "started_at", "finished_at", "duration_ms")


def _line(eid: str, row: dict[str, Any]) -> str:
    return (
        f"  {eid}: {row.get('status')} in {row.get('duration_ms')} ms, "
        f"runs {row.get('runs_total')}, ok {row.get('runs_ok')}, "
        f"failed {row.get('runs_failed')}, timeouts {row.get('runs_timeout')}, "
        f"quarantined {row.get('runs_quarantined')}, cancelled {row.get('runs_cancelled')}, "
        f"errors {row.get('error_samples')}"
    )


def not_ok(summary: dict[str, Any]) -> str:
    """The run's status, then one line per enricher with a failed attempt or a status not ``ok``;
    when none has, every enricher's line and the run's own fields."""
    lines = [f"run {summary.get('status')}:"]
    rows = sorted(summary.get("per_enricher", {}).items())
    bad = [
        (eid, row)
        for eid, row in rows
        if row.get("status") != "ok" or any(row.get(k) for k in _FAILED)
    ]
    if bad:
        lines.extend(_line(eid, row) for eid, row in bad)
        return "\n".join(lines)
    lines.append("  no enricher has a failed attempt; the run's fields and every enricher:")
    lines.append("  " + ", ".join(f"{k} {summary.get(k)}" for k in _RUN_FIELDS))
    lines.extend(_line(eid, row) for eid, row in rows)
    return "\n".join(lines)


def assert_run_ok(result: Any) -> None:
    """Fail with :func:`not_ok` unless ``result`` (an ``EnrichmentRunResult``) ended ``ok``."""
    assert result.status == "ok", not_ok(result.run_summary)
