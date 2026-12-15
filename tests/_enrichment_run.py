"""An enrichment run's status, asserted with what failed in it.

``assert result.status == "ok", result.run_summary`` printed only the summary's first keys: pytest
cuts a dict that long, so Common's CI run 49644788652 said 'failed' and named no enricher. This
names each enricher that is not ok, with its errors and wall time."""

from __future__ import annotations

from typing import Any


def not_ok(summary: dict[str, Any]) -> str:
    """The run's status, then one line per enricher whose status is not ``ok``."""
    lines = [f"run {summary.get('status')}:"]
    for eid, row in sorted(summary.get("per_enricher", {}).items()):
        if row.get("status") != "ok":
            lines.append(
                f"  {eid}: {row.get('status')} in {row.get('duration_ms')} ms, "
                f"runs {row.get('runs_total')}, failed {row.get('runs_failed')}, "
                f"timeouts {row.get('runs_timeout')}, errors {row.get('error_samples')}"
            )
    return "\n".join(lines)


def assert_run_ok(result: Any) -> None:
    """Fail with :func:`not_ok` unless ``result`` (an ``EnrichmentRunResult``) ended ``ok``."""
    assert result.status == "ok", not_ok(result.run_summary)
