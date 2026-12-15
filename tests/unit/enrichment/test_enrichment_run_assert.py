"""A failed enrichment run's assertion names each enricher that failed (tests._enrichment_run)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests._enrichment_run import assert_run_ok

pytestmark = pytest.mark.unit


def _row(status: str, **kw: object) -> dict:
    return {
        "status": status,
        "duration_ms": 12,
        "runs_total": 1,
        "runs_failed": 0,
        "runs_timeout": 0,
        "error_samples": [],
        **kw,
    }


def test_a_failed_run_names_each_enricher_that_is_not_ok_with_its_error() -> None:
    summary = {
        "schema_version": "1",
        "run_id": "r",
        "status": "failed",
        "per_enricher": {
            "insight_density": _row("ok"),
            "insight_sentiment": _row(
                "timeout", runs_timeout=1, error_samples=["hard timeout (5s)"], duration_ms=5003
            ),
        },
    }
    with pytest.raises(AssertionError) as raised:
        assert_run_ok(SimpleNamespace(status="failed", run_summary=summary))
    message = str(raised.value)
    assert "insight_sentiment: timeout in 5003 ms" in message
    assert "hard timeout (5s)" in message
    assert "insight_density" not in message


def test_an_ok_run_passes() -> None:
    assert_run_ok(SimpleNamespace(status="ok", run_summary={"per_enricher": {}}))
