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


def test_an_enricher_whose_last_attempt_was_ok_is_named_when_an_earlier_one_failed() -> None:
    """A row's ``status`` is its last attempt's (``run_summary.py``, ``last_run_status``); the run
    fails on any failed, timed-out or quarantined attempt (``_aggregate_run_status``). Common's CI
    run 49662179297 printed 'run failed:' and no enricher because of that difference."""
    summary = {
        "status": "failed",
        "per_enricher": {
            "insight_density": _row("ok", runs_total=6),
            "insight_sentiment": _row(
                "ok", runs_total=6, runs_timeout=1, error_samples=["hard timeout (5s)"]
            ),
            "grounding_rate": _row("ok", runs_total=6, runs_quarantined=1),
        },
    }
    with pytest.raises(AssertionError) as raised:
        assert_run_ok(SimpleNamespace(status="failed", run_summary=summary))
    message = str(raised.value)
    assert "insight_sentiment: ok" in message and "timeouts 1" in message
    assert "hard timeout (5s)" in message
    assert "grounding_rate: ok" in message and "quarantined 1" in message
    assert "insight_density" not in message


def test_a_failed_run_with_no_failed_attempt_prints_every_enricher_and_the_run_fields() -> None:
    summary = {
        "status": "failed",
        "run_id": "r9",
        "started_at": "2026-12-15T22:27:00Z",
        "finished_at": "2026-12-15T22:28:54Z",
        "duration_ms": 113982,
        "per_enricher": {"insight_density": _row("ok", runs_total=6)},
    }
    with pytest.raises(AssertionError) as raised:
        assert_run_ok(SimpleNamespace(status="failed", run_summary=summary))
    message = str(raised.value)
    assert "no enricher has a failed attempt" in message
    assert "insight_density: ok" in message
    assert "duration_ms 113982" in message and "run_id r9" in message


def test_an_ok_run_passes() -> None:
    assert_run_ok(SimpleNamespace(status="ok", run_summary={"per_enricher": {}}))
