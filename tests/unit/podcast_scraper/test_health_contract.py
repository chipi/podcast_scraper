"""The health contract's components, capabilities and metrics (plan row 37), with fake checks."""

from __future__ import annotations

import threading
import time
from typing import Iterator

import pytest

from podcast_scraper import health_contract as hc

pytestmark = pytest.mark.unit


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def registry() -> Iterator[None]:
    """Each test starts from an empty registry; the process's own is put back after."""
    saved = (dict(hc._components), {k: list(v) for k, v in hc._capabilities.items()})
    hc._components.clear()
    hc._capabilities.clear()
    hc._capabilities.update({"api": [], "search": []})
    yield
    hc._components.clear()
    hc._components.update(saved[0])
    hc._capabilities.clear()
    hc._capabilities.update(saved[1])


def _probe(check, clock: Clock, **kw) -> hc.ComponentProbe:
    return hc.ComponentProbe("database", "database", check, clock=clock, **kw)


def test_before_any_check_the_component_is_unknown_and_nothing_is_ready() -> None:
    hc.register_component(_probe(lambda: hc.Reading(hc.UP), Clock()))
    body = hc.health_body("v")
    assert body["contract"] == "flotilla.health/1"
    assert body["components"][0]["status"] == "unknown"
    assert body["status"] == "unknown"
    assert body["capabilities"]["api"] == {
        "ready": False,
        "needs": ["database"],
        "blocked_by": ["database"],
    }


def test_an_up_check_makes_every_capability_that_needs_it_ready() -> None:
    clock = Clock()
    probe = _probe(lambda: hc.Reading(hc.UP, latency_ms=3), clock)
    hc.register_component(probe, needed_by=("api", "search"))
    probe.probe_once()
    body = hc.health_body("v")
    comp = body["components"][0]
    assert comp["status"] == "up" and comp["latency_ms"] == 3 and comp["reason"] is None
    assert comp["checked_at"] == "2027-01-15T08:00:00Z"
    assert body["status"] == "up"
    assert body["capabilities"]["search"] == {
        "ready": True,
        "needs": ["database"],
        "blocked_by": [],
    }


def test_degraded_serves_its_reason_and_blocks_readiness() -> None:
    probe = _probe(
        lambda: hc.Reading(hc.DEGRADED, reason="corpus exclusive lease held by x"), Clock()
    )
    hc.register_component(probe)
    probe.probe_once()
    body = hc.health_body("v")
    assert body["components"][0]["reason"] == "corpus exclusive lease held by x"
    assert body["status"] == "degraded"
    assert body["capabilities"]["api"]["blocked_by"] == ["database"]


def test_one_failure_keeps_the_status_and_two_in_a_row_are_down() -> None:
    clock = Clock()
    results: list[hc.Reading | Exception] = [
        hc.Reading(hc.UP),
        RuntimeError("refused"),
        RuntimeError("refused"),
    ]

    def check() -> hc.Reading:
        got = results.pop(0)
        if isinstance(got, Exception):
            raise got
        return got

    probe = _probe(check, clock)
    probe.probe_once()
    clock.now += 10
    probe.probe_once()
    assert probe.component()["status"] == "up"
    assert probe.component()["reason"] == "RuntimeError: refused"
    clock.now += 10
    probe.probe_once()
    comp = probe.component()
    assert comp["status"] == "down"
    assert comp["since"] == "2027-01-15T08:00:20Z"


def test_a_hung_check_times_out_and_the_body_still_answers_at_once() -> None:
    release = threading.Event()
    probe = _probe(lambda: (release.wait(10), hc.Reading(hc.UP))[1], Clock(), timeout_s=0.1)
    hc.register_component(probe)
    try:
        probe.probe_once()  # times out
        probe.probe_once()  # the first is still running: a second failure, none started beside it
        started = time.monotonic()
        body = hc.health_body("v")
        assert time.monotonic() - started < 0.05
    finally:
        release.set()
    comp = body["components"][0]
    assert comp["status"] == "down"
    assert comp["reason"] == "a check started earlier is still running after a further 0.1 s"


def test_no_success_for_thirty_seconds_is_down() -> None:
    clock = Clock()
    probe = _probe(lambda: hc.Reading(hc.UP), clock)
    probe.probe_once()
    clock.now += 31
    comp = probe.component()
    assert comp["status"] == "down"
    assert comp["reason"] == "no check succeeded in 30 s"
    assert comp["since"] == "2027-01-15T08:00:30Z"


def test_a_recovery_resets_since() -> None:
    clock = Clock()
    outcomes = iter([RuntimeError("x"), RuntimeError("x"), None])

    def check() -> hc.Reading:
        got = next(outcomes)
        if got is not None:
            raise got
        return hc.Reading(hc.UP)

    probe = _probe(check, clock)
    probe.probe_once()
    probe.probe_once()
    clock.now += 5
    probe.probe_once()
    assert probe.component()["status"] == "up"
    assert probe.component()["since"] == "2027-01-15T08:00:05Z"


def test_a_surface_component_joins_the_api_capability() -> None:
    clock = Clock()
    db = _probe(lambda: hc.Reading(hc.UP), clock)
    worker = hc.ComponentProbe(
        "reel-clips-worker", "process", lambda: hc.Reading(hc.DOWN, "cannot start"), clock=clock
    )
    hc.register_component(db, needed_by=("api", "search"))
    hc.register_component(worker, needed_by=("api",))
    db.probe_once()
    worker.probe_once()
    caps = hc.health_body("v")["capabilities"]
    assert caps["api"]["blocked_by"] == ["reel-clips-worker"]
    assert caps["search"]["ready"] is True


def test_names_are_kebab_case() -> None:
    with pytest.raises(ValueError):
        hc.ComponentProbe("state_database", "database", lambda: hc.Reading(hc.UP))
    with pytest.raises(ValueError):
        hc.register_component(_probe(lambda: hc.Reading(hc.UP), Clock()), needed_by=("Scheduled",))


def test_the_metrics_give_the_same_answer_as_the_body() -> None:
    clock = Clock()
    db = _probe(lambda: hc.Reading(hc.DEGRADED, "slow"), clock)
    never = hc.ComponentProbe("state-database", "database", lambda: hc.Reading(hc.UP), clock=clock)
    hc.register_component(db, needed_by=("api", "search"))
    hc.register_component(never, needed_by=("api",))
    db.probe_once()
    up, ready = hc.metric_values()
    body = hc.health_body("v")
    assert up == {"database": 0.5}  # unknown is absent (H9)
    assert ready == {n: float(c["ready"]) for n, c in body["capabilities"].items()}
    assert ready == {"api": 0.0, "search": 0.0}


def test_with_no_component_nothing_is_failing() -> None:
    body = hc.health_body("v")
    assert body["status"] == "up"
    assert body["capabilities"]["api"] == {"ready": True, "needs": [], "blocked_by": []}


def test_an_unregistered_component_leaves_the_body_and_the_capabilities() -> None:
    hc.register_component(_probe(lambda: hc.Reading(hc.UP), Clock()), needed_by=("api", "search"))
    hc.unregister_component("database")
    body = hc.health_body("v")
    assert body["components"] == []
    assert body["capabilities"]["search"]["needs"] == []
