"""The health contract (``flotilla.health/1``): components read by background probes, capabilities
that need them, one body for the route and the same answer as metrics (plan row 37).

A component is a :class:`ComponentProbe`: its check runs on a thread every ``interval_s`` and the
route and the metrics read only what the last check left, so neither does IO on the call. Its
status: ``up``, ``degraded`` (it serves, the reason says what is reduced), ``down`` after two checks
in a row fail or time out or when no check succeeded for ``stale_s``, and ``unknown`` before a
check has finished (one failure on its own does not change the status). Names are kebab-case and
never renamed (H6).

A surface adds its own components with :func:`register_component` before the app starts; the
process's probes start with :func:`start_probes`.
"""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Iterator

from podcast_scraper.utils.reason_text import cap_reason

CONTRACT = "flotilla.health/1"
SYSTEM = "closelistening"

UP = "up"
DEGRADED = "degraded"
DOWN = "down"
UNKNOWN = "unknown"

#: Worst last: the top-level status is the worst among the components a capability needs.
_RANK = {UP: 0, DEGRADED: 1, UNKNOWN: 2, DOWN: 3}
_METRIC = {UP: 1.0, DEGRADED: 0.5, DOWN: 0.0}
_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")


@dataclass(frozen=True)
class Reading:
    """What one check found. ``detail`` is for this process's own readers (``/api/version``),
    never served in the contract body."""

    status: str
    reason: str | None = None
    latency_ms: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


class ComponentProbe:
    """One component, checked by ``check`` on a background thread."""

    def __init__(
        self,
        name: str,
        kind: str,
        check: Callable[[], Reading],
        *,
        interval_s: float = 10.0,
        timeout_s: float = 5.0,
        stale_s: float = 30.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not _NAME.fullmatch(name):
            raise ValueError(f"a component name is kebab-case: {name!r}")
        self.name = name
        self.kind = kind
        self._check = check
        self.interval_s = interval_s
        self._timeout_s = timeout_s
        self._stale_s = stale_s
        self._clock = clock
        self._lock = threading.Lock()
        self._status = UNKNOWN
        self._reason: str | None = "not checked yet"
        self._since = clock()
        self._latency_ms: int | None = None
        self._checked_at: float | None = None
        self._last_success_at: float | None = None
        self._last_reading: Reading | None = None
        self._failures = 0
        self._inflight: Future[Reading] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def last_reading(self) -> Reading | None:
        """The last check that finished, or ``None``."""
        with self._lock:
            return self._last_reading

    def probe_once(self) -> None:
        """Run one check and wait for it at most ``timeout_s``. While a check is still running
        none starts beside it: this call waits on that one, and fails if it does not finish."""
        with self._lock:
            future = self._inflight
            fresh = future is None or future.done()
            if fresh:
                future = self._inflight = Future()
                threading.Thread(
                    target=self._run, args=(future,), name=f"health-probe-{self.name}", daemon=True
                ).start()
        assert future is not None
        try:
            reading = future.result(timeout=self._timeout_s)
        except TimeoutError:
            waited = f"{self._timeout_s:g} s"
            self._failed(
                f"the check timed out after {waited}"
                if fresh
                else f"a check started earlier is still running after a further {waited}"
            )
            return
        except Exception as exc:  # noqa: BLE001 — a failed check is a reading, not a crash
            self._failed(cap_reason(f"{type(exc).__name__}: {exc}", 300))
            return
        self._succeeded(reading)

    def _run(self, future: Future[Reading]) -> None:
        try:
            future.set_result(self._check())
        except BaseException as exc:  # noqa: BLE001 — handed to the waiter
            future.set_exception(exc)

    def _set(self, status: str, reason: str | None) -> None:
        if status != self._status:
            self._since = self._clock()
        self._status, self._reason = status, reason

    def _succeeded(self, reading: Reading) -> None:
        now = self._clock()
        with self._lock:
            self._failures = 0
            self._set(reading.status, reading.reason)
            self._latency_ms = reading.latency_ms
            self._checked_at = self._last_success_at = now
            self._last_reading = reading

    def _failed(self, reason: str) -> None:
        now = self._clock()
        with self._lock:
            self._failures += 1
            self._checked_at = now
            self._latency_ms = None
            if self._failures >= 2:
                self._set(DOWN, reason)
            else:
                self._reason = reason

    def component(self) -> dict[str, Any]:
        """The component as the contract serves it."""
        now = self._clock()
        with self._lock:
            status, reason, since = self._status, self._reason, self._since
            last = self._last_success_at
            if last is not None and now - last > self._stale_s and status != DOWN:
                status, since = DOWN, last + self._stale_s
                reason = f"no check succeeded in {self._stale_s:g} s"
            return {
                "name": self.name,
                "kind": self.kind,
                "status": status,
                "since": _iso(since),
                "reason": reason,
                "latency_ms": self._latency_ms,
                "checked_at": _iso(self._checked_at),
            }

    def start(self) -> Callable[[], None]:
        """Check every ``interval_s`` on a daemon thread; returns the stop callback."""
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._loop, name=f"health-{self.name}", daemon=True
            )
            self._thread.start()
        return self._stop.set

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.probe_once()
            self._stop.wait(self.interval_s)


_lock = threading.Lock()
_components: dict[str, ComponentProbe] = {}
_capabilities: dict[str, list[str]] = {"api": [], "search": []}


def register_component(probe: ComponentProbe, needed_by: Iterable[str] = ("api",)) -> None:
    """Add (or replace, by name) a component and name the capabilities that need it."""
    with _lock:
        _components[probe.name] = probe
        for capability in needed_by:
            if not _NAME.fullmatch(capability):
                raise ValueError(f"a capability name is kebab-case: {capability!r}")
            needs = _capabilities.setdefault(capability, [])
            if probe.name not in needs:
                needs.append(probe.name)


def unregister_component(name: str) -> None:
    """Remove a component (an earlier app's, in a process that no longer has what it checks)."""
    with _lock:
        _components.pop(name, None)
        for needs in _capabilities.values():
            if name in needs:
                needs.remove(name)


def component(name: str) -> ComponentProbe | None:
    """The registered component of that name."""
    with _lock:
        return _components.get(name)


def start_probes() -> Callable[[], None]:
    """Start every registered component's probe; returns one stop callback for all of them."""
    with _lock:
        probes = list(_components.values())
    stops = [probe.start() for probe in probes]

    def stop() -> None:
        for each in stops:
            each()

    return stop


def _capability(needs: list[str], by_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
    blocked = [n for n in needs if by_name.get(n, {}).get("status") != UP]
    return {"ready": not blocked, "needs": list(needs), "blocked_by": blocked}


def health_body(version: str | None) -> dict[str, Any]:
    """The ``flotilla.health/1`` body from what the probes last read; no IO."""
    with _lock:
        probes = list(_components.values())
        capabilities = {name: list(needs) for name, needs in _capabilities.items()}
    components = [probe.component() for probe in probes]
    by_name = {c["name"]: c for c in components}
    needed = {n for needs in capabilities.values() for n in needs}
    statuses = [by_name[n]["status"] if n in by_name else UNKNOWN for n in needed]
    return {
        "contract": CONTRACT,
        # No capability needs a component (a process with no database): nothing is failing.
        "status": max(statuses, key=_RANK.__getitem__) if statuses else UP,
        "checked_at": _iso(time.time()),
        "version": version,
        "components": components,
        "capabilities": {
            name: _capability(needs, by_name) for name, needs in sorted(capabilities.items())
        },
    }


class _HealthCollector:
    """``health_component_up`` and ``health_capability_ready`` from :func:`health_body` (H9)."""

    def collect(self) -> Iterator[Any]:  # prometheus_client's duck-typed collector protocol
        from prometheus_client.core import GaugeMetricFamily

        up = GaugeMetricFamily(
            "health_component_up",
            "Health contract component: 1 up, 0.5 degraded, 0 down; absent when unknown.",
            labels=["system", "component"],
        )
        ready = GaugeMetricFamily(
            "health_capability_ready",
            "Health contract capability: 1 when every component it needs is up.",
            labels=["system", "capability"],
        )
        components, capabilities = metric_values()
        for name, value in components.items():
            up.add_metric([SYSTEM, name], value)
        for name, value in capabilities.items():
            ready.add_metric([SYSTEM, name], value)
        yield up
        yield ready


def metric_values() -> tuple[dict[str, float], dict[str, float]]:
    """The two gauges' values by component and by capability, from :func:`health_body`; an
    unknown component has no value (H9)."""
    body = health_body(None)
    components = {
        c["name"]: _METRIC[c["status"]] for c in body["components"] if c["status"] in _METRIC
    }
    capabilities = {n: 1.0 if c["ready"] else 0.0 for n, c in body["capabilities"].items()}
    return components, capabilities


_collector = _HealthCollector()


def install_metrics() -> bool:
    """Publish the two gauges on the process's ``/metrics``; once per process. Never raises."""
    try:
        from prometheus_client import REGISTRY
    except Exception:  # noqa: BLE001 — metrics extras absent
        return False
    try:
        REGISTRY.register(_collector)  # type: ignore[arg-type]
    except ValueError:
        pass  # already registered
    except Exception:  # noqa: BLE001 — telemetry never breaks the app
        return False
    return True


__all__ = [
    "CONTRACT",
    "ComponentProbe",
    "DEGRADED",
    "DOWN",
    "Reading",
    "SYSTEM",
    "UNKNOWN",
    "UP",
    "component",
    "health_body",
    "install_metrics",
    "metric_values",
    "register_component",
    "start_probes",
    "unregister_component",
]
