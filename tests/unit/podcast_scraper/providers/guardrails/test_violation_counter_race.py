"""Two threads recording the first guardrail violation keep the counter (#193c review).

The counter was created lazily on first use without a lock. Two threads that both saw it unset
both constructed it; the second construction raised a duplicate-timeseries ValueError, the except
set the module's counter to False, and every later violation in the process went uncounted.
"""

from __future__ import annotations

import threading
from typing import Any, List

import pytest

from podcast_scraper.providers.guardrails import _telemetry

pytestmark = pytest.mark.unit


def test_two_threads_racing_the_first_violation_keep_the_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prometheus_client

    made: List[Any] = []
    incs: List[str] = []
    both_in = threading.Barrier(2, timeout=0.5)

    class OneRegistration:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            try:
                both_in.wait()  # without a lock both threads get here before either registers
            except threading.BrokenBarrierError:
                pass
            if made:
                raise ValueError("Duplicated timeseries in CollectorRegistry")
            made.append(self)

        def labels(self, **labels: str) -> "OneRegistration":
            incs.append(labels["reason"])
            return self

        def inc(self) -> None:
            pass

    monkeypatch.setattr(prometheus_client, "Counter", OneRegistration)
    monkeypatch.setattr(_telemetry, "_COUNTER", None)
    threads = [
        threading.Thread(target=_telemetry._record, args=("vllm", reason))
        for reason in ("finish_reason_length", "empty")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert _telemetry._COUNTER is made[0]
    assert sorted(incs) == ["empty", "finish_reason_length"]
    _telemetry._record("vllm", "empty")
    assert len(incs) == 3
