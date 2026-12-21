"""The enrichers' reads over rows build fifty items at a time (``rows_inputs._windowed``, batch 3
item 11): a walk in the served order builds each window once, a document is served once, a
window is its thread's own and goes stale, and a batch the statement timeout cancels is built an
item at a time."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from podcast_scraper.enrichment import rows_inputs

IDS = list(range(100, 230))


class _Build:
    def __init__(self, fail_over: int | None = None) -> None:
        self.calls: list[list[int]] = []
        self.fail_over = fail_over
        self.version = 0

    def __call__(self, conn: Any, keys: list[int]) -> dict[int, dict[str, Any]]:
        self.calls.append(list(keys))
        if self.fail_over is not None and len(keys) > self.fail_over:
            raise OperationalError("select", {}, Exception("canceling statement due to timeout"))
        return {k: {"item": k, "version": self.version} for k in keys if k % 7}


@pytest.fixture(autouse=True)
def _rows(monkeypatch: pytest.MonkeyPatch) -> None:
    order = rows_inputs._Order(0.0, {i: n for n, i in enumerate(IDS)}, IDS)
    monkeypatch.setattr(rows_inputs, "_served_order", lambda item_id: order)
    monkeypatch.setattr(rows_inputs, "_connection", lambda: nullcontext(None))
    for kind in ("gi", "kg", "t"):
        if hasattr(rows_inputs._walker, kind):
            delattr(rows_inputs._walker, kind)


def test_a_walk_in_the_served_order_builds_each_window_once() -> None:
    build = _Build()
    docs = [rows_inputs._windowed("t", i, build) for i in IDS]
    assert [len(c) for c in build.calls] == [50, 50, 30]
    assert docs == [({"item": i, "version": 0} if i % 7 else {}) for i in IDS]


def test_a_document_is_served_from_a_window_once() -> None:
    build = _Build()
    rows_inputs._windowed("t", IDS[0], build)
    rows_inputs._windowed("t", IDS[1], build)
    build.version = 1
    assert rows_inputs._windowed("t", IDS[1], build) == {"item": IDS[1], "version": 1}
    assert len(build.calls) == 2


def test_a_window_older_than_its_age_is_not_served(monkeypatch: pytest.MonkeyPatch) -> None:
    build = _Build()
    clock = [1000.0]
    monkeypatch.setattr(rows_inputs.time, "monotonic", lambda: clock[0])
    rows_inputs._windowed("t", IDS[0], build)
    clock[0] += rows_inputs.WINDOW_MAX_AGE_S
    build.version = 1
    assert rows_inputs._windowed("t", IDS[1], build) == {"item": IDS[1], "version": 1}
    assert len(build.calls) == 2


def test_each_thread_walks_its_own_window() -> None:
    build = _Build()
    rows_inputs._windowed("t", IDS[0], build)
    other: list[Any] = []
    t = threading.Thread(target=lambda: other.append(rows_inputs._windowed("t", IDS[60], build)))
    t.start()
    t.join()
    assert other == [{"item": IDS[60], "version": 0}]
    rows_inputs._windowed("t", IDS[1], build)
    assert [c[0] for c in build.calls] == [IDS[0], IDS[60]]


def test_a_batch_the_timeout_cancels_is_built_an_item_at_a_time() -> None:
    build = _Build(fail_over=1)
    assert rows_inputs._windowed("t", IDS[1], build) == {"item": IDS[1], "version": 0}
    assert build.calls == [IDS[1:51], [IDS[1]]]
    assert rows_inputs._windowed("t", IDS[2], build) == {"item": IDS[2], "version": 0}


def test_an_item_outside_the_served_order_is_built_alone() -> None:
    build = _Build()
    assert rows_inputs._windowed("t", 5, build) == {"item": 5, "version": 0}
    assert build.calls == [[5]]
