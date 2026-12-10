"""An enrichment phase's publishes within the ``pipeline_rw`` pool
(docs/wip/ENRICHMENT-PUBLISH-POOL.md).

Every enricher of a phase publishes after its run, each on a worker thread of its own, and each
publish needs a ``pipeline_rw`` connection: on the nightly's 1 + 1 pool with a 10 s wait, Common's
corpus phase timed out (``QueuePool limit of size 1 overflow 1 reached``, CI on Common bf73cb3,
2026-12-09). The publishes queue in the executor instead (a semaphore of the pool's size), the
delta cursor is written on the publish's thread, and a publish takes its leases on the connection
it publishes on, so a wait for that connection never counts against their TTL."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import MagicMock

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Connection

from podcast_scraper.db import engines, enrichment_rows, leases, settings
from podcast_scraper.db.importers import corpus_enrichments
from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.enrichment import rows_inputs
from podcast_scraper.enrichment.executor import EnrichmentExecutor
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import _imported, _published_build
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _envelope

#: More enrichers than the nightly's pool has connections, publishing at once.
ENRICHERS = [f"note_{i}" for i in range(6)]


@pytest.fixture
def small_pool(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[Path]:
    """The nightly's ``pipeline_rw`` pool, 1 + 1, with a wait short enough that any wait for a
    connection fails; a corpus imported and served from rows."""
    monkeypatch.setenv(settings.ENV_CORPUS_RO_URL, url)
    monkeypatch.setenv(settings.ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv(settings.ENV_PIPELINE_POOL_SIZE, "1")
    monkeypatch.setenv(settings.ENV_PIPELINE_MAX_OVERFLOW, "1")
    monkeypatch.setenv(settings.ENV_POOL_TIMEOUT_S, "0.01")
    engines.reset_engines()
    enrichment_rows.OUTCOMES.clear()
    _corpus(tmp_path)
    _imported(url, tmp_path)
    assert corpus_served_from_rows()
    yield tmp_path
    engines.reset_engines()


def _executor(root: Path) -> EnrichmentExecutor:
    registry = MagicMock()
    registry.get.side_effect = lambda eid: MagicMock(manifest=MagicMock(writes=f"{eid}.json"))
    executor = EnrichmentExecutor(corpus_root=root, registry=registry, enricher_set=MagicMock())
    for eid in ENRICHERS:
        executor._payloads[eid] = {f"enrichments/{eid}.json": _envelope(eid, {"v": 1})}
    return executor


def _publish_all(executor: EnrichmentExecutor) -> None:
    async def phase() -> None:
        await asyncio.gather(*(executor._publish_rows(eid) for eid in ENRICHERS))

    asyncio.run(phase())


def _slow_publishes(monkeypatch: pytest.MonkeyPatch, seconds: float = 0.2) -> None:
    """Each publish transaction holds its connection ``seconds``: long enough that publishes
    started together overlap, as a corpus phase's do on a real corpus."""
    publish = corpus_enrichments.publish_enrichments

    def slow(db: Connection, *args: Any, **kwargs: Any) -> Any:
        time.sleep(seconds)
        return publish(db, *args, **kwargs)

    monkeypatch.setattr(corpus_enrichments, "publish_enrichments", slow)


class _Checkouts:
    """``pipeline_rw`` checkouts per thread, counted by the pool's checkout and checkin events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.held: Counter[int] = Counter()
        self.most_by_one_thread = 0
        self.most_at_once = 0

    def listen(self) -> None:
        pool = engines.pipeline_rw_engine().pool
        event.listen(pool, "checkout", self._out)
        event.listen(pool, "checkin", self._in)

    def _out(self, *_a: Any) -> None:
        with self._lock:
            me = threading.get_ident()
            self.held[me] += 1
            self.most_by_one_thread = max(self.most_by_one_thread, self.held[me])
            self.most_at_once = max(self.most_at_once, sum(self.held.values()))

    def _in(self, *_a: Any) -> None:
        with self._lock:
            # A connection checked in on another thread than it was checked out on is counted
            # off whichever thread holds one.
            me = threading.get_ident()
            holder = me if self.held[me] else next(t for t, n in self.held.items() if n)
            self.held[holder] -= 1


def test_a_phases_publishes_all_land_on_a_one_plus_one_pool_with_no_wait_for_a_connection(
    small_pool: Path, conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _slow_publishes(monkeypatch)
    checkouts = _Checkouts()
    checkouts.listen()
    _publish_all(_executor(small_pool))
    assert enrichment_rows.OUTCOMES["published"] == len(ENRICHERS), dict(enrichment_rows.OUTCOMES)
    assert all(_published_build(conn, eid) is not None for eid in ENRICHERS)
    assert checkouts.most_at_once <= 2


def test_a_publish_never_holds_two_pipeline_checkouts(
    small_pool: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two held at once by each of two publishes would starve a 1 + 1 pool sized for them."""
    _slow_publishes(monkeypatch, 0.05)
    checkouts = _Checkouts()
    checkouts.listen()
    _publish_all(_executor(small_pool))
    assert enrichment_rows.OUTCOMES["published"] == len(ENRICHERS), dict(enrichment_rows.OUTCOMES)
    assert checkouts.most_by_one_thread == 1


def test_the_publishes_run_at_most_as_many_at_once_as_the_pool_has_connections(
    small_pool: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = threading.Lock()
    running = [0]
    most = [0]

    def publish(root: Path, eid: str, **_kw: Any) -> str:
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return "published"

    monkeypatch.setattr(enrichment_rows, "publish_after_run", publish)
    _publish_all(_executor(small_pool))
    assert most[0] == 2


def test_the_delta_cursor_is_written_on_the_publishs_thread_not_the_loop(
    small_pool: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wait for a connection on the loop thread stalls every co-running enricher's awaits."""
    monkeypatch.setattr(enrichment_rows, "publish_after_run", lambda root, eid, **_kw: "published")
    written: list[tuple[str, int]] = []
    monkeypatch.setattr(
        rows_inputs, "put_meta", lambda key, value: written.append((key, threading.get_ident()))
    )
    executor = _executor(small_pool)
    for eid in ENRICHERS:
        executor._cursors[eid] = {"ep-1": "fp"}
    loop_thread: list[int] = []

    async def phase() -> None:
        loop_thread.append(threading.get_ident())
        await asyncio.gather(*(executor._publish_rows(eid) for eid in ENRICHERS))

    asyncio.run(phase())
    assert sorted(k for k, _ in written) == sorted(executor._cursor_key(eid) for eid in ENRICHERS)
    assert all(thread != loop_thread[0] for _, thread in written)


def test_a_publish_whose_connection_takes_longer_than_the_lease_ttl_still_lands(
    small_pool: Path, conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The leases are taken once the publish has its connection: a wait for it, here every
    checkout of the publishing thread made 1.5 s slow under a 1 s TTL, is not counted."""
    ttl = timedelta(seconds=1)
    for name in ("acquire", "acquire_on", "heartbeat"):
        real = getattr(leases, name, None)
        if real is not None:
            monkeypatch.setattr(
                leases, name, lambda *a, _real=real, **kw: _real(*a, **{**kw, "ttl": ttl})
            )
    me = threading.get_ident()

    def slow_checkout(*_a: Any) -> None:
        if threading.get_ident() == me:
            time.sleep(1.5)

    event.listen(engines.pipeline_rw_engine().pool, "checkout", slow_checkout)
    run = enrichment_rows.RunOutputs(
        writes="note_0.json",
        envelopes={"enrichments/note_0.json": _envelope("note_0", {"v": 1})},
    )
    assert enrichment_rows.publish_after_run(small_pool, "note_0", run=run) == "published"
    assert _published_build(conn, "note_0") is not None
