"""Corpus job leases (db.leases): modes, all-or-nothing, expiry, heartbeat, a race for one lease."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from datetime import timedelta

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

from podcast_scraper.db import leases
from podcast_scraper.db.leases import (
    acquire,
    CORPUS,
    EXCLUSIVE,
    heartbeat,
    kept_alive,
    LeaseLost,
    LeaseRefused,
    LeaseRequest,
    release,
    SHARED,
    source_resource,
)
from podcast_scraper.db.settings import normalize_url
from tests._database import worker_database_url

EXPIRED = timedelta(seconds=-1)


@pytest.fixture
def engine() -> Iterator[Engine]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    made = create_engine(normalize_url(url))
    yield made
    with made.begin() as conn:
        conn.execute(text("DELETE FROM corpus.job_leases"))
    made.dispose()


def _held(engine: Engine) -> set[tuple[str, str, str]]:
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT resource, mode, holder FROM corpus.job_leases")).all()
    return {(r.resource, r.mode, r.holder) for r in rows}


def _ingest(source: str = "podcast:a") -> list[LeaseRequest]:
    return [LeaseRequest(CORPUS, SHARED), LeaseRequest(source_resource(source), EXCLUSIVE)]


def test_shared_leases_share_and_an_exclusive_one_excludes_both_ways(engine: Engine) -> None:
    acquire(engine, [LeaseRequest(CORPUS, SHARED)], "enrich:1")
    acquire(engine, [LeaseRequest(CORPUS, SHARED)], "enrich:2")
    with pytest.raises(LeaseRefused, match="held by enrich:"):
        acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "upgrade:1")
    release(engine, "enrich:1")
    release(engine, "enrich:2")
    acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "upgrade:1")
    with pytest.raises(LeaseRefused, match=r"upgrade:1 \(exclusive\)"):
        acquire(engine, [LeaseRequest(CORPUS, SHARED)], "enrich:3")
    assert _held(engine) == {(CORPUS, EXCLUSIVE, "upgrade:1")}


def test_a_migration_is_refused_during_an_ingest(engine: Engine) -> None:
    acquire(engine, _ingest(), "ingest:7")
    with pytest.raises(LeaseRefused):
        acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "upgrade:1")
    assert {h for _, _, h in _held(engine)} == {"ingest:7"}


def test_two_ingests_of_one_source_serialise_and_of_two_sources_run_together(
    engine: Engine,
) -> None:
    acquire(engine, _ingest("podcast:a"), "ingest:1")
    with pytest.raises(LeaseRefused, match="source:podcast:a exclusive refused"):
        acquire(engine, _ingest("podcast:a"), "ingest:2")
    # All or nothing: the refused ingest did not keep its corpus lease either.
    assert {h for _, _, h in _held(engine)} == {"ingest:1"}
    acquire(engine, _ingest("podcast:b"), "ingest:2")
    assert len(_held(engine)) == 4


def test_an_expired_lease_is_free_and_its_heartbeat_is_refused(engine: Engine) -> None:
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "upgrade:old", ttl=EXPIRED)
    with pytest.raises(LeaseLost, match="0 of its 1"), engine.begin() as conn:
        heartbeat(conn, "upgrade:old", held)
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "upgrade:new")
    assert _held(engine) == {(CORPUS, EXCLUSIVE, "upgrade:new")}
    with engine.begin() as conn:
        heartbeat(conn, "upgrade:new", held)


def test_a_job_that_lost_one_of_its_leases_is_stopped(engine: Engine) -> None:
    acquire(engine, [LeaseRequest(CORPUS, SHARED)], "ingest:1", ttl=EXPIRED)
    held = acquire(engine, [LeaseRequest(source_resource("podcast:a"), EXCLUSIVE)], "ingest:1")
    assert held == 2
    # Another job takes the expired corpus lease exclusively.
    acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "upgrade:1")
    with pytest.raises(LeaseLost, match="1 of its 2"), engine.begin() as conn:
        heartbeat(conn, "ingest:1", held)


def test_a_heartbeat_in_a_long_transaction_extends_from_the_wall_clock(engine: Engine) -> None:
    """``now()`` is the transaction's start: an import transaction longer than the TTL committed
    an expiry already past, and its next keep-alive beat found 0 of 1 leases (rehearsal
    import-corpus, 2026-12-03)."""
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "import:1")
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_sleep(1)"))
        heartbeat(conn, "import:1", held, ttl=timedelta(milliseconds=500))
    with engine.connect() as conn:
        assert conn.execute(
            text("SELECT expires_at > clock_timestamp() FROM corpus.job_leases")
        ).scalar_one()


def test_a_holder_retaking_its_own_lease_refreshes_it(engine: Engine) -> None:
    acquire(engine, _ingest(), "ingest:1")
    acquire(engine, _ingest(), "ingest:1")
    assert len(_held(engine)) == 2


def test_a_bad_mode_is_refused(engine: Engine) -> None:
    with pytest.raises(ValueError, match="not shared or exclusive"):
        acquire(engine, [LeaseRequest(CORPUS, "both")], "x:1")


def test_two_takers_racing_for_one_exclusive_lease_get_one_winner(engine: Engine) -> None:
    for _ in range(20):
        start = threading.Barrier(2)
        won: list[str] = []
        refused: list[str] = []

        def take(holder: str) -> None:
            start.wait()
            try:
                acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], holder)
                won.append(holder)
            except LeaseRefused:
                refused.append(holder)

        threads = [threading.Thread(target=take, args=(f"upgrade:{n}",)) for n in (1, 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(won) == 1 and len(refused) == 1
        release(engine, won[0])


# kept_alive (#189's review, 2026-12-20). Beat margins are generous: a loaded CI runner can delay a
# 0.2 s beat by seconds, so each test waits on what it needs, never on a fixed beat count.


def _beat_threads(holder: str) -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == f"lease-heartbeat-{holder}"]


def _heartbeat_at(engine: Engine, holder: str) -> set:
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT heartbeat_at FROM corpus.job_leases WHERE holder = :h"), {"h": holder}
        ).all()
    return {r.heartbeat_at for r in rows}


def _until(cond, limit_s: float = 20.0) -> bool:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_kept_alive_joins_its_thread_on_exit_and_on_an_exception(engine: Engine) -> None:
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:join")
    with kept_alive(engine, "identity:join", held, every_s=0.2):
        assert _beat_threads("identity:join")
    assert not _beat_threads("identity:join")
    with pytest.raises(RuntimeError, match="body"):
        with kept_alive(engine, "identity:join", held, every_s=0.2):
            raise RuntimeError("body")
    assert not _beat_threads("identity:join")


def test_a_lease_the_thread_finds_lost_is_raised_at_exit(engine: Engine) -> None:
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:lost")
    with pytest.raises(LeaseLost, match="identity:lost"):
        with kept_alive(engine, "identity:lost", held, every_s=0.2):
            with engine.begin() as conn:
                conn.execute(
                    text("UPDATE corpus.job_leases SET expires_at = now() - interval '1 second'")
                )
            assert _until(lambda: not _beat_threads("identity:lost"))


def test_a_lease_the_thread_finds_lost_is_logged_when_found(
    engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """Batch 4 item 51: the thread ended on a LeaseLost with no log line, so a lost lease left no
    trace until the block's exit (or none, on prod, if the exit's raise was swallowed)."""
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:lostlog")
    with caplog.at_level(logging.ERROR, logger="podcast_scraper.db.leases"):
        with pytest.raises(LeaseLost):
            with kept_alive(engine, "identity:lostlog", held, every_s=0.2):
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            "UPDATE corpus.job_leases SET expires_at = now() - interval '1 second'"
                            " WHERE holder = 'identity:lostlog'"
                        )
                    )
                assert _until(lambda: not _beat_threads("identity:lostlog"))
                found = [r for r in caplog.records if "identity:lostlog" in r.getMessage()]
                assert found, "the lost lease was not logged when the thread found it"
    assert found[0].levelno == logging.ERROR and "lost" in found[0].getMessage()


def test_a_beat_slower_than_half_the_ttl_is_logged(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Batch 4 item 51: nothing recorded a slow beat; one past half the TTL leaves the lease that
    close to expiring, and on prod it left no trace (Common's 23d36365 CI failure: one stalled beat
    of 2.5 s expired a 5 s lease, with no log line)."""
    held = acquire(
        engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:slow", ttl=timedelta(seconds=2)
    )
    real = leases.heartbeat
    slowed: list[object] = []

    def slow(conn, holder, n, **kw):
        if not slowed:
            slowed.append(holder)
            time.sleep(1.2)
        return real(conn, holder, n, **kw)

    monkeypatch.setattr(leases, "heartbeat", slow)
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.db.leases"):
        with kept_alive(engine, "identity:slow", held, every_s=0.1, ttl=timedelta(seconds=2)):
            assert _until(lambda: "half" in caplog.text)
    slow_lines = [r for r in caplog.records if "identity:slow" in r.getMessage()]
    assert slow_lines and slow_lines[0].levelno == logging.WARNING
    assert release(engine, "identity:slow") == 1


def test_a_failed_beat_is_retried_and_the_lease_survives(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:retry")
    first = _heartbeat_at(engine, "identity:retry")
    real, calls = leases.heartbeat, []

    def flaky(conn, holder, n, **kw):
        calls.append(holder)
        if len(calls) == 1:
            raise RuntimeError("a transient beat failure")
        return real(conn, holder, n, **kw)

    monkeypatch.setattr(leases, "heartbeat", flaky)
    with kept_alive(engine, "identity:retry", held, every_s=0.2):
        assert _until(lambda: _heartbeat_at(engine, "identity:retry") != first)
    assert len(calls) >= 2


def _counting_beats(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The backend pid of every connection the beats engine opens, in order."""
    pids: list[int] = []
    real_create = leases.create_engine

    def counted(url, **kw):
        made = real_create(url, **kw)
        event.listen(made, "connect", lambda dbapi, _rec: pids.append(dbapi.info.backend_pid))
        return made

    monkeypatch.setattr(leases, "create_engine", counted)
    return pids


def test_the_beats_share_one_kept_connection(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch 4 item 51(b): a connect per beat is the step that stalled under load (Common's CI on
    23d36365, a 2.5 s beat); the beats keep one connection."""
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:kept")
    pids = _counting_beats(monkeypatch)
    seen: set = set()
    with kept_alive(engine, "identity:kept", held, every_s=0.05):
        assert _until(lambda: len(seen.__ior__(_heartbeat_at(engine, "identity:kept"))) >= 5)
    assert len(pids) == 1


def test_a_kept_connection_that_dies_is_replaced_in_the_same_beat(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:redial")
    pids = _counting_beats(monkeypatch)
    real, results = leases.heartbeat, []

    def recorded(conn, holder, n, **kw):
        try:
            results.append(real(conn, holder, n, **kw))
        except Exception:
            results.append("failed")
            raise
        return results[-1]

    monkeypatch.setattr(leases, "heartbeat", recorded)
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.db.leases"):
        with kept_alive(engine, "identity:redial", held, every_s=0.2):
            assert _until(lambda: len(pids) == 1 and len(results) >= 1)
            with engine.begin() as conn:
                conn.execute(text("SELECT pg_terminate_backend(:p)"), {"p": pids[0]})
            assert _until(lambda: len(pids) == 2 and len(results) >= 3)
    # The try on the killed connection fails; the same beat's try on the new one succeeds.
    assert len(pids) == 2
    assert results.count("failed") == 1
    assert results[results.index("failed") + 1] != "failed"
    assert "lease heartbeat of identity:redial failed" not in caplog.text


def test_the_beats_connection_gives_up_on_a_dead_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A blackholed connection must not hold a beat for ever: connect and statement time out."""
    seen: dict = {}
    real_create = leases.create_engine

    def capture(url, **kw):
        seen.update(kw.get("connect_args", {}))
        return real_create(url, **kw)

    monkeypatch.setattr(leases, "create_engine", capture)
    with kept_alive(create_engine("postgresql://u@127.0.0.1:1/x"), "identity:args", 0, every_s=60):
        pass
    assert seen.get("connect_timeout") == leases.BEAT_CONNECT_TIMEOUT_S
    assert f"statement_timeout={leases.BEAT_STATEMENT_TIMEOUT_MS}" in seen.get("options", "")
    assert "lock_timeout=5000" in seen.get("options", "")


def test_a_beat_that_blocks_does_not_hold_the_exit(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A beat stuck in libpq (a blackholed network) once held kept_alive's exit, and the release
    after it, for ever: the join is bounded and an ERROR says the thread is still alive."""
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:stuck")
    entered, unblock = threading.Event(), threading.Event()

    def stuck(conn, holder, n, **kw):
        entered.set()
        unblock.wait(60)

    monkeypatch.setattr(leases, "heartbeat", stuck)
    try:
        started = time.monotonic()
        with caplog.at_level(logging.ERROR, logger="podcast_scraper.db.leases"):
            with kept_alive(engine, "identity:stuck", held, every_s=0.05, join_s=1.0):
                assert entered.wait(20)
        assert time.monotonic() - started < 25
        assert "still alive" in caplog.text
        assert release(engine, "identity:stuck") == 1
    finally:
        unblock.set()


def test_a_blocked_beat_does_not_hold_the_exit_with_the_defaults(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hang itself, through kept_alive's defaults (no join_s), as the old code is called: the
    block runs in a helper thread, which must end within the join plus a margin."""
    held = acquire(engine, [LeaseRequest(CORPUS, EXCLUSIVE)], "identity:hang")
    entered, unblock, ended = threading.Event(), threading.Event(), threading.Event()

    def stuck(conn, holder, n, **kw):
        entered.set()
        unblock.wait(60)

    def block() -> None:
        with kept_alive(engine, "identity:hang", held, every_s=0.05):
            entered.wait(20)
        ended.set()

    monkeypatch.setattr(leases, "heartbeat", stuck)
    monkeypatch.setattr(leases, "BEAT_JOIN_S", 1.0, raising=False)
    helper = threading.Thread(target=block, daemon=True)
    try:
        helper.start()
        assert entered.wait(20)
        assert ended.wait(15), "kept_alive's exit is still waiting on a blocked beat"
    finally:
        unblock.set()
        helper.join(70)
