"""``bulk_rows``: a read of many rows in FETCHes of a cursor, so a client that reads its
result slowly (a GIL-starved API process) is not cancelled by the ``statement_timeout``.

S6 (``kg_item_nodes``) on the rehearsal clone, 2026-12-23: 115 ms on the server and 0.38 s into an
idle API process, but 103 s with 8 CPU-bound threads in that process, and cancelled at prod's 5 s
(the load gate's cold 500s and a skipped ``kg_index`` warm). Each FETCH is its own statement.
"""

from __future__ import annotations

import threading
from typing import Iterator

import pytest
from sqlalchemy import create_engine, exc as sa_exc, func, select

from podcast_scraper.db.engines import bulk_rows, read_connection
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

#: About 20 MB, more than the socket buffers hold (5 MB fitted: the server finished before the
#: client read a row): 80,000 rows of an int and 250 characters.
_ROWS = 80_000
_STATEMENT = select(
    func.generate_series(1, _ROWS).label("n"), func.repeat("x", 250).label("pad")
).order_by("n")


@pytest.fixture
def engine(url: str):  # noqa: F811
    engine = create_engine(normalize_url(url))
    yield engine
    engine.dispose()


def _burn(stop: threading.Event) -> None:
    while not stop.is_set():
        sum(i * i for i in range(10_000))


@pytest.fixture
def busy_threads() -> Iterator[None]:
    """Four CPU-bound threads in this process, holding the GIL against the read's client."""
    stop = threading.Event()
    threads = [threading.Thread(target=_burn, args=(stop,), daemon=True) for _ in range(4)]
    for t in threads:
        t.start()
    yield
    stop.set()
    for t in threads:
        t.join()


def test_the_rows_are_a_one_shot_reads(engine) -> None:
    with read_connection(engine) as conn:
        expected = [tuple(row) for row in conn.execute(_STATEMENT).all()]
        got = bulk_rows(conn, _STATEMENT, rows_per_fetch=500)
    assert len(expected) == _ROWS
    assert got == expected


def test_a_slow_client_is_cancelled_in_one_read_and_not_in_fetches(engine, busy_threads) -> None:
    with read_connection(engine) as conn:
        conn.exec_driver_sql("SET statement_timeout = '200ms'")
        with pytest.raises(sa_exc.OperationalError, match="statement timeout"):
            conn.execute(_STATEMENT).all()
    with read_connection(engine) as conn:
        conn.exec_driver_sql("SET statement_timeout = '200ms'")
        assert len(bulk_rows(conn, _STATEMENT, rows_per_fetch=200)) == _ROWS


def _fetches(engine, statement, monkeypatch: pytest.MonkeyPatch) -> tuple[list, list[int]]:
    """``bulk_rows`` of ``statement`` and the rows each of its FETCHes asked for."""
    import psycopg

    asked: list[int] = []
    real = psycopg.Cursor.execute

    def execute(self, query, *args, **kwargs):  # type: ignore[no-untyped-def]
        text = query.as_string(self.connection) if hasattr(query, "as_string") else str(query)
        if text.startswith("FETCH FORWARD"):
            asked.append(int(text.split()[2]))
        return real(self, query, *args, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", execute)
    with read_connection(engine) as conn:
        rows = bulk_rows(conn, statement)
    return rows, asked


def test_wide_rows_are_fetched_in_pages_of_a_bounded_size(engine, monkeypatch) -> None:
    """The load gate, lock b57b836: ``item_insights`` rows of about 3.4 KB made a first FETCH of
    5,000 rows about 17 MB, and a GIL-starved reader took it past the 5 s timeout. A first small
    FETCH sizes the rest to about ``BULK_FETCH_BYTES``; no FETCH asks for more."""
    from podcast_scraper.db.engines import BULK_FETCH_BYTES, BULK_FETCH_ROWS

    width = 20_000
    statement = select(
        func.generate_series(1, 2_000).label("n"), func.repeat("x", width).label("pad")
    ).order_by("n")
    rows, asked = _fetches(engine, statement, monkeypatch)
    assert len(rows) == 2_000
    assert max(asked) * width <= BULK_FETCH_BYTES * 1.1, asked
    assert max(asked) < BULK_FETCH_ROWS


def test_narrow_rows_still_fetch_bulk_fetch_rows(engine, monkeypatch) -> None:
    from podcast_scraper.db.engines import BULK_FETCH_ROWS

    rows, asked = _fetches(engine, _STATEMENT, monkeypatch)
    assert len(rows) == _ROWS
    assert asked[1] == BULK_FETCH_ROWS, asked
