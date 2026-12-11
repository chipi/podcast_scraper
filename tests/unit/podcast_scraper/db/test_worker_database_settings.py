"""The per-process test database's server settings (tests/_database.py; batch 3 item 7).

Common's CI cancelled an `item_insights` statement at its 5 s limit on a fixture corpus, a
statement that runs in under 250 ms locally and about 40 ms on prod's data. In that second
autovacuum was truncating the same database's `content_items` and `entities`, and truncation is
the one autovacuum phase that takes ACCESS EXCLUSIVE. The tests empty every table after each
test, so the tables shrink and autovacuum truncates them. The cause is inferred, not proven: CI
logged no lock waits. So the test databases do not truncate, and log every lock wait longer than
`deadlock_timeout` (1 s), which the next occurrence will show.
"""

from __future__ import annotations

from sqlalchemy.engine import Connection

from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401


def _setting(conn: Connection, name: str) -> str:  # noqa: F811
    return str(conn.exec_driver_sql(f"SHOW {name}").scalar_one())


def test_autovacuum_never_truncates_a_test_database(conn: Connection) -> None:  # noqa: F811
    assert _setting(conn, "vacuum_truncate") == "off"


def test_a_lock_wait_past_deadlock_timeout_is_logged(conn: Connection) -> None:  # noqa: F811
    assert _setting(conn, "log_lock_waits") == "on"
    assert _setting(conn, "deadlock_timeout") == "1s"
