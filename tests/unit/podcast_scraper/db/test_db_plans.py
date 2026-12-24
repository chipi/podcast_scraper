"""0004_plans (RFC-142 §3): ``users.plan``, premium on every row that exists when it lands, and
the one-row ``plan_policy`` table."""

from __future__ import annotations

from typing import Iterator

import pytest
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import migrate
from podcast_scraper.db.settings import normalize_url
from tests._database import worker_database_url

_BEFORE = "0003_kernel_stores"


@pytest.fixture
def url() -> str:
    found = worker_database_url()
    assert found, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    return found


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _account(conn: Connection, user_id: str) -> None:
    conn.execute(
        text("INSERT INTO player.users (user_id, provider, subject) VALUES (:u, 'test', :u)"),
        {"u": user_id},
    )


def _plan(conn: Connection, user_id: str) -> str:
    return str(
        conn.execute(
            text("SELECT plan FROM player.users WHERE user_id = :u"), {"u": user_id}
        ).scalar_one()
    )


def _shape(conn: Connection) -> tuple[bool, bool]:
    """Whether ``users.plan`` and ``plan_policy`` exist in the player plane."""
    column = conn.execute(
        text(
            "SELECT count(*) FROM information_schema.columns WHERE table_schema = 'player' "
            "AND table_name = 'users' AND column_name = 'plan'"
        )
    ).scalar_one()
    table = conn.execute(text("SELECT to_regclass('player.plan_policy')")).scalar_one()
    return bool(column), table is not None


def test_a_plan_is_free_or_premium(conn: Connection) -> None:
    _account(conn, "u_plan")
    assert _plan(conn, "u_plan") == "premium"
    with pytest.raises(Exception, match="users_plan_check"):
        conn.execute(text("UPDATE player.users SET plan = 'gold' WHERE user_id = 'u_plan'"))


def test_the_policy_is_one_row_with_an_empty_free_set_and_premium_by_default(
    conn: Connection,
) -> None:
    conn.execute(text("INSERT INTO player.plan_policy DEFAULT VALUES"))
    row = conn.execute(
        text("SELECT id, free_features, default_plan, updated_at FROM player.plan_policy")
    ).one()
    assert (row.id, row.free_features, row.default_plan) == (1, [], "premium")
    assert row.updated_at is not None
    with pytest.raises(Exception, match="plan_policy_single_row"):
        conn.execute(text("INSERT INTO player.plan_policy (id) VALUES (2)"))


def test_the_default_plan_is_free_or_premium(conn: Connection) -> None:
    with pytest.raises(Exception, match="plan_policy_default_plan_check"):
        conn.execute(text("INSERT INTO player.plan_policy (default_plan) VALUES ('gold')"))


def test_the_accounts_that_exist_when_it_lands_are_premium_and_the_downgrade_drops_it(
    url: str,
) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                command.downgrade(migrate._config("player", c), _BEFORE)
                c.commit()
                assert _shape(c) == (False, False)
                _account(c, "u_old")
                c.commit()
                migrate.upgrade(url, "player")
                assert _shape(c) == (True, True)
                assert _plan(c, "u_old") == "premium"
                c.commit()
                command.downgrade(migrate._config("player", c), _BEFORE)
                c.commit()
                assert _shape(c) == (False, False)
                c.commit()
                migrate.upgrade(url, "player")
                assert _plan(c, "u_old") == "premium"
            finally:
                c.rollback()
                c.execute(text("DELETE FROM player.users WHERE user_id = 'u_old'"))
                c.commit()
                migrate.upgrade(url, "player")
    finally:
        engine.dispose()
