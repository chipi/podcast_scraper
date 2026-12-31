"""corpus_0051: the embeddings kind ``theme`` (a coarse theme's text vector, batch 5), up and down
on the test database. The check takes it and still refuses an unknown kind; the downgrade refuses
while a theme row exists; and the search index's sweep never deletes theme rows, as ``theme`` is
not one of its kinds."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from alembic import command
from sqlalchemy import create_engine, exc as sa_exc, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import migrate
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.search import two_tier_rows
from tests.unit.podcast_scraper.db.test_db_corpus import _embedding, conn, url  # noqa: F401

pytestmark = pytest.mark.unit

_BEFORE = "corpus_0050_item_rollbacks"
_MODEL = "theme-embeddings-test-model"


def _kind_check(c: Connection) -> str:
    return str(
        c.execute(
            text(
                "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                "WHERE conrelid = 'corpus.embeddings'::regclass "
                "AND conname = 'embeddings_kind_check'"
            )
        ).scalar_one()
    )


def _insert(c: Connection, kind: str, object_id: str, created_at: datetime | None = None) -> None:
    c.execute(
        text(
            "INSERT INTO corpus.embeddings (kind, object_id, model, text_hash, dims, vector, "
            "created_at) VALUES (:kind, :oid, :model, 'h', 3, ARRAY[0.1, 0.2, 0.3]::real[], "
            "COALESCE(CAST(:at AS timestamptz), now()))"
        ),
        {"kind": kind, "oid": object_id, "model": _MODEL, "at": created_at},
    )


def _delete(c: Connection) -> None:
    c.execute(text("DELETE FROM corpus.embeddings WHERE model = :m"), {"m": _MODEL})


def test_an_embedding_takes_the_theme_kind(conn: Connection) -> None:  # noqa: F811
    _embedding(conn, kind="theme", object_id="tc:ai")
    conn.rollback()


@pytest.mark.parametrize("kind", ["themes", "Theme", "coarse_theme"])
def test_the_check_still_refuses_an_unknown_kind(conn: Connection, kind: str) -> None:  # noqa: F811
    with pytest.raises(sa_exc.IntegrityError, match="embeddings_kind_check"):
        _embedding(conn, kind=kind, object_id="tc:ai")
    conn.rollback()


def test_the_downgrade_refuses_a_theme_row_then_round_trips(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                at_head = _kind_check(c)
                assert "'theme'" in at_head
                _insert(c, "theme", "tc:ai")
                c.commit()
                with pytest.raises(RuntimeError, match="1 embeddings row"):
                    command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.rollback()
                assert _kind_check(c) == at_head

                _delete(c)
                c.commit()
                command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.commit()
                down = _kind_check(c)
                assert "'theme'" not in down
                assert "'written_topic'" in down

                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                assert _kind_check(c) == at_head
            finally:
                c.rollback()
                _delete(c)
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()


def test_the_index_sweep_never_deletes_a_theme_row(url: str) -> None:  # noqa: F811
    assert "theme" not in two_tier_rows.BUILD_KINDS
    engine = create_engine(normalize_url(url))
    long_ago = datetime.now(timezone.utc) - timedelta(days=1)
    try:
        with engine.begin() as c:
            _insert(c, "theme", "tc:ai", long_ago)
            _insert(c, "transcript", "ep-1:0", long_ago)
        # Nothing is live: every row of the build's kinds stored before the build goes.
        assert two_tier_rows._sweep_vectors(engine, _MODEL, set(), datetime.now(timezone.utc)) == 1
        with engine.connect() as c:
            left = c.execute(
                text("SELECT kind FROM corpus.embeddings WHERE model = :m"), {"m": _MODEL}
            ).scalars()
            assert sorted(left) == ["theme"]
    finally:
        with engine.begin() as c:
            _delete(c)
        engine.dispose()
