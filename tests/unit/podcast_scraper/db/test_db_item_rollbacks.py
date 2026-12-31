"""corpus_0050: ``content_items.rolled_back`` and the rollback receipts, up and down on the test
database. The downgrade refuses while an item is rolled back, and otherwise puts back corpus_0027's
served rule; a rolled-back item is not served, whatever else is true of it."""

from __future__ import annotations

from itertools import product

import pytest
from alembic import command
from sqlalchemy import Boolean, column, create_engine, select, text, values
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db import migrate
from podcast_scraper.db.corpus_rows import SERVED, served_clause, served_from
from podcast_scraper.db.graph import served_unrolled
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

_BEFORE = "corpus_0049_job_missed"
_SOURCE = "podcast:rb-migration"
_ITEM = "rb-migration-1"


def _served_check(c: Connection) -> str:
    return str(
        c.execute(
            text(
                "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                "WHERE conrelid = 'corpus.content_items'::regclass "
                "AND conname = 'content_items_served_check'"
            )
        ).scalar_one()
    )


def _tables(c: Connection) -> set[str]:
    return set(
        c.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'corpus' AND table_name LIKE 'item_rollback%'"
            )
        ).scalars()
    )


def _has_column(c: Connection) -> bool:
    return bool(
        c.execute(
            text(
                "SELECT 1 FROM information_schema.columns WHERE table_schema = 'corpus' "
                "AND table_name = 'content_items' AND column_name = 'rolled_back'"
            )
        ).first()
    )


def _insert_item(c: Connection, *, rolled_back: bool, served: int) -> None:
    c.execute(
        text(
            "INSERT INTO corpus.sources (natural_id, content_type, title) "
            "VALUES (:s, 'podcast_episode', 'S')"
        ),
        {"s": _SOURCE},
    )
    c.execute(
        text(
            "INSERT INTO corpus.content_items (natural_id, slug, source_id, external_item_id, "
            "content_type, title, served, rolled_back) "
            "SELECT :i, :i, source_id, :i, 'podcast_episode', 'T', :served, :rb "
            "FROM corpus.sources WHERE natural_id = :s"
        ),
        {"i": _ITEM, "s": _SOURCE, "served": served, "rb": rolled_back},
    )


def _clean(c: Connection) -> None:
    c.execute(text("DELETE FROM corpus.content_items WHERE natural_id = :i"), {"i": _ITEM})
    c.execute(text("DELETE FROM corpus.sources WHERE natural_id = :s"), {"s": _SOURCE})


def test_the_downgrade_refuses_a_rolled_back_item_then_round_trips(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                assert _has_column(c) and _tables(c) == {"item_rollbacks", "item_rollback_items"}
                at_head = _served_check(c)
                assert "NOT rolled_back" in at_head
                _insert_item(c, rolled_back=True, served=0)
                c.commit()
                with pytest.raises(RuntimeError, match="1 content_items row"):
                    command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.rollback()
                assert _has_column(c) and _served_check(c) == at_head

                _clean(c)
                c.commit()
                command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.commit()
                assert not _has_column(c) and not _tables(c)
                assert "rolled_back" not in _served_check(c)

                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                assert _has_column(c) and _served_check(c) == at_head
            finally:
                c.rollback()
                _clean(c)
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()


@pytest.mark.parametrize("served", [1], ids=["served-while-rolled-back"])
def test_a_rolled_back_item_cannot_be_stored_served(url: str, served: int) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            with pytest.raises(IntegrityError, match="content_items_served_check"):
                _insert_item(c, rolled_back=True, served=served)
            c.rollback()
    finally:
        engine.dispose()


def test_an_item_is_taken_by_at_most_one_open_rollback_and_held_by_any_number(
    url: str,  # noqa: F811
) -> None:
    engine = create_engine(normalize_url(url))
    take = text(
        "INSERT INTO corpus.item_rollback_items (rollback_id, item_id, open, held, before, after) "
        "SELECT r.rollback_id, i.item_id, :open, :held, '{}', '{}' "
        "FROM corpus.item_rollbacks r, corpus.content_items i "
        "WHERE r.natural_id = :n AND i.natural_id = :i"
    )
    try:
        with engine.connect() as c:
            try:
                _insert_item(c, rolled_back=False, served=1)
                for n in (1, 2, 3, 4, 5):
                    c.execute(
                        text(
                            "INSERT INTO corpus.item_rollbacks "
                            "(natural_id, scope, target, actor_kind) "
                            "VALUES (:n, 'episode', :i, 'operator_key')"
                        ),
                        {"n": f"rollback:{n}", "i": _ITEM},
                    )
                c.execute(take, {"n": "rollback:1", "i": _ITEM, "open": False, "held": False})
                c.execute(take, {"n": "rollback:2", "i": _ITEM, "open": True, "held": False})
                # A later rollback's claim on the item the open one took is no second taking.
                c.execute(take, {"n": "rollback:4", "i": _ITEM, "open": True, "held": True})
                c.execute(take, {"n": "rollback:5", "i": _ITEM, "open": True, "held": True})
                with pytest.raises(IntegrityError, match="item_rollback_items_open_idx"):
                    c.execute(take, {"n": "rollback:3", "i": _ITEM, "open": True, "held": False})
            finally:
                c.rollback()
    finally:
        engine.dispose()


def test_a_rollback_is_undone_with_its_actor_or_not_at_all(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                c.execute(
                    text(
                        "INSERT INTO corpus.item_rollbacks "
                        "(natural_id, scope, target, actor_kind, undone_at) "
                        "VALUES ('rollback:x', 'episode', 'e', 'operator_key', now())"
                    )
                )
                pytest.fail("an undone rollback with no undoing actor was stored")
            except IntegrityError as exc:
                assert "item_rollbacks_undone_check" in str(exc)
            finally:
                c.rollback()
    finally:
        engine.dispose()


_FLAGS = ("unusable", "withheld", "text_kept", "rolled_back")


def test_the_sql_served_rules_equal_served_from_on_every_flag_combination(
    url: str,  # noqa: F811
) -> None:
    """``served_clause`` and ``graph.served_unrolled`` (the check's rolled-back-cleared rule) give
    what ``served_from`` gives, on all 16 flag combinations: the SQL forms cannot drift from it."""
    flags = values(*(column(f, Boolean) for f in _FLAGS), name="flags").data(
        list(product((False, True), repeat=len(_FLAGS)))
    )
    query = select(
        *(flags.c[f] for f in _FLAGS),
        served_clause({f: flags.c[f] for f in _FLAGS}),
        served_unrolled(flags),
    )
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            rows = c.execute(query).all()
    finally:
        engine.dispose()
    assert len(rows) == 16
    for *bits, clause, unrolled in rows:
        given = dict(zip(_FLAGS, bits))
        assert clause is (served_from(**given) == SERVED), given
        assert unrolled is (served_from(**{**given, "rolled_back": False}) == SERVED), given


def _combinations() -> list[dict[str, bool]]:
    return [dict(zip(_FLAGS, bits)) for bits in product((False, True), repeat=len(_FLAGS))]


def test_the_stored_check_and_the_corpus_check_are_the_rule_served_from_states(
    url: str,  # noqa: F811
) -> None:
    """The served rule is written in four places: ``SERVED_WHEN`` (``served_from`` and
    ``served_clause`` read it), corpus_0050's CHECK, and ``check-corpus``'s ``served_vs_flags``.
    On every flag combination, with ``served`` both 0 and 1, the CHECK as installed holds and
    the check finds no offender exactly when ``served`` is what ``served_from`` gives."""
    from podcast_scraper.db.corpus_checks import CHECKS

    served_vs_flags = next(c for c in CHECKS if c.name == "served_vs_flags")
    rows = [
        {**flags, "served": served, "id": f"rb-rule-{n}-{served}"}
        for n, flags in enumerate(_combinations())
        for served in (0, 1)
    ]
    want = {r["id"] for r in rows if r["served"] != served_from(**_without(r))}
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                check = _served_check(c)
                assert check.startswith("CHECK (") and check.endswith(")")
                held = c.execute(
                    text(
                        f"SELECT v.id FROM (VALUES {_values(rows)}) "
                        f"AS v(id, unusable, withheld, text_kept, rolled_back, served) "
                        f"WHERE NOT {check[len('CHECK '):]}"  # nosec B608: the installed CHECK
                    )
                ).scalars()
                assert set(held) == want
                # The check reads the stored rows, which the CHECK keeps from disagreeing: dropped
                # in this transaction, rolled back after.
                c.execute(
                    text(
                        "ALTER TABLE corpus.content_items "
                        "DROP CONSTRAINT content_items_served_check"
                    )
                )
                c.execute(
                    text(
                        "INSERT INTO corpus.sources (natural_id, content_type, title) "
                        "VALUES (:s, 'podcast_episode', 'S')"
                    ),
                    {"s": _SOURCE},
                )
                for r in rows:
                    c.execute(
                        text(
                            "INSERT INTO corpus.content_items (natural_id, slug, source_id, "
                            "external_item_id, content_type, title, unusable, withheld, "
                            "text_kept, rolled_back, served) "
                            "SELECT :id, :id, source_id, :id, 'podcast_episode', 'T', :unusable, "
                            ":withheld, :text_kept, :rolled_back, :served "
                            "FROM corpus.sources WHERE natural_id = :s"
                        ),
                        {**r, "s": _SOURCE},
                    )
                found = c.execute(text(served_vs_flags.sql)).scalars()
                assert {i for i in found if str(i).startswith("rb-rule-")} == want
            finally:
                c.rollback()
    finally:
        engine.dispose()


def _without(row: dict) -> dict[str, bool]:
    return {f: row[f] for f in _FLAGS}


def _values(rows: list[dict]) -> str:
    def b(v: bool) -> str:
        return "true" if v else "false"

    return ", ".join(
        f"('{r['id']}', {b(r['unusable'])}, {b(r['withheld'])}, {b(r['text_kept'])}, "
        f"{b(r['rolled_back'])}, {r['served']})"
        for r in rows
    )
