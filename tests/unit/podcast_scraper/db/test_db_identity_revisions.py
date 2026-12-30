"""corpus_0045 (the evidence a build used), corpus_0046 (identifier claims, and the build that
wrote an identifier) and corpus_0047 (an operator's decisions), up and down on the test database.
Each downgrade refuses while the revision holds something the code before it could not account
for."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from alembic import command
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db import migrate
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

_BEFORE_0045 = "corpus_0044_job_skipped"
_BEFORE_0046 = "corpus_0045_identity_evidence"
_BEFORE_0047 = "corpus_0046_identifier_claims"
_DECISION = (
    "INSERT INTO corpus.identity_decisions (kind, ids, reviewer, reason) "
    "VALUES ('{kind}', ARRAY[{ids}], 'r', 'why')"
)
_BUILD = (
    "INSERT INTO corpus.identity_builds (build_id, rule_version, state) "
    "OVERRIDING SYSTEM VALUE VALUES (7001, 'test', 'retired')"
)
_ENTITY = (
    "INSERT INTO corpus.entities (entity_id, natural_id, type, label, normalized_label, "
    "canonical_id) OVERRIDING SYSTEM VALUE "
    "VALUES (7001, 'org:revision-test', 'org', 'r', 'r', 7001)"
)
_SOURCE = (
    "INSERT INTO corpus.sources (source_id, natural_id, content_type, title) "
    "OVERRIDING SYSTEM VALUE VALUES (7001, 'source:revision-test', 'podcast_episode', 't')"
)
_ITEM = (
    "INSERT INTO corpus.content_items (item_id, natural_id, slug, source_id, external_item_id, "
    "content_type, title) OVERRIDING SYSTEM VALUE VALUES (7001, 'item:revision-test', "
    "'revision-test', 7001, 'x', 'podcast_episode', 't')"
)
_CLEAN = (
    "DELETE FROM corpus.identity_decisions WHERE reviewer = 'r'",
    "DELETE FROM corpus.content_items WHERE item_id = 7001",
    "DELETE FROM corpus.sources WHERE source_id = 7001",
    "DELETE FROM corpus.entities WHERE entity_id = 7001",
    "DELETE FROM corpus.identity_builds WHERE build_id = 7001",
)


@pytest.fixture
def db(url: str) -> Iterator[Connection]:  # noqa: F811
    """A connection that may commit; the database is back at head, without these rows, after."""
    engine = create_engine(normalize_url(url))
    with engine.connect() as c:

        def clean() -> None:
            c.rollback()
            command.upgrade(migrate._config("corpus", c), "head")
            c.commit()
            for statement in _CLEAN:
                c.execute(text(statement))
            c.commit()

        clean()
        try:
            yield c
        finally:
            clean()
    engine.dispose()


def _run(c: Connection, *statements: str) -> None:
    for statement in statements:
        c.execute(text(statement))
    c.commit()


def _down(c: Connection, revision: str) -> None:
    command.downgrade(migrate._config("corpus", c), revision)
    c.commit()


def _refused(c: Connection, revision: str, match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        command.downgrade(migrate._config("corpus", c), revision)
    c.rollback()


def _tables(c: Connection) -> set[str]:
    return set(inspect(c).get_table_names(schema="corpus"))


def _columns(c: Connection, table: str) -> set[str]:
    return {col["name"] for col in inspect(c).get_columns(table, schema="corpus")}


def _count(c: Connection, table: str) -> int:
    return int(c.execute(text(f"SELECT count(*) FROM corpus.{table}")).scalar_one())  # nosec B608


def test_the_evidence_downgrade_refuses_stored_evidence(db: Connection) -> None:
    _run(
        db,
        _BUILD,
        "INSERT INTO corpus.identity_build_evidence (build_id, extension, document, sha256) "
        "VALUES (7001, 'probe', '{}', 'x')",
    )

    _refused(db, _BEFORE_0045, "identity_build_evidence holds 1 row")

    assert _count(db, "identity_build_evidence") == 1


def test_the_evidence_downgrade_drops_an_empty_table(db: Connection) -> None:
    _down(db, _BEFORE_0045)

    assert "identity_build_evidence" not in _tables(db)


def test_the_claims_downgrade_refuses_a_stored_claim(db: Connection) -> None:
    _run(
        db,
        _ENTITY,
        _SOURCE,
        _ITEM,
        "INSERT INTO corpus.entity_identifier_claims (entity_id, scheme, value, item_id) "
        "VALUES (7001, 'reg', '1', 7001)",
    )

    _refused(db, _BEFORE_0046, "entity_identifier_claims holds 1 row")

    assert _count(db, "entity_identifier_claims") == 1
    assert "build_id" in _columns(db, "entity_identifiers")


def test_the_claims_downgrade_drops_the_table_and_the_column(db: Connection) -> None:
    _run(
        db,
        _ENTITY,
        "INSERT INTO corpus.entity_identifiers (entity_id, scheme, value) "
        "VALUES (7001, 'reg', '1')",
    )

    _down(db, _BEFORE_0046)

    assert "entity_identifier_claims" not in _tables(db)
    assert "build_id" not in _columns(db, "entity_identifiers")
    assert _count(db, "entity_identifiers") == 1


def test_a_build_that_wrote_an_identifier_is_not_removed_and_keeps_the_column(
    db: Connection,
) -> None:
    _run(
        db,
        _BUILD,
        _ENTITY,
        "INSERT INTO corpus.entity_identifiers (entity_id, scheme, value, build_id) "
        "VALUES (7001, 'reg', '1', 7001)",
    )

    with pytest.raises(IntegrityError, match="entity_identifiers_build_id_fkey"):
        db.execute(text("DELETE FROM corpus.identity_builds WHERE build_id = 7001"))
    db.rollback()
    _refused(db, _BEFORE_0046, "1 entity_identifiers row")

    assert _count(db, "entity_identifiers") == 1


def test_the_claims_downgrade_takes_a_database_made_before_the_column(db: Connection) -> None:
    """corpus_0046 changed before it was released: a database that ran it then has no column."""
    _run(db, "ALTER TABLE corpus.entity_identifiers DROP COLUMN build_id")

    _down(db, _BEFORE_0046)

    assert "entity_identifier_claims" not in _tables(db)
    command.upgrade(migrate._config("corpus", db), "head")
    db.commit()
    assert "build_id" in _columns(db, "entity_identifiers")


_PAIR = "'org:a', 'org:b'"


def test_the_decisions_downgrade_refuses_a_withdrawn_decision_too(db: Connection) -> None:
    _run(
        db,
        _DECISION.format(kind="accept", ids=_PAIR),
        "UPDATE corpus.identity_decisions SET withdrawn_by = 'r', withdrawn_at = now(), "
        "withdrawn_reason = 'x'",
    )

    _refused(db, _BEFORE_0047, "identity_decisions holds 1 row")

    assert _count(db, "identity_decisions") == 1


def test_the_decisions_downgrade_drops_an_empty_table(db: Connection) -> None:
    _down(db, _BEFORE_0047)

    assert "identity_decisions" not in _tables(db)


@pytest.mark.parametrize(
    ("statement", "constraint"),
    [
        (_DECISION.format(kind="release", ids=_PAIR), "identity_decisions_kind_check"),
        (_DECISION.format(kind="accept", ids="'org:a'"), "identity_decisions_ids_check"),
        (
            _DECISION.format(kind="apart", ids="'org:a', 'org:b', 'org:c'"),
            "identity_decisions_ids_check",
        ),
        (
            "INSERT INTO corpus.identity_decisions (kind, ids, reviewer, reason) "
            "VALUES ('accept', ARRAY['org:a', 'org:b'], 'r', '')",
            "identity_decisions_stated_check",
        ),
        (
            "INSERT INTO corpus.identity_decisions (kind, ids, reviewer, reason, withdrawn_by) "
            "VALUES ('accept', ARRAY['org:a', 'org:b'], 'r', 'why', 'r')",
            "identity_decisions_withdrawn_check",
        ),
    ],
)
def test_the_table_takes_no_decision_that_cannot_be_read(
    db: Connection, statement: str, constraint: str
) -> None:
    with pytest.raises(IntegrityError, match=constraint):
        db.execute(text(statement))
    db.rollback()
