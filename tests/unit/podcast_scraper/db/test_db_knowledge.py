"""Datasets, releases and links on the test database (corpus_0048): what a new release does to what
is stored, and what may be read. Every test rolls its transaction back."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Optional

import pytest
from alembic import command
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError, IntegrityError

from podcast_scraper.db import intents, knowledge, knowledge_store as store, migrate
from podcast_scraper.db.schema import (
    corpus_revision,
    dataset_releases,
    dataset_show_changes,
    entities,
    entity_identifiers,
    link_releases,
    links,
    reference_things,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.knowledge_data import DatasetSpec, Link, Release, Thing
from podcast_scraper.knowledge_types import registry
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

SPEC = DatasetSpec(
    "test", "catalogue", "Catalogue", "https://x.test/c", "https://x.test", "L", "", "C"
)
OTHER = replace(SPEC, dataset_id="other", title="Other")
TYPES = registry()


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _thing(key: str, label: str = "", kind: str = "security.technique", **fields: Any) -> Thing:
    return Thing(key=key, scheme="test", kind=kind, label=label or key, **fields)


def _uses(a: str, b: str, **fields: Any) -> Link:
    return Link(key=f"{a}>{b}", type="security.uses", from_key=a, to_key=b, **fields)


A, B, C, D = (_thing(k) for k in ("a", "b", "c", "d"))


def _release(things: Any, uses: Any = (), day: int = 1) -> Release:
    when = datetime(2026, 1, day, tzinfo=timezone.utc)
    return Release(f"v{day}", when, tuple(things), tuple(uses))


def _load(
    conn: Connection,
    release: Release,
    raw: Optional[str] = None,
    spec: DatasetSpec = SPEC,
    **kw: Any,
) -> store.LoadReport:
    fetched = store.Fetched(
        (raw or repr(release)).encode(), spec.url, datetime(2026, 2, 1, tzinfo=timezone.utc)
    )
    return store.load_release(conn, spec, release, fetched, TYPES, **kw)


def _show(conn: Connection, value: str = "yes", spec: DatasetSpec = SPEC, **kw: Any) -> None:
    store.set_show(conn, spec.provider, spec.dataset_id, by="tester", show=value, **kw)


def _links_now(conn: Connection) -> set[str]:
    rows = conn.execute(
        select(link_releases.c.external_key).where(link_releases.c.until_ordinal.is_(None))
    )
    return set(rows.scalars())


def _count(conn: Connection, table: Any) -> int:
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


FIRST = _release([A, B, C, D], [_uses("a", "b"), _uses("a", "c"), _uses("a", "d"), _uses("b", "c")])


def test_the_same_file_twice_writes_nothing(conn: Connection) -> None:
    _load(conn, FIRST)
    before = [_count(conn, t) for t in (entities, links, link_releases, dataset_releases)]
    revision = conn.execute(select(corpus_revision.c.revision)).scalar_one()
    again = _load(conn, FIRST)
    assert again.unchanged and again.ordinal == 1
    assert [_count(conn, t) for t in (entities, links, link_releases, dataset_releases)] == before
    assert conn.execute(select(corpus_revision.c.revision)).scalar_one() == revision


def test_a_gone_link_is_closed_not_deleted(conn: Connection) -> None:
    _load(conn, FIRST)
    report = _load(conn, _release([A, B, C, D], [*FIRST.links[:3], _uses("d", "b")], day=2))
    assert report.links == {"held": 4, "added": 1, "changed": 0, "gone": 1}
    assert _links_now(conn) == {"a>b", "a>c", "a>d", "d>b"}
    gone = conn.execute(
        select(link_releases.c.first_ordinal, link_releases.c.until_ordinal).where(
            link_releases.c.external_key == "b>c"
        )
    ).one()
    assert tuple(gone) == (1, 2)


def test_a_changed_thing_keeps_what_was_said_before(conn: Connection) -> None:
    _load(conn, FIRST)
    renamed = replace(A, label="renamed", props={"description": "new"})
    report = _load(conn, _release([renamed, B, C, D], FIRST.links, day=2))
    assert report.things["changed"] == 1
    said = conn.execute(
        select(reference_things.c.label, reference_things.c.until_ordinal)
        .where(reference_things.c.external_key == "a")
        .order_by(reference_things.c.first_ordinal)
    ).all()
    assert [tuple(r) for r in said] == [("a", 2), ("renamed", None)]


def test_a_truncated_release_is_refused_unless_confirmed(conn: Connection) -> None:
    _load(conn, FIRST)
    short = _release([A, B], [_uses("a", "b")], day=2)
    with pytest.raises(store.ReleaseRefused, match="2 of 4 current things"):
        _load(conn, short)
    assert len(_links_now(conn)) == 4
    assert _load(conn, short, allow_loss=True).links["gone"] == 3


def test_an_older_release_is_refused_unless_asked_for(conn: Connection) -> None:
    _load(conn, _release(FIRST.things, FIRST.links, day=5))
    older = _release(FIRST.things, FIRST.links[:3], day=2)
    with pytest.raises(store.ReleaseRefused, match="older than the current one"):
        _load(conn, older)
    assert _load(conn, older, allow_older=True).ordinal == 2


@pytest.mark.parametrize(
    ("release", "says"),
    [
        (_release([_thing("a", kind="security.rumour")]), "no module declares the kind"),
        (_release([A, A]), "is in the release twice"),
        (_release([A], [_uses("a", "z")]), "a thing the release does not hold"),
        (_release([A, B], [replace(_uses("a", "b"), type="security.likes")]), "the link type"),
        (
            _release([A, B], [replace(_uses("a", "b"), type="security.weakness_in")]),
            "does not run from",
        ),
        (_release([_thing("a", props={"description": "x" * 20_000})]), "more than 16384"),
    ],
)
def test_a_release_is_whole_or_refused(conn: Connection, release: Release, says: str) -> None:
    before = _count(conn, entities)
    with pytest.raises(store.ReleaseRefused, match=says):
        _load(conn, release)
    assert _count(conn, entities) == before


def test_undo_restores_the_previous_release(conn: Connection) -> None:
    _load(conn, FIRST)
    _load(
        conn,
        _release([replace(A, label="renamed"), B, C, D], [_uses("d", "a")], 2),
        allow_loss=True,
    )
    assert store.undo_release(conn, SPEC.provider, SPEC.dataset_id) == 1
    assert _links_now(conn) == {k.key for k in FIRST.links}
    label = select(reference_things.c.label).where(
        reference_things.c.external_key == "a", reference_things.c.until_ordinal.is_(None)
    )
    assert conn.execute(label).scalar_one() == "a"
    with pytest.raises(store.ReleaseRefused, match="none before it"):
        store.undo_release(conn, SPEC.provider, SPEC.dataset_id)


def test_a_dataset_nobody_cleared_serves_nothing(conn: Connection) -> None:
    _load(conn, FIRST)
    assert knowledge.find(conn, "a b") == [] and knowledge.find(conn, "a") == []
    assert knowledge.neighbourhood(conn, A.natural_id) is None
    assert intents.entities_by_natural_ids(conn, [A.natural_id]) == []
    assert A.natural_id not in intents.shown_labels_by_type(conn, ["object"])
    _show(conn)
    assert [t["id"] for t in knowledge.find(conn, "a")] == [A.natural_id]
    _show(conn, "no")
    assert knowledge.neighbourhood(conn, A.natural_id) is None


def test_a_link_only_a_hidden_dataset_states_is_not_served(conn: Connection) -> None:
    _load(conn, FIRST)
    _load(conn, _release([A, B, C, D], [_uses("d", "a")]), spec=OTHER)
    _show(conn)
    found = knowledge.neighbourhood(conn, A.natural_id)
    assert found is not None and len(found["edges"]) == 3
    _show(conn, spec=OTHER)
    both = knowledge.neighbourhood(conn, A.natural_id)
    assert both is not None and len(both["edges"]) == 4
    assert [s["dataset"] for s in both["nodes"][0]["sources"]] == ["Catalogue", "Other"]


def test_a_condition_travels_with_the_source(conn: Connection) -> None:
    _load(conn, FIRST)
    _show(conn, "conditional", basis="name the publisher")
    found = knowledge.neighbourhood(conn, A.natural_id)
    assert found is not None
    assert found["edges"][0]["sources"][0]["condition"] == "name the publisher"


def test_every_change_of_show_is_logged_and_the_log_is_never_changed(conn: Connection) -> None:
    _load(conn, FIRST)
    _show(conn, "yes", basis="the terms, read")
    _show(conn, "no")
    rows = conn.execute(select(dataset_show_changes).order_by(dataset_show_changes.c.change_id))
    assert [(r.before["show"], r.after["show"], r.changed_by) for r in rows] == [
        ("to_verify", "yes", "tester"),
        ("yes", "no", "tester"),
    ]
    with pytest.raises(DBAPIError, match="is a log"), conn.begin_nested():
        conn.execute(text("UPDATE corpus.dataset_show_changes SET changed_by = 'x'"))
    with pytest.raises(store.ReleaseRefused, match="names who made it"):
        store.set_show(conn, SPEC.provider, SPEC.dataset_id, by=" ", show="yes")


def test_neighbours_are_capped_by_kind_and_the_rest_counted(conn: Connection) -> None:
    many = [_thing(f"t{n:02}") for n in range(5)]
    worm = _thing("worm", kind="security.malware")
    _load(conn, _release([A, worm, *many], [_uses("a", t.key) for t in (worm, *many)]))
    _show(conn)
    found = knowledge.neighbourhood(conn, A.natural_id, per_group=2)
    assert found is not None
    assert {n["label"] for n in found["nodes"]} == {"a", "worm", "t00", "t01"}
    assert found["left"] == [
        {"type": "security.uses", "way": "out", "kind": "security.technique", "count": 3}
    ]


def test_things_with_one_number_meet_across_datasets(conn: Connection) -> None:
    number = (("mitre-attack", "T9999"),)
    _load(conn, _release([replace(A, identifiers=number), B]))
    _load(conn, _release([_thing("x", identifiers=number)]), spec=OTHER)
    _show(conn)
    alone = knowledge.neighbourhood(conn, A.natural_id)
    assert alone is not None and alone["edges"] == []
    _show(conn, spec=OTHER)
    found = knowledge.neighbourhood(conn, A.natural_id)
    assert found is not None
    assert [(e["type"], e["to"]) for e in found["edges"]] == [("same_number", "object:test:x")]
    assert {t["id"] for t in knowledge.find(conn, "t9999")} == {A.natural_id, "object:test:x"}


def test_a_number_two_things_claim_goes_to_neither(conn: Connection) -> None:
    number = (("mitre-attack", "T9998"),)
    report = _load(conn, _release([replace(A, identifiers=number), replace(B, identifiers=number)]))
    assert report.skipped == {"public number two things claim": 1}
    _show(conn)
    assert knowledge.find(conn, "T9998") == []


def test_a_number_moves_to_the_thing_that_holds_it_now(conn: Connection) -> None:
    number = (("mitre-attack", "T9997"),)
    _load(conn, _release([replace(A, identifiers=number), B]))
    _load(conn, _release([replace(A, retired=True), replace(B, identifiers=number)], day=2))
    _show(conn)
    assert [t["id"] for t in knowledge.find(conn, "T9997")] == [B.natural_id]


def test_equal_names_stay_two_things(conn: Connection) -> None:
    _load(conn, _release([_thing("a", "Code signing"), _thing("b", "Code signing")]))
    _show(conn)
    assert len(knowledge.find(conn, "code signing")) == 2


def test_a_release_leaves_the_identity_builds_inputs_unchanged(conn: Connection) -> None:
    before = _count(conn, entity_identifiers)
    _load(conn, _release([replace(A, identifiers=(("mitre-attack", "T9996"),))]))
    assert _count(conn, entity_identifiers) == before


def test_a_search_word_is_text_not_a_pattern(conn: Connection) -> None:
    _load(conn, _release([_thing("a", "100% cover"), _thing("b", "100 covers")]))
    _show(conn)
    assert [t["label"] for t in knowledge.find(conn, "100%")] == ["100% cover"]


def test_the_database_refuses_a_link_to_itself_and_a_reference_without_a_release(
    conn: Connection,
) -> None:
    _load(conn, FIRST)
    with pytest.raises(IntegrityError, match="links_distinct_check"), conn.begin_nested():
        conn.execute(text("UPDATE corpus.links SET to_id = from_id"))
    with pytest.raises(IntegrityError, match="link_releases_first_fkey"), conn.begin_nested():
        conn.execute(text("UPDATE corpus.link_releases SET first_ordinal = 9"))


def test_the_downgrade_refuses_while_a_dataset_is_stored(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as c:
        config = migrate._config("corpus", c)
        try:
            c.execute(
                text(
                    "INSERT INTO corpus.datasets (provider, dataset_id, title) VALUES ('t','d','T')"
                )
            )
            c.commit()
            with pytest.raises(RuntimeError, match="datasets holds 1 row"):
                command.downgrade(config, "corpus_0047_identity_decisions")
            c.rollback()
            c.execute(text("DELETE FROM corpus.datasets WHERE provider = 't'"))
            c.commit()
            command.downgrade(config, "corpus_0047_identity_decisions")
            c.commit()
            assert c.execute(text("SELECT to_regclass('corpus.links')")).scalar() is None
        finally:
            c.rollback()
            command.upgrade(config, "head")
            c.execute(text("DELETE FROM corpus.datasets WHERE provider = 't'"))
            c.commit()
    engine.dispose()
