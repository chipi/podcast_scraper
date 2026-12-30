"""Host facts stored at publish time are what a read uses (database, 2026-12-08, fix (a)).

On podcast_test_rehearsal_final the background rebuild of the host facts ran
``shown_quote_speakers`` over the whole corpus for 1.1-3.3 s under corpus_ro's 5 s cap. The full
rows index build stores the facts in ``corpus_meta`` (:func:`scoped_graph.store_host_facts`),
stamped with the published identity build and the catalog token they were built from. A read with
that row uses it, however old, and builds nothing over rows; with no row a read builds them as it
did before."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Iterator, List

import pytest
from sqlalchemy import create_engine, delete, event, func, insert, select
from sqlalchemy.engine import Engine

from podcast_scraper import perf_cache
from podcast_scraper.db.schema import corpus_meta, identity_builds
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import scoped_graph
from podcast_scraper.server import catalog_cache
from podcast_scraper.upgrade.rows import bump_corpus_revision
from tests._database import worker_database_url
from tests.integration.search.test_scoped_graph_rows import rows  # noqa: F401

pytestmark = [pytest.mark.integration]


@pytest.fixture
def writer(rows: Path) -> Iterator[Engine]:  # noqa: F811
    url = worker_database_url()
    if url is None:
        pytest.skip("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    engine = create_engine(normalize_url(url))
    _forget(engine)
    yield engine
    _forget(engine)
    engine.dispose()


def _forget(engine: Engine) -> None:
    with engine.begin() as conn:
        keys = (scoped_graph.HOST_FACTS_KEY, scoped_graph.HOST_FACTS_ADMIN_KEY)
        conn.execute(delete(corpus_meta).where(corpus_meta.c.key.in_(keys)))
    perf_cache.clear(scoped_graph._FACTS_NS)


def _stored(engine: Engine) -> Any:
    with engine.connect() as conn:
        return conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == scoped_graph.HOST_FACTS_KEY)
        ).scalar_one_or_none()


def _read_counted(root: Path) -> tuple[scoped_graph.HostFacts, List[str]]:
    """A cold read of the host facts and every statement it executed on this thread. The inputs
    are built current first, so no stale-ok rebuild of them runs on another thread meanwhile (a
    store moved the revision: the gates run caught the topic spellings' rebuild)."""
    from tests._corpus_rows import corpus_rows_settled

    statements: List[str] = []
    reader = threading.get_ident()

    def count(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        if threading.get_ident() == reader:
            statements.append(statement)

    perf_cache.clear(scoped_graph._FACTS_NS)
    with corpus_rows_settled(), perf_cache.fresh():
        catalog_cache.catalog_token()
        scoped_graph._scope_inputs(root)
        catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    with corpus_rows_settled():
        event.listen(Engine, "before_cursor_execute", count)
        try:
            facts = scoped_graph.host_facts(root)
        finally:
            event.remove(Engine, "before_cursor_execute", count)
    return facts, statements


def _whole_corpus_reads(statements: List[str]) -> List[str]:
    """The statements of ``shown_quote_speakers`` (evidence through insight_support) and of the
    KG read (``item_nodes``)."""
    return [s for s in statements if "insight_support" in s or "item_nodes" in s]


def test_with_no_row_a_read_builds_the_facts_over_rows_as_before(
    rows: Path, writer: Engine  # noqa: F811
) -> None:
    facts, statements = _read_counted(rows)

    assert _whole_corpus_reads(statements)
    assert facts.roles


def test_the_stored_row_is_the_built_facts_stamped_with_the_build_and_token_they_read(
    rows: Path, writer: Engine  # noqa: F811
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    built, _ = _read_counted(rows)
    with corpus_rows_settled():
        token = catalog_cache._read_token()
        assert scoped_graph.store_host_facts(writer, rows)
    with writer.connect() as conn:
        published = conn.execute(
            select(func.max(identity_builds.c.build_id)).where(
                identity_builds.c.state == "published"
            )
        ).scalar_one_or_none()

    value = _stored(writer)
    assert value["identity_build"] == published
    assert value["catalog_token"] == token
    assert scoped_graph.host_facts_of_value(value) == built


def test_a_read_with_the_row_stored_issues_no_whole_corpus_statement(
    rows: Path, writer: Engine  # noqa: F811
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    built, _ = _read_counted(rows)
    with corpus_rows_settled():
        scoped_graph.store_host_facts(writer, rows)

    facts, statements = _read_counted(rows)

    assert _whole_corpus_reads(statements) == []
    assert [s for s in statements if "corpus_meta" in s] != []
    assert facts == built


def test_an_older_row_is_used_and_nothing_is_built(
    rows: Path, writer: Engine  # noqa: F811
) -> None:
    """The row a read finds is used whatever corpus it was built from: here one naming a person
    no build would, with the corpus revision moved since."""
    from tests._corpus_rows import corpus_rows_settled

    older = {
        "identity_build": None,
        "catalog_token": 0.0,
        "facts": {
            "roles": {"person:only-in-the-row": "host"},
            "demoted": [],
            "merges": {},
            "names": {},
            "notes": {},
        },
    }
    with corpus_rows_settled():
        with writer.begin() as conn:
            conn.execute(insert(corpus_meta).values(key=scoped_graph.HOST_FACTS_KEY, value=older))
            bump_corpus_revision(conn)

    facts, statements = _read_counted(rows)

    assert _whole_corpus_reads(statements) == []
    assert facts == scoped_graph.host_facts_of_value(older)
    assert dict(facts.roles) == {"person:only-in-the-row": "host"}


def test_a_store_of_unchanged_facts_moves_no_revision(
    rows: Path, writer: Engine  # noqa: F811
) -> None:
    from podcast_scraper.db.schema import corpus_revision
    from tests._corpus_rows import corpus_rows_settled

    def revision() -> int:
        with writer.connect() as conn:
            return int(conn.execute(select(corpus_revision.c.revision)).scalar_one())

    with corpus_rows_settled():
        assert scoped_graph.store_host_facts(writer, rows)
        after_first = revision()
        assert not scoped_graph.store_host_facts(writer, rows)
    assert revision() == after_first


def _admin_stored(engine: Engine) -> Any:
    with engine.connect() as conn:
        return conn.execute(
            select(corpus_meta.c.value).where(
                corpus_meta.c.key == scoped_graph.HOST_FACTS_ADMIN_KEY
            )
        ).scalar_one_or_none()


def test_a_host_who_speaks_only_in_a_show_in_review_is_in_the_admins_facts_alone(
    rows: Path, writer: Engine  # noqa: F811
) -> None:
    """Database's ruling (2026-12-13, Public's self-review of 2cada9292): the facts were built over
    public items alone, so a host only a show in review carries got none, and an admin's graph
    neither demoted nor merged for them. The admin's facts are now built over every served item and
    stored beside the public's, which stay as they were."""
    from sqlalchemy import text, update

    from podcast_scraper.db.schema import content_items, sources
    from tests._corpus_rows import corpus_rows_settled

    with corpus_rows_settled():
        scoped_graph.store_host_facts(writer, rows)
    everyone = scoped_graph.host_facts_of_value(_stored(writer))
    shows_of = """
        select distinct ci.source_id from corpus.item_entities ie
        join corpus.entities e on e.entity_id = ie.entity_id
        join corpus.content_items ci on ci.item_id = ie.item_id
        where e.natural_id = :h and ci.served = 1"""
    with writer.connect() as conn:
        single = {
            h: shows[0]
            for h in sorted(h for h, role in everyone.roles.items() if role == "host")
            if len(shows := conn.execute(text(shows_of), {"h": h}).scalars().all()) == 1
        }
    assert single, "a host carried by one show"
    host, show = next(iter(single.items()))
    with writer.connect() as conn:
        before = dict(conn.execute(select(sources.c.source_id, sources.c.audience)).all())

    def audience(value: str) -> None:
        with writer.begin() as conn:
            conn.execute(update(sources).where(sources.c.source_id == show).values(audience=value))
            conn.execute(
                update(content_items)
                .where(content_items.c.source_id == show)
                .values(audience=value)
            )
            bump_corpus_revision(conn)

    try:
        audience("review")
        with corpus_rows_settled():
            scoped_graph.store_host_facts(writer, rows)
        public = scoped_graph.host_facts_of_value(_stored(writer))
        admin = scoped_graph.host_facts_of_value(_admin_stored(writer))
        assert host not in public.roles
        assert admin.roles.get(host) == "host"
        perf_cache.clear(scoped_graph._FACTS_NS)
        with corpus_rows_settled():
            assert scoped_graph.host_facts(rows, viewer=Viewer.ADMIN) == admin
            assert scoped_graph.host_facts(rows) == public
    finally:
        audience(before[show])
        with writer.begin() as conn:
            conn.execute(
                delete(corpus_meta).where(corpus_meta.c.key == scoped_graph.HOST_FACTS_ADMIN_KEY)
            )


def test_who_speaks_is_read_as_the_viewer_the_facts_are_for(
    rows: Path, writer: Engine, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """dba12c21a: the admin's stored facts read the speakers an admin is shown, the public's and
    the fallback build (no stored row) the public's. With the graph layers on as an extension turns
    them on, so this holds where no extension is installed; the test above sees it only with one."""
    from podcast_scraper import read_hooks
    from podcast_scraper.db import intents
    from tests._corpus_rows import corpus_rows_settled

    seen: List[Viewer] = []
    real = intents.shown_quote_speakers

    def recorded(conn: Any, *, viewer: Viewer) -> Any:
        seen.append(viewer)
        return real(conn, viewer=viewer)

    monkeypatch.setattr(read_hooks, "has_graph_layers", lambda: True)
    monkeypatch.setattr(intents, "shown_quote_speakers", recorded)
    with corpus_rows_settled():
        scoped_graph.store_host_facts(writer, rows)
    assert seen == [Viewer.PUBLIC, Viewer.ADMIN]
    seen.clear()
    _forget(writer)
    scoped_graph._build_host_facts(rows, Viewer.ADMIN)
    assert seen == [Viewer.PUBLIC]
