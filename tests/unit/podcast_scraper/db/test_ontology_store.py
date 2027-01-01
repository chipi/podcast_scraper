"""The ontology in the database: what a load writes, keeps and refuses. Every test rolls back."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import Connection

from podcast_scraper import (
    content_types as ct,
    knowledge_mappings as km,
    knowledge_types as kt,
    ontology,
)
from podcast_scraper.db import engines, schema as t
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.knowledge_cli import parse_knowledge_argv, run_knowledge_cli
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.test_ontology import SHOP

pytestmark = pytest.mark.unit


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        # Another test's command may have filled it: every test here starts with none.
        connection.execute(delete(t.ontology_modules))
        connection.execute(delete(t.ontology_versions))
        connection.execute(delete(t.knowledge_mappings))
        connection.execute(delete(t.knowledge_mapping_versions))
        yield connection
        connection.rollback()
    engine.dispose()
    ontology.forget()


def _count(conn: Connection, table: Any) -> int:
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_an_empty_installation_is_filled_from_the_seed_once(conn: Connection) -> None:
    assert ontology.stored(conn) == []
    assert ontology.ensure(conn) == ["core", "platform", "event", "security"]
    assert ontology.ensure(conn) == []
    assert _count(conn, t.ontology_modules) == 4 and _count(conn, t.ontology_versions) == 4
    assert _count(conn, t.ontology_core_types) == 9
    assert _count(conn, t.ontology_core_relationships) == 16
    assert _count(conn, t.ontology_entity_types) == 21
    assert _count(conn, t.ontology_relationship_types) == 23
    assert _count(conn, t.ontology_questions) == 11
    by = conn.execute(select(t.ontology_modules.c.loaded_by).distinct()).scalars().all()
    assert by == ["the platform"]


def test_what_is_read_back_is_what_was_written(conn: Connection) -> None:
    """Every field of every type, and what follows from the core with it."""
    ontology.ensure(conn)
    assert ontology.stored(conn) == ontology.seed()
    found = kt.build(ontology.stored(conn))
    assert found == kt.build(ontology.seed()) == ontology.for_writing(conn)
    assert found.entity_types["security.weakness"].harmful
    assert found.relationship_types["security.weakness_in"].bears_on
    assert not found.relationship_types["connected_to"].core


def test_a_module_of_ones_own_is_loaded_beside_the_shipped_ones(conn: Connection) -> None:
    ontology.ensure(conn)
    shop = ontology.parse(SHOP, "shop.yaml")
    assert ontology.load(conn, shop, by="ada")
    assert not ontology.load(conn, shop, by="ada")
    found = kt.build(ontology.stored(conn))
    assert found.accepts("shop.sells", "company", "shop.gadget")
    assert found.version == "core/1 platform/1 event/1 security/1 shop/1"
    assert found.questions["shop"][0].question == "Who sells this gadget?"
    # The seed does not know it, and leaves it as it is.
    assert ontology.ensure(conn) == []
    assert "shop" in {m.name for m in ontology.stored(conn)}


def test_a_changed_module_carries_a_new_version_and_both_are_kept(conn: Connection) -> None:
    ontology.ensure(conn)
    ontology.load(conn, ontology.parse(SHOP), by="ada")
    changed = SHOP.replace("A thing a shop sells.", "A thing a shop sells or rents.")
    with pytest.raises(kt.TypeRegistryError, match="still says version 1"):
        ontology.load(conn, ontology.parse(changed), by="ada")
    assert ontology.load(
        conn, ontology.parse(changed.replace("version: '1'", "version: '2'")), by="bo"
    )
    found = kt.build(ontology.stored(conn))
    assert found.entity_types["shop.gadget"].definition == "A thing a shop sells or rents."
    assert found.modules["shop"] == "2" and _count(conn, t.ontology_entity_types) == 22
    kept = conn.execute(
        select(
            t.ontology_versions.c.version,
            t.ontology_versions.c.loaded_by,
            t.ontology_versions.c.document,
        )
        .where(t.ontology_versions.c.module == "shop")
        .order_by(t.ontology_versions.c.version)
    ).all()
    assert [(v, by) for v, by, _doc in kept] == [("1", "ada"), ("2", "bo")]
    assert kept[0][2]["entity_types"][0]["definition"] == "A thing a shop sells."


def test_a_module_that_does_not_hold_together_changes_nothing(conn: Connection) -> None:
    ontology.ensure(conn)
    odd = ontology.parse(SHOP.replace("  core: offering\n", "  core: gadgetry\n"))
    with pytest.raises(kt.TypeRegistryError, match="names no core type"):
        ontology.load(conn, odd, by="ada")
    assert "shop" not in {m.name for m in ontology.stored(conn)}
    # A module alone, before the core it stands on, does not hold together either.
    conn.rollback()
    with pytest.raises(kt.TypeRegistryError, match="names no core type"):
        ontology.load(conn, ontology.parse(SHOP), by="ada")


def test_a_later_version_in_the_database_is_the_installations_and_is_left(conn: Connection) -> None:
    ontology.ensure(conn)
    event = next(m for m in ontology.seed() if m.name == "event")
    mine = replace(event, version="1.10", title="Events, ours", sha256="ours")
    assert ontology.load(conn, mine, by="ada")
    assert ontology.ensure(conn) == []
    assert {m.name: m.version for m in ontology.stored(conn)}["event"] == "1.10"
    assert ontology._number("1.10") > ontology._number(event.version) > ontology._number("0.9")


def test_a_type_that_a_dataset_states_something_of_cannot_be_taken_away(conn: Connection) -> None:
    from tests.unit.podcast_scraper.db import test_db_knowledge as stored_things

    ontology.ensure(conn)
    release = stored_things._release([stored_things._thing("t1", entity_type="event.shortage")])
    stored_things._load(conn, release)
    text = "module: event\nversion: '2'\ntitle: Nothing happens\n"
    with pytest.raises(kt.TypeRegistryError, match=r"stored entities are of: event.shortage \(1\)"):
        ontology.load(conn, ontology.parse(text), by="ada")
    assert {m.name: m.version for m in ontology.stored(conn)}["event"] == "1"


def test_a_module_is_taken_out_under_the_same_checks_and_its_versions_stay(
    conn: Connection,
) -> None:
    from tests.unit.podcast_scraper.db import test_db_knowledge as stored_things

    ontology.ensure(conn)
    ontology.load(conn, ontology.parse(SHOP), by="ada")
    assert ontology.remove(conn, "shop") and not ontology.remove(conn, "shop")
    assert "shop.gadget" not in kt.build(ontology.stored(conn)).entity_types
    assert _count(conn, t.ontology_entity_types) == 21 and _count(conn, t.ontology_questions) == 11
    kept = select(func.count()).select_from(t.ontology_versions)
    assert conn.execute(kept.where(t.ontology_versions.c.module == "shop")).scalar_one() == 1
    # The others stand on the core, and a dataset's statements on their types.
    with pytest.raises(kt.TypeRegistryError, match="names no core type"):
        ontology.remove(conn, "core")
    release = stored_things._release([stored_things._thing("t1", entity_type="event.shortage")])
    stored_things._load(conn, release)
    with pytest.raises(kt.TypeRegistryError, match="stored entities are of: event.shortage"):
        ontology.remove(conn, "event")
    assert len(ontology.stored(conn)) == 4


class _Engine:
    """An engine that gives the test's own connection, so that what is read is what the test
    wrote in its transaction."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn

    def connect(self) -> Any:
        return self

    def execution_options(self, **_: Any) -> Any:
        return self

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    @contextmanager
    def begin(self) -> Iterator[None]:
        yield

    def execute(self, *args: Any, **kw: Any) -> Any:
        return self.conn.execute(*args, **kw)


def test_the_platform_reads_the_ontology_from_the_database(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    ontology.forget()
    # None loaded yet: what it would be filled from.
    assert ontology._from_database() is None
    assert "shop.gadget" not in kt.registry().entity_types
    ontology.ensure(conn)
    ontology.load(conn, ontology.parse(SHOP), by="ada")
    assert "shop.gadget" in kt.registry().entity_types
    assert kt.competency_questions()["shop"][0].number == 1


MEMOS = """
module: memos
version: '1'
title: Memos
source_kinds:
- {name: memo, label: Memo desk, definition: A desk that writes memos.}
"""
MEMO_FEED = ct.Transport(name="memo_feed", list_items=lambda source, cursor: ([], cursor))
MEMO = ct.ContentType(
    name="memo",
    id_scheme="item",
    stage_profile=ct.StageProfile(name="memo"),
    default_transport="memo_feed",
    source_kind="memo",
)
MEMO_DESK = Extension(name="memos", content_types=lambda: [MEMO], transports=lambda: [MEMO_FEED])


def test_a_kind_of_source_is_stored_with_the_ontology_and_checked_against_installed_files(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A kind is data: a module declares it, and the database holds it with the rest of the
    ontology. A content type is code that an installed module brings, so its kind is checked
    against what the installed modules' files declare: the module that brings the type brings
    the kind, and what the database holds, or lacks, does not decide whether a type is read."""
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    ontology.ensure(conn)
    assert ontology.load(conn, ontology.parse(MEMOS, "memos.yaml"), by="ada")
    ontology.forget()
    assert kt.registry().source_kinds["memo"].label == "Memo desk"
    with use_extensions([MEMO_DESK]):
        # The extension brings the type and not its kind: a person's load does not stand in.
        with pytest.raises(ct.RegistryError, match="nobody declares the kind of source 'memo'"):
            ct.registry()
    declared = tmp_path / "memos.yaml"
    declared.write_text(MEMOS, "utf-8")
    whole = Extension(
        name="memos",
        content_types=lambda: [MEMO],
        transports=lambda: [MEMO_FEED],
        ontology=(declared,),
    )
    with use_extensions([whole]):
        assert "memo" in ct.registry()[0] and "memo" in ct.source_kinds()
        # The database's copy loses the kind: the installed type is read all the same.
        dropped = MEMOS.replace("version: '1'", "version: '2'").split("source_kinds:")[0]
        assert ontology.load(conn, ontology.parse(dropped, "memos.yaml"), by="ada")
        ontology.forget()
        assert "memo" not in kt.registry().source_kinds and "memo" in ct.registry()[0]
    ontology.forget()


def test_registering_content_types_never_asks_the_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process must read a podcast and answer a health check while the database is slow or
    down: the types it has are those of the code that is installed."""
    asked: list[str] = []

    def down() -> Any:
        asked.append("asked")
        raise RuntimeError("connection refused")

    monkeypatch.setattr(engines, "corpus_ro_engine", down)
    monkeypatch.setattr(engines, "pipeline_rw_engine", down)
    ontology.forget()
    types, _ = ct.registry()
    assert {"podcast_episode", "news_article", "threat_analysis"} <= set(types)
    assert ct.source_kinds() == {"podcast", "news", "analysis", "test"}
    assert asked == []
    ontology.forget()


def test_an_installed_module_the_database_does_not_hold_is_read_from_its_file(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module is installed before its part of the ontology is filled: the content type it
    brings is read all the same, its kind from the module's own file."""
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    # Filled by a build that had no module installed: the core and the platform's own types.
    with use_extensions([]):
        assert ontology.ensure(conn) == ["core", "platform"]
    ontology.forget()
    assert "analysis" not in kt.registry().source_kinds
    assert "threat_analysis" in ct.registry()[0] and "analysis" in ct.source_kinds()


def test_an_older_part_in_the_database_does_not_stop_a_type_this_build_brings(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The database was filled by an earlier build, whose security module declared no kind of
    source, or holds a person's copy without it. Installed code stands: the type is read, and a
    fill of the others is not refused over it."""
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    ontology.ensure(conn)
    security = next(m for m in ontology.stored(conn) if m.name == "security")
    older = replace(security, version="1.1", source_kinds=(), sha256="older")
    assert ontology.load(conn, older, by="ada")
    ontology.forget()
    assert "analysis" not in kt.registry().source_kinds
    assert "threat_analysis" in ct.registry()[0] and "analysis" in ct.source_kinds()
    # The copy is a person's and stays; a fill of the rest goes through.
    assert ontology.ensure(conn) == []
    assert ontology.load(conn, ontology.parse(SHOP), by="ada")


def test_a_broken_module_file_is_left_out_of_what_is_read_and_not_asked_for_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With no database to ask, the ontology is what the files give. One module's broken file
    is left out and said aloud; the core, the platform's types and the other modules are read,
    and the files are read once, not with every question."""
    bad = tmp_path / "memos.yaml"
    bad.write_text("module: memos\nversion: '1'\nbogus: 1\n", "utf-8")
    good = tmp_path / "shop.yaml"
    good.write_text(SHOP, "utf-8")
    broken = Extension(name="memos", ontology=(bad,))
    whole = Extension(name="shop", ontology=(good,))
    reads: list[str] = []
    real = ontology.read
    monkeypatch.setattr(ontology, "read", lambda path: reads.append(path.name) or real(path))
    ontology.forget()
    with use_extensions([broken, whole]), caplog.at_level(logging.ERROR):
        found = kt.registry()
        assert "shop.gadget" in found.entity_types and "product" in found.entity_types
        assert set(found.modules) == {"core", "platform", "shop"}
        assert "memos's ontology file is left out" in (ontology.fault() or "")
        assert "memos's ontology file is left out" in caplog.text
        before = len(reads)
        assert kt.registry() is found and len(reads) == before
        # A fill is not so forgiving: it takes every file or none.
        with pytest.raises(kt.TypeRegistryError, match="unknown bogus"):
            ontology.seed()
    ontology.forget()


def test_a_module_whose_file_cannot_be_read_does_not_stop_the_other_types(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One module's fault is its own: its type is left out and said aloud, and a podcast is still
    read. A kind that is simply not declared, with every file read, is refused as before."""
    bad = tmp_path / "memos.yaml"
    bad.write_text("module: memos\nversion: '1'\nbogus: 1\n", "utf-8")
    broken = Extension(
        name="memos", content_types=lambda: [MEMO], transports=lambda: [MEMO_FEED], ontology=(bad,)
    )
    ontology.forget()
    with use_extensions([broken]), caplog.at_level(logging.ERROR):
        types, _ = ct.registry()
    ontology.forget()
    assert "memo" not in types and {"podcast_episode", "news_article"} <= set(types)
    assert "content type 'memo' is left out" in caplog.text and "unknown bogus" in caplog.text
    # Another module's broken file is no reason to let an undeclared kind pass.
    other = Extension(name="other", ontology=(bad,))
    ontology.forget()
    with use_extensions([MEMO_DESK, other]):
        with pytest.raises(ct.RegistryError, match="nobody declares the kind of source 'memo'"):
            ct.registry()
    ontology.forget()


def test_a_fill_brings_an_earlier_version_up_to_the_shipped_one(conn: Connection) -> None:
    """The path of every later build: the database holds version 0 of a module, the seed 1."""
    shipped = ontology.seed()
    event = next(m for m in shipped if m.name == "event")
    old = replace(event, version="0", sha256="old", entity_types=event.entity_types[:2])
    older = [m for m in shipped if m.name in ("core", "platform")]
    # As an earlier build left it: written as it was, by the platform.
    for module in (*older, replace(old, relationship_types=())):
        ontology._write(conn, module, "the platform")
    assert {m.name: m.version for m in ontology.stored(conn)}["event"] == "0"
    assert ontology.ensure(conn) == ["event", "security"]
    held = {m.name: m for m in ontology.stored(conn)}
    assert held["event"] == event and len(held["event"].entity_types) == 3
    by = dict(conn.execute(select(t.ontology_modules.c.name, t.ontology_modules.c.loaded_by)).all())
    assert (by["core"], by["event"]) == ("the platform", "the platform")
    kept = conn.execute(
        select(t.ontology_versions.c.version).where(t.ontology_versions.c.module == "event")
    )
    assert sorted(kept.scalars()) == ["0", "1"]


def test_a_fill_that_only_holds_together_as_a_whole_goes_in_as_a_whole(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build ships two modules: one declares a core relationship, the other a type that extends
    it. The next build drops both. Module by module the first would be refused, since the old
    second module still needs it; a fill puts them in together."""
    shipped = ontology.seed()
    base = ontology.parse(
        "module: trade\nversion: 1\ncore_relationships:\n"
        "- {name: sells_to, from_types: [agent], to_types: [agent]}\n"
    )
    shop = ontology.parse(
        SHOP.replace("core: provides", "core: sells_to").replace(
            "to_types: [shop.gadget]", "to_types: [company]"
        )
    )
    monkeypatch.setattr(ontology, "seed", lambda: [*shipped, base, shop])
    assert ontology.ensure(conn)[-2:] == ["trade", "shop"]
    assert "sells_to" in kt.build(ontology.stored(conn)).core_relationships
    base2 = replace(base, version="2", sha256="trade2", core_relationships=())
    shop2 = replace(shop, version="2", sha256="shop2", relationship_types=())
    with pytest.raises(kt.TypeRegistryError, match="unknown core 'sells_to'"):
        ontology.load(conn, base2, by="ada")
    monkeypatch.setattr(ontology, "seed", lambda: [*shipped, base2, shop2])
    assert ontology.ensure(conn) == ["trade", "shop"]
    found = kt.build(ontology.stored(conn))
    assert (
        "sells_to" not in found.core_relationships and "shop.sells" not in found.relationship_types
    )
    assert found.version == "core/1 platform/1 event/1 security/1 shop/2"


def test_what_a_person_loaded_is_theirs_and_a_later_build_never_stops_the_fill(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person loads version 2 of a module. A later build ships its own version 2, with another
    text, and then a version 3. Neither replaces the person's, and neither is refused: a fill
    that tried to settle two texts of one number would stop every write."""
    ontology.ensure(conn)
    shipped = ontology.seed()
    report = next(m for m in shipped if m.name == "event")
    mine = replace(report, version="2", title="Reports, ours", sha256="mine")
    assert ontology.load(conn, mine, by="ada")
    for version in ("2", "3"):
        theirs = replace(report, version=version, title="Reports, rewritten", sha256=f"b{version}")
        rest = [m for m in shipped if m.name != "event"]
        monkeypatch.setattr(ontology, "seed", lambda theirs=theirs, rest=rest: [*rest, theirs])
        assert ontology.ensure(conn) == [] and ontology.kept(conn) == ["event"]
        assert ontology.by_name(ontology.stored(conn), "event").title == "Reports, ours"
    # The person gives it back: the build's takes its place, and follows later builds again.
    assert ontology.reset(conn, "event") and not ontology.reset(conn, "event")
    assert ontology.by_name(ontology.stored(conn), "event").title == "Reports, rewritten"
    assert ontology.owners(conn)["event"] == "the platform" and ontology.kept(conn) == []
    with pytest.raises(kt.TypeRegistryError, match="ships no module 'shop'"):
        ontology.reset(conn, "shop")
    # The person's version 2 is history now. A build that later ships its own version 2 is not
    # refused for the number, and a person still picks a number of their own.
    second = replace(report, version="2", title="Reports, the build's second", sha256="build2")
    rest = [m for m in shipped if m.name != "event"]
    monkeypatch.setattr(ontology, "seed", lambda: [*rest, second])
    assert ontology.ensure(conn) == ["event"]
    assert ontology.by_name(ontology.stored(conn), "event").title == "Reports, the build's second"
    again = replace(report, version="2", title="Reports, ours again", sha256="again")
    with pytest.raises(kt.TypeRegistryError, match="still says version 2"):
        ontology.load(conn, again, by="ada")


def test_a_relationship_type_that_a_dataset_states_today_cannot_be_taken_away(
    conn: Connection,
) -> None:
    from tests.unit.podcast_scraper.db import test_db_knowledge as stored_things

    ontology.ensure(conn)
    things = [stored_things._thing("g", entity_type="security.group"), stored_things._thing("t")]
    stored_things._load(conn, stored_things._release(things, [stored_things._uses("g", "t")]))
    security = next(m for m in ontology.seed() if m.name == "security")
    without = replace(
        security,
        version="2",
        sha256="without",
        relationship_types=tuple(
            r for r in security.relationship_types if r.name != "security.uses"
        ),
        questions=(),
    )
    with pytest.raises(
        kt.TypeRegistryError, match=r"stored relationships are of: security.uses \(1\)"
    ):
        ontology.load(conn, without, by="ada")
    # Once no dataset states it any more it is history. Two shipped mappings still map to it,
    # so a reader could state what the ontology no longer holds: that is said next.
    stored_things._load(conn, stored_things._release(things, day=2), raw="second", allow_loss=True)
    with pytest.raises(kt.TypeRegistryError, match="mapping 'attack-flow' maps to .*security.uses"):
        ontology.load(conn, without, by="ada")
    # A person loads mappings without it first, and then the type may go.
    for mapping in km.seed():
        if "security.uses" in mapping.relationship_types_stated:
            less = replace(
                mapping,
                version="2",
                relationship_types={
                    k: v for k, v in mapping.relationship_types.items() if v != "security.uses"
                },
                states_relationship_types=mapping.states_relationship_types - {"security.uses"},
            )
            km.load(conn, replace(less, sha256=km.sha_of(less)), by="ada")
    assert ontology.load(conn, without, by="ada")


def test_a_version_names_one_text_for_ever(conn: Connection) -> None:
    """Also after the module was taken out: the kept version is what a release points at."""
    ontology.ensure(conn)
    ontology.load(conn, ontology.parse(SHOP), by="ada")
    ontology.remove(conn, "shop")
    changed = SHOP.replace("A thing a shop sells.", "Anything at all.")
    with pytest.raises(kt.TypeRegistryError, match="still says version 1"):
        ontology.load(conn, ontology.parse(changed), by="ada")
    assert ontology.load(conn, ontology.parse(SHOP), by="ada")
    kept = select(func.count()).select_from(t.ontology_versions)
    assert conn.execute(kept.where(t.ontology_versions.c.module == "shop")).scalar_one() == 1


def test_a_shipped_module_that_was_removed_comes_back_with_the_next_fill(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = ontology.parse("module: notes\nversion: 1\ntitle: Notes\n")
    monkeypatch.setattr(ontology, "seed", lambda shipped=ontology.seed(): [*shipped, notes])
    ontology.ensure(conn)
    assert ontology.remove(conn, "notes")
    assert ontology.ensure(conn) == ["notes"]


def test_a_load_of_a_dataset_fills_the_ontology_first(conn: Connection) -> None:
    assert ontology.stored(conn) == []
    found = ontology.for_writing(conn)
    assert len(ontology.stored(conn)) == 4 and "security.technique" in found.entity_types


# --- Through the command line and with real commits: each cleans up what it committed. ---


@pytest.fixture
def committed(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
    monkeypatch.setattr("podcast_scraper.db.engines.corpus_ro_engine", lambda: engine)

    def empty() -> None:
        with engine.begin() as c:
            c.execute(delete(t.ontology_modules))
            c.execute(delete(t.ontology_versions))
            c.execute(delete(t.knowledge_mappings))
            c.execute(delete(t.knowledge_mapping_versions))
        ontology.forget()
        km.forget()

    empty()
    try:
        yield engine
    finally:
        empty()
        engine.dispose()


def test_the_commands_show_fill_load_and_remove(
    committed: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    log = logging.getLogger("test")

    def run(*argv: str) -> tuple[int, str, str]:
        code = run_knowledge_cli(parse_knowledge_argv(["ontology", *argv]), log)
        said = capsys.readouterr()
        return code, said.out, said.err

    code, out, err = run("show")
    assert (code, out) == (0, "") and "holds no ontology yet" in err
    code, out, _ = run("fill")
    assert code == 0 and json.loads(out) == {
        "loaded": ["core", "platform", "event", "security"],
        "kept": [],
    }
    assert json.loads(run("fill")[1]) == {"loaded": [], "kept": []}
    code, out, _ = run("show")
    assert code == 0 and len(out.splitlines()) == 4
    assert "9 core types  16 core relationships" in out and "15 entity types" in out
    file = tmp_path / "shop.yaml"
    file.write_text(SHOP, "utf-8")
    assert run("load", str(file))[0] == 2 and run("remove")[0] == 2
    code, out, _ = run("load", str(file), "--by", "ada")
    assert code == 0 and json.loads(out) == {"module": "shop", "version": "1", "written": True}
    assert json.loads(run("load", str(file), "--by", "ada")[1])["written"] is False
    # The process that loaded it reads it at once, on a connection of its own.
    assert "shop.gadget" in kt.registry().entity_types
    assert "shop" in run("show")[1]
    # A file that is no module, and one that is no text, are refused in a sentence.
    file.write_text(SHOP.replace("version: '1'", "version: 1.10"), "utf-8")
    code, _, err = run("load", str(file), "--by", "ada")
    assert code == 1 and err.startswith("refused, nothing was written:") and "version" in err
    file.write_bytes(b"\xff\xfe\x00module")
    code, _, err = run("load", str(file), "--by", "ada")
    assert code == 1 and err.startswith("refused, nothing was written:")
    assert run("load", str(tmp_path / "none.yaml"), "--by", "ada")[0] == 1
    assert json.loads(run("remove", "shop")[1]) == {"module": "shop", "removed": True}
    assert json.loads(run("remove", "shop")[1])["removed"] is False
    code, _, err = run("remove", "core")
    assert code == 1 and "names no core type" in err
    assert "shop.gadget" not in kt.registry().entity_types


def test_a_command_that_writes_fills_the_ontology_before_it_reads_the_sources(
    committed: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build brings a new type and a source that asserts it. The sources are checked against
    the database's ontology, so it is filled first; and the two commands that repair an ontology
    do not read the sources at all."""
    from podcast_scraper import knowledge_cli
    from podcast_scraper.knowledge_sources import SourceError

    log = logging.getLogger("test")
    seen: list[int] = []
    real = knowledge_cli.known

    def known() -> Any:
        with committed.connect() as c:
            seen.append(len(ontology.stored(c)))
        return real()

    monkeypatch.setattr(knowledge_cli, "known", known)
    assert run_knowledge_cli(parse_knowledge_argv(["undo", "test/nothing"]), log) == 1
    assert seen == [4]
    capsys.readouterr()

    def unfit() -> Any:
        raise SourceError("source 'x' asserts security.new, which no module declares")

    monkeypatch.setattr(knowledge_cli, "known", unfit)
    assert run_knowledge_cli(parse_knowledge_argv(["list"]), log) == 1
    assert "the list of sources is not usable" in capsys.readouterr().err
    assert run_knowledge_cli(parse_knowledge_argv(["ontology", "fill"]), log) == 0
    assert run_knowledge_cli(parse_knowledge_argv(["ontology", "show"]), log) == 0
    assert run_knowledge_cli(parse_knowledge_argv(["describe", "security"]), log) == 0


def test_two_processes_that_fill_at_once_fill_it_once(committed: Any) -> None:
    import threading

    start = threading.Barrier(2)
    loaded: list[list[str]] = []
    failed: list[BaseException] = []

    def fill() -> None:
        try:
            with committed.begin() as c:
                start.wait(timeout=10)
                loaded.append(ontology.ensure(c))
        except BaseException as exc:  # noqa: BLE001 - the test reports it
            failed.append(exc)

    threads = [threading.Thread(target=fill) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert failed == []
    assert sorted(loaded, key=len) == [[], ["core", "platform", "event", "security"]]
    with committed.connect() as c:
        assert _count(c, t.ontology_modules) == 4 and _count(c, t.ontology_versions) == 4
