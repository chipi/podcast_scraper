"""Mappings as data: what a file of them may say, what the database keeps and refuses, what a
reader is held to, and the commands. Tests on one transaction roll back; those with commits clean
up."""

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
    knowledge_mappings as km,
    knowledge_refresh as kr,
    knowledge_types as kt,
    ontology,
)
from podcast_scraper.db import schema as t
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.knowledge_cli import parse_knowledge_argv, run_knowledge_cli
from podcast_scraper.knowledge_data import DatasetSpec, Reader
from podcast_scraper.modules.security import readers as sk
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

OURS = """
mappings:
  - name: our-feed
    version: '1'
    about: Our own feed of reports.
    entity_types: {x-our-actor: security.group, report: security.analysis}
    relationship_types: {blames: security.attributed_to}
    references: {object_refs: security.covers}
    identifier_schemes: {our-numbers: ours}
    words: {hi: High}
    other_relationship: security.related_to
    states: {entity_types: [country], relationship_types: [security.serves]}
"""
SPEC = DatasetSpec("t", "d", "T", "https://x.test/d", "https://x.test", "L", "", "C")


def _empty(conn: Connection) -> None:
    for table in (t.knowledge_mappings, t.knowledge_mapping_versions, t.ontology_modules):
        conn.execute(delete(table))
    conn.execute(delete(t.ontology_versions))


@pytest.fixture(autouse=True)
def _forgotten() -> Iterator[None]:
    km.forget()
    yield
    km.forget()
    ontology.forget()


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        _empty(connection)
        yield connection
        connection.rollback()
    engine.dispose()


def _count(conn: Connection, table: Any) -> int:
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_every_shipped_reader_has_a_mapping_and_no_table_of_words_is_left_in_code() -> None:
    from podcast_scraper.modules.event import readers as ek
    from podcast_scraper.modules.security import libraries as rk

    shipped = {m.name: m for m in km.seed()}
    assert len(shipped) == 14
    for module in (sk, ek, rk):
        for kind, reader in module.dataset_readers.items():
            assert (reader.mapping or kind) in shipped, kind
        text = Path(module.__file__).read_text("utf-8")
        for gone in (
            "STIX_KINDS",
            "STIX_LINKS",
            "STIX_REFS",
            "_NUMBER_SOURCES",
            "_GDACS =",
            "_RUNS_ON",
        ):
            assert gone not in text, f"{module.__name__}: {gone}"
    stix = shipped["stix"]
    assert stix.entity_types["attack-pattern"] == "security.technique"
    assert stix.relationship_types["subtechnique-of"] == "kind_of"
    assert stix.references["object_refs"] == "security.covers"
    assert stix.identifier_schemes["mitre-ics-attack"] == "mitre-attack"
    assert stix.other_relationship == "security.related_to"
    assert (
        "security.serves" in stix.relationship_types_stated
        and "country" in stix.entity_types_stated
    )
    assert (
        shipped["gdacs"].words["EQ"] == "Earthquake"
        and shipped["malpedia"].words["win"] == "Windows"
    )


def test_a_file_of_mappings_is_read_and_what_it_may_not_say_is_refused() -> None:
    (ours,) = km.parse(OURS)
    assert (ours.name, ours.version) == ("our-feed", "1")
    assert ours.entity_types_stated == {"security.group", "security.analysis", "country"}
    assert ours.relationship_types_stated == {
        "security.attributed_to",
        "security.covers",
        "security.related_to",
        "security.serves",
    }
    assert len(ours.terms()) == 9 and ours.sha256 == km.parse(OURS)[0].sha256
    # Two texts that say the same are the same mapping, however they are written.
    written = OURS.replace("version: '1'", "version: 1").replace("words:", "words:   ")
    assert km.parse(written)[0].sha256 == ours.sha256
    assert km.parse(OURS.replace("hi: High", "hi: Higher"))[0].sha256 != ours.sha256
    for text, why in (
        ("- a", "holds one list"),
        ("mappings: [{version: 1}]", "names its reader"),
        (OURS.replace("version: '1'", "version: 1.10"), "version"),
        (OURS.replace("version: '1'", "version: one"), "version"),
        (OURS.replace("words: {hi: High}", "words: [hi]"), "words is a table of words"),
        (OURS.replace("about:", "colour: red\n    about:"), "unknown colour"),
        (OURS.replace("entity_types: [country]", "entity_types: country"), "a list of names"),
        (OURS + OURS.split("mappings:\n")[1], "written twice: our-feed"),
        (OURS.replace("name: our-feed", "name: Our Feed"), "small letters"),
        (OURS.replace("    other_relationship: security.related_to\n", ""), "names one"),
        (OURS.replace("our-numbers: ours", "Our-Numbers: ours"), "written in small letters"),
    ):
        with pytest.raises(km.MappingError, match=why):
            km.parse(text)


def test_an_empty_installation_is_filled_and_what_is_read_back_is_what_was_written(
    conn: Connection,
) -> None:
    assert km.stored(conn) == []
    loaded = km.ensure(conn)
    assert len(loaded) == 14 and km.ensure(conn) == []
    assert km.stored(conn) == sorted(km.seed(), key=lambda m: m.name)
    assert _count(conn, t.knowledge_mappings) == 14 == _count(conn, t.knowledge_mapping_versions)
    assert _count(conn, t.knowledge_mapping_terms) == sum(len(m.terms()) for m in km.seed())
    # The order of a table is kept: it is what a person wrote and reads.
    stix = next(m for m in km.stored(conn) if m.name == "stix")
    assert list(stix.entity_types)[:2] == ["attack-pattern", "x-mitre-tactic"]


def test_a_mapping_of_ones_own_and_a_new_version_of_one(conn: Connection) -> None:
    km.ensure(conn)
    (ours,) = km.parse(OURS)
    assert km.load(conn, ours, by="ada") and not km.load(conn, ours, by="ada")
    assert km.ensure(conn) == []
    changed = OURS.replace("hi: High", "hi: Very high")
    with pytest.raises(km.MappingError, match="still says version 1"):
        km.load(conn, km.parse(changed)[0], by="ada")
    (second,) = km.parse(changed.replace("version: '1'", "version: '2'"))
    assert km.load(conn, second, by="bo")
    held = {m.name: m for m in km.stored(conn)}
    assert (held["our-feed"].version, held["our-feed"].words) == ("2", {"hi": "Very high"})
    versions = t.knowledge_mapping_versions
    kept = conn.execute(
        select(versions.c.version, versions.c.loaded_by)
        .where(versions.c.mapping == "our-feed")
        .order_by(versions.c.version)
    ).all()
    assert [tuple(r) for r in kept] == [("1", "ada"), ("2", "bo")]


def test_what_a_person_loaded_is_theirs_and_a_later_build_never_stops_the_fill(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person loads version 2 of a shipped mapping. A later build ships its own version 2, with
    another text, and then a version 3. Neither replaces the person's and neither is refused."""
    km.ensure(conn)
    shipped = km.seed()
    gdacs = next(m for m in shipped if m.name == "gdacs")
    mine = replace(gdacs, version="2", words={**gdacs.words, "TS": "Tsunami"})
    assert km.load(conn, replace(mine, sha256=km.sha_of(mine)), by="ada")
    for version in ("2", "3"):
        theirs = replace(gdacs, version=version, words={**gdacs.words, "TS": "Wave"})
        theirs = replace(theirs, sha256=km.sha_of(theirs))
        rest = [m for m in shipped if m.name != "gdacs"]
        monkeypatch.setattr(km, "seed", lambda theirs=theirs, rest=rest: [*rest, theirs])
        assert km.ensure(conn) == [] and km.kept(conn) == ["gdacs"]
        assert {m.name: m for m in km.stored(conn)}["gdacs"].words["TS"] == "Tsunami"
    # Given back, the build's takes its place and follows later builds again.
    assert km.reset(conn, "gdacs") and not km.reset(conn, "gdacs")
    assert {m.name: m for m in km.stored(conn)}["gdacs"].words["TS"] == "Wave"
    assert km.owners(conn)["gdacs"] == "the platform" and km.kept(conn) == []
    # What the platform loaded from an earlier build is replaced by this build's.
    monkeypatch.undo()
    assert km.ensure(conn) == ["gdacs"]
    # The person's version 2 is history now. A build that later ships its own version 2 is not
    # refused for the number, and a person still picks a number of their own.
    theirs = replace(gdacs, version="2", words={**gdacs.words, "TS": "The build's"})
    theirs = replace(theirs, sha256=km.sha_of(theirs))
    monkeypatch.setattr(km, "seed", lambda: [*(m for m in shipped if m.name != "gdacs"), theirs])
    assert km.ensure(conn) == ["gdacs"]
    assert {m.name: m for m in km.stored(conn)}["gdacs"].words["TS"] == "The build's"
    other = replace(gdacs, version="2", words={**gdacs.words, "TS": "Mine again"})
    with pytest.raises(km.MappingError, match="still says version 2"):
        km.load(conn, replace(other, sha256=km.sha_of(other)), by="ada")
    monkeypatch.undo()
    with pytest.raises(km.MappingError, match="ships no mapping 'our-feed'"):
        km.reset(conn, "our-feed")


def test_a_mapping_maps_only_to_types_the_ontology_holds(conn: Connection) -> None:
    ontology.ensure(conn)
    km.ensure(conn)
    (odd,) = km.parse(OURS.replace("x-our-actor: security.group", "x-our-actor: security.gang"))
    with pytest.raises(
        km.MappingError, match="entity types the ontology does not hold: security.gang"
    ):
        km.load(conn, odd, by="ada")
    (odd,) = km.parse(OURS.replace("[security.serves]", "[security.pays]"))
    with pytest.raises(km.MappingError, match="relationship types the ontology does not hold"):
        km.load(conn, odd, by="ada")
    assert "our-feed" not in {m.name for m in km.stored(conn)}
    found = kt.build(ontology.stored(conn))
    closed = replace(
        found,
        entity_types={
            **found.entity_types,
            "security.group": replace(
                found.entity_types["security.group"], origins=frozenset({"extracted"})
            ),
        },
    )
    assert km.unmet(km.parse(OURS)[0], closed) == [
        "entity types that no dataset may state: security.group"
    ]
    # A module of one's own brings the type, and then the mapping may map to it.
    from tests.unit.podcast_scraper.test_ontology import SHOP

    ontology.load(conn, ontology.parse(SHOP), by="ada")
    (shop,) = km.parse(OURS.replace("report: security.analysis", "x-gadget: shop.gadget"))
    assert km.load(conn, shop, by="ada")


class _Engine:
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


BUNDLE = {
    "type": "bundle",
    "objects": [
        {"type": "x-our-actor", "id": "x-our-actor--1", "name": "Bears"},
        {"type": "intrusion-set", "id": "intrusion-set--1", "name": "Turla"},
        {
            "type": "relationship",
            "id": "relationship--1",
            "relationship_type": "blames",
            "source_ref": "intrusion-set--1",
            "target_ref": "x-our-actor--1",
        },
    ],
}


def test_the_stix_reader_reads_what_the_mapping_in_the_database_says(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person maps a STIX object type and a relationship word of their own feed, and the reader
    reads them so from the next file on, with no change of code."""
    from podcast_scraper.db import engines

    raw = json.dumps(BUNDLE).encode()
    before = sk.read_stix(raw)
    assert [e.key for e in before.entities] == ["intrusion-set--1"]
    assert before.skipped["object x-our-actor"] == 1
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    ontology.ensure(conn)
    km.ensure(conn)
    stix = next(m for m in km.stored(conn) if m.name == "stix")
    mine = replace(
        stix,
        version="2",
        sha256="mine",
        entity_types={**stix.entity_types, "x-our-actor": "security.group"},
        relationship_types={**stix.relationship_types, "blames": "security.attributed_to"},
    )
    km.load(conn, mine, by="ada")
    after = sk.read_stix(raw)
    assert {e.key: e.entity_type for e in after.entities} == {
        "x-our-actor--1": "security.group",
        "intrusion-set--1": "security.group",
    }
    assert [(r.type, r.props) for r in after.relationships] == [("security.attributed_to", {})]
    # The release says which reader and which mapping read it.
    spec = replace(SPEC, reader="stix")
    assert kr.read(sk.dataset_readers["stix"], spec, raw)[1] == "1+2"
    assert kr.read(sk.dataset_readers["taxii"], replace(SPEC, reader="taxii"), raw)[1] == "1+2"


def test_a_reader_is_held_to_what_its_mapping_declares() -> None:
    raw = json.dumps(BUNDLE).encode()
    stix = sk.dataset_readers["stix"]
    release, version = kr.read(stix, replace(SPEC, reader="stix"), raw)
    assert version == "1+1" and len(release.entities) == 1
    # The same reading under a mapping that declares less is refused, naming what is missing.
    narrow = replace(km.of("stix"), entity_types={"report": "security.analysis"}, sha256="narrow")
    with pytest.raises(km.MappingError, match="does not declare: security.group"):
        km.check(narrow, ["security.group"], [])
    # A reader that states more than its mapping is refused before anything is loaded.
    kev = Reader(read=lambda _raw: release, mapping="cisa-kev")
    with pytest.raises(km.MappingError, match="mapping 'cisa-kev' .version 1. does not declare"):
        kr.read(kev, SPEC, raw)
    # A reader that names a mapping which is not there is refused too: it would go unchecked.
    with pytest.raises(km.MappingError, match="the reader 'new-reader' has no mapping"):
        kr.read(Reader(read=lambda _raw: release), replace(SPEC, reader="new-reader"), raw)
    # Only one that names none, as a test's own reader, is not checked.
    assert kr.read(Reader(read=lambda _raw: release, version="7"), SPEC, raw)[1] == "7"
    # The reader and the check read one set of mappings, also when another is loaded meanwhile.
    seen: list[str] = []

    def reads(_raw: bytes) -> Any:
        seen.append(km.of("stix").version)
        km._kept = None
        with km.within({"stix": replace(km.of("stix"), version="9")}):
            pass
        seen.append(km.of("stix").version)
        return release

    km._kept = (__import__("time").monotonic(), {"stix": replace(narrow, version="5")}, True)
    try:
        with pytest.raises(km.MappingError, match="mapping 'stix' .version 5."):
            kr.read(Reader(read=reads, mapping="stix"), SPEC, raw)
        assert seen == ["5", "5"]
    finally:
        km.forget()


@pytest.fixture
def committed(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
    monkeypatch.setattr("podcast_scraper.db.engines.corpus_ro_engine", lambda: engine)

    def empty() -> None:
        with engine.begin() as c:
            _empty(c)
        km.forget()
        ontology.forget()

    empty()
    try:
        yield engine
    finally:
        empty()
        engine.dispose()


def test_the_commands_show_fill_and_load(
    committed: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    log = logging.getLogger("test")

    def run(*argv: str) -> tuple[int, str, str]:
        code = run_knowledge_cli(parse_knowledge_argv(["mappings", *argv]), log)
        said = capsys.readouterr()
        return code, said.out, said.err

    code, out, err = run("show")
    assert (code, out) == (0, "") and "holds no mappings yet" in err
    code, out, _ = run("fill")
    assert code == 0 and len(json.loads(out)["loaded"]) == 14
    assert json.loads(run("fill")[1]) == {"loaded": [], "kept": []}
    shown = run("show")[1].splitlines()
    assert len(shown) == 14 and shown[-3].startswith("stix ")
    assert all(line.endswith("loaded by the platform") for line in shown)
    # What `show <name>` prints is a file that `load` reads: one's own version starts from it.
    printed = run("show", "stix")[1]
    (again,) = km.parse(printed)
    assert again == km.of("stix") and again.sha256 == km.of("stix").sha256
    mine = tmp_path / "stix.yaml"
    mine.write_text(
        printed.replace("version: '1'", "version: '2'").replace(
            "\n  entity_types:\n", "\n  entity_types:\n    x-our-actor: security.group\n"
        ),
        "utf-8",
    )
    assert json.loads(run("load", str(mine), "--by", "ada")[1]) == {"stix": True}
    assert km.of("stix").entity_types["x-our-actor"] == "security.group"
    assert km.of("stix").references and km.of("stix").other_relationship
    assert "stix               2" in run("show")[1] and "loaded by ada" in run("show")[1]
    assert json.loads(run("fill")[1]) == {"loaded": [], "kept": ["stix"]}
    assert json.loads(run("reset", "stix")[1]) == {"mapping": "stix", "written": True}
    assert "x-our-actor" not in km.of("stix").entity_types and run("reset")[0] == 2
    assert run("show", "nothing")[0] == 1
    file = tmp_path / "ours.yaml"
    file.write_text(OURS, "utf-8")
    assert run("load", str(file))[0] == 2
    code, out, err = run("load", str(file), "--by", "ada")
    assert code == 0 and json.loads(out) == {"our-feed": True}
    assert "no reader of this build reads with: our-feed" in err
    assert km.of("our-feed").words == {"hi": "High"}
    file.write_text(OURS.replace("security.group", "security.gang"), "utf-8")
    code, _, err = run("load", str(file), "--by", "ada")
    assert code == 1 and "still says version 1" in err
    file.write_text(OURS.replace("security.group", "security.gang").replace("'1'", "'2'"), "utf-8")
    code, _, err = run("load", str(file), "--by", "ada")
    assert code == 1 and "does not hold: security.gang" in err
    assert run("load", str(tmp_path / "none.yaml"), "--by", "ada")[0] == 1
