"""Reference lists in the database: what is shipped, what a load keeps and refuses, whose a list
is, and that the code which reads a list reads the database's. Tests on one transaction roll
back; the one with commits cleans up."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import Connection

from podcast_scraper import countries, knowledge_expect, knowledge_reference as kr, outlines
from podcast_scraper.db import schema as t
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.knowledge_cli import parse_knowledge_argv, run_knowledge_cli
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

#: Where the shipped list of countries is kept once read: by its name and its file.
_COUNTRIES = ("countries", str(kr.lists()["countries"].file))


def _empty(conn: Connection) -> None:
    conn.execute(delete(t.knowledge_reference))
    conn.execute(delete(t.knowledge_reference_versions))


@pytest.fixture(autouse=True)
def _forgotten() -> Iterator[None]:
    kr.forget()
    yield
    kr.forget()


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        _empty(connection)
        yield connection
        connection.rollback()
    engine.dispose()


def _mine(name: str, version: str, change: Any) -> kr.Document:
    doc = copy.deepcopy(dict(kr.shipped(name).document))
    doc["version"] = version
    change(doc)
    return kr.made(name, doc)


#: The first sixteen characters of each shipped list's content, by its version. A changed list
#: with the old version is refused by every installation that holds the old one: raise the
#: version, then this.
SHIPPED = {
    ("countries", "1"): "c4c7353f22b5ad17",
    ("country-outlines", "1"): "a17bf9c419ae4e31",
    ("expected-security", "1"): "06b1c12f2af927b8",
}


def test_the_shipped_lists_and_no_list_left_in_code() -> None:
    assert {(n, kr.shipped(n).version): kr.shipped(n).sha256[:16] for n in kr.lists()} == SHIPPED
    assert len(kr.shipped("countries").document["names"]) == 249
    assert len(kr.shipped("country-outlines").document["outlines"]) == 240
    assert len(kr.shipped("expected-security").document["expected"]) == 33
    # What was written into the code of the outlines is in the list now.
    text = Path(outlines.__file__).read_text("utf-8")
    assert "_PART_OF =" not in text and "_ALSO_OF =" not in text and "read_text" not in text
    assert kr.shipped("country-outlines").document["part_of"] == {"SOL": "SOM", "CYN": "CYP"}
    assert "read_text" not in Path(countries.__file__).read_text("utf-8")


def test_a_list_has_its_form_and_its_version() -> None:
    good = dict(kr.shipped("countries").document)
    outlined = {"version": "2", "outlines": {"NLD": [[[[4, 52], [5, 52], [5, 53]]]]}}
    assert kr.made("country-outlines", {**outlined, "also_of": None}).version == "2"
    for name, doc, why in (
        ("moons", good, "no list is named 'moons'"),
        ("countries", [1], "not a table"),
        ("countries", {**good, "version": 1.5}, "version"),
        ("countries", {**good, "version": "one"}, "version"),
        ("countries", {**good, "names": {}}, "`names` is a table of code and name"),
        ("countries", {**good, "also": {"XXX": ["Nowhere"]}}, "codes that `names` lacks"),
        ("countries", {**good, "other_places": {"Sea of Japan": "XXX"}}, "`other_places` names"),
        (
            "country-outlines",
            {"version": "2", "outlines": {"NLD": "round"}},
            "not a list of polygons",
        ),
        ("country-outlines", {"version": "2", "outlines": {}}, "`outlines` is a table"),
        ("expected-security", {"version": "2", "expected": [{"number": "CVE-1"}]}, "what it asks"),
        ("expected-security", {"version": "2", "expected": [{"ask": "guess"}]}, "nothing answers"),
        ("countries", {**good, "also": {"NLD": ["Netherlands", ""]}}, "none of them empty"),
        ("countries", {**good, "also": {"NLD": ["Belgium"]}}, "written for two countries"),
        ("countries", {**good, "about": __import__("datetime").date(2027, 1, 1)}, "list's form"),
        ("country-outlines", {"version": "2", "outlines": {"NLD": [[[]]]}}, "at least three"),
        ("country-outlines", {"version": "2", "outlines": {"NLD": [[[["a", "b"]] * 3]]}}, "rings"),
        ("country-outlines", {**outlined, "also_of": None, "part_of": {"XXX": "NLD"}}, "part_of"),
        ("country-outlines", {**outlined, "also_of": [["UKR", "NLD", ["w", 1, 2, 3]]]}, "also_of"),
        ("country-outlines", {**outlined, "also_of": [["UKR", "RUS", [1, 1, 2, 2]]]}, "also_of"),
    ):
        with pytest.raises(kr.ReferenceError_, match=why):
            kr.made(name, doc)
    assert kr.made("countries", {**good, "version": 2}).version == "2"


def test_an_empty_installation_is_filled_and_reads_back_what_was_written(conn: Connection) -> None:
    assert kr.held(conn) == {} and kr.stored(conn, "countries") is None
    assert kr.ensure(conn) == ["countries", "country-outlines", "expected-security"]
    assert kr.ensure(conn) == []
    for name in kr.lists():
        got = kr.stored(conn, name)
        assert got is not None and got.document == kr.shipped(name).document
        assert got.sha256 == kr.shipped(name).sha256
    assert {by for _v, _s, by in kr.held(conn).values()} == {"the platform"}
    count = select(func.count()).select_from(t.knowledge_reference_versions)
    assert conn.execute(count).scalar_one() == 3


def test_a_persons_version_is_theirs_and_a_version_names_one_content(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    kr.ensure(conn)
    mine = _mine("countries", "2", lambda d: d["also"].update({"NLD": ["Netherlands", "Holland"]}))
    assert kr.load(conn, mine, by="ada") and not kr.load(conn, mine, by="ada")
    again = _mine("countries", "2", lambda d: d["also"].update({"NLD": ["Netherlands", "NL"]}))
    with pytest.raises(kr.ReferenceError_, match="still says version 2"):
        kr.load(conn, again, by="ada")
    # A later build ships its own version 2, and then 3: neither replaces the person's, and
    # neither stops the fill.
    for version in ("2", "3"):
        theirs = _mine("countries", version, lambda d: d.update(about="Rewritten."))
        monkeypatch.setitem(kr._seeded, _COUNTRIES, theirs)
        assert kr.ensure(conn) == [] and kr.kept(conn) == ["countries"]
        assert kr.stored(conn, "countries").document["also"]["NLD"] == ["Netherlands", "Holland"]
    assert kr.reset(conn, "countries") and not kr.reset(conn, "countries")
    assert kr.stored(conn, "countries").document["about"] == "Rewritten."
    assert kr.held(conn)["countries"][2] == "the platform" and kr.kept(conn) == []
    # What the platform loaded from an earlier build is replaced by this build's.
    monkeypatch.undo()
    assert kr.ensure(conn) == ["countries"]
    # The person's version 2 is kept as history. A build that later ships its own version 2 is
    # not refused for the number: every content is kept, under who loaded it.
    theirs = _mine("countries", "2", lambda d: d.update(about="The build's second."))
    monkeypatch.setitem(kr._seeded, _COUNTRIES, theirs)
    assert kr.ensure(conn) == ["countries"]
    versions = t.knowledge_reference_versions
    kept = conn.execute(
        select(versions.c.version, versions.c.loaded_by)
        .where(versions.c.name == "countries")
        .order_by(versions.c.version, versions.c.loaded_by)
    ).all()
    assert [tuple(r) for r in kept] == [
        ("1", "the platform"),
        ("2", "ada"),
        ("2", "the platform"),
        ("3", "the platform"),
    ]
    # A person still picks a number of their own.
    with pytest.raises(kr.ReferenceError_, match="still says version 2"):
        kr.load(conn, again, by="ada")
    monkeypatch.undo()
    with pytest.raises(kr.ReferenceError_, match="no list is named 'moons'"):
        kr.reset(conn, "moons")


class _Engine:
    def __init__(self, conn: Connection) -> None:
        self.conn = conn

    def connect(self) -> Any:
        return self

    def execution_options(self, **_: Any) -> Any:
        return self

    def __enter__(self) -> Any:
        return self.conn

    def __exit__(self, *_: Any) -> None:
        return None


def test_the_code_that_reads_a_list_reads_the_databases(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A person's version changes what the readers of countries and outlines answer, and what
    the vertical is expected to answer, with no change of code."""
    from podcast_scraper.db import engines

    # With no database: what is shipped.
    assert countries.code_of("Holland") is None and countries.NAMES["NLD"] == "Netherlands"
    assert outlines.country_at(52.37, 4.9) == "NLD" and len(knowledge_expect.rows()) == 33
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    kr.ensure(conn)
    kr.load(
        conn,
        _mine("countries", "2", lambda d: d["also"].update({"NLD": ["The Low Lands", "Holland"]})),
        by="ada",
    )
    kr.load(
        conn,
        _mine("country-outlines", "2", lambda d: d["outlines"].pop("NLD")),
        by="ada",
    )
    kr.load(
        conn,
        _mine("expected-security", "2", lambda d: d.update(expected=d["expected"][:3])),
        by="ada",
    )
    assert countries.code_of("Holland") == "NLD" and countries.NAMES["NLD"] == "The Low Lands"
    assert countries.named_in("Floods in Holland and Japan") == ["NLD", "JPN"]
    assert outlines.has("NLD") is False and outlines.inside("NLD", 52.37, 4.9) is None
    assert b'"NLD"' not in outlines.document() and len(outlines.codes()) == 239
    assert len(knowledge_expect.rows()) == 3
    # A database that goes away keeps the list it gave last, and says so.

    class Broken:
        def connect(self) -> None:
            raise RuntimeError("the database went away")

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: Broken())
    kr._kept["countries"] = (0.0, kr._kept["countries"][1], True)
    with caplog.at_level("WARNING"):
        assert countries.code_of("Holland") == "NLD"
    assert "countries: not read from the database (the database went away)" in caplog.text


@pytest.fixture
def committed(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
    monkeypatch.setattr("podcast_scraper.db.engines.corpus_ro_engine", lambda: engine)

    def empty() -> None:
        with engine.begin() as c:
            _empty(c)
        kr.forget()

    empty()
    try:
        yield engine
    finally:
        empty()
        engine.dispose()


def test_the_commands_show_fill_load_and_reset(
    committed: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    log = logging.getLogger("test")

    def run(*argv: str) -> tuple[int, str, str]:
        code = run_knowledge_cli(parse_knowledge_argv(["reference", *argv]), log)
        said = capsys.readouterr()
        return code, said.out, said.err

    code, out, err = run("show")
    assert (code, out) == (0, "") and "holds no lists yet" in err
    assert json.loads(run("fill")[1]) == {
        "loaded": ["countries", "country-outlines", "expected-security"],
        "kept": [],
    }
    shown = run("show")[1].splitlines()
    assert len(shown) == 3 and shown[0].startswith("countries ") and "the platform" in shown[0]
    # What `show <name>` prints is a file that `load` reads: one's own version starts from it.
    doc = json.loads(run("show", "expected-security")[1])
    assert len(doc["expected"]) == 33
    doc.update(version="2", expected=doc["expected"][:5])
    file = tmp_path / "expected.json"
    file.write_text(json.dumps(doc), "utf-8")
    assert run("load", "expected-security", str(file))[0] == 2 and run("reset")[0] == 2
    assert json.loads(run("load", "expected-security", str(file), "--by", "ada")[1]) == {
        "list": "expected-security",
        "written": True,
    }
    assert len(knowledge_expect.rows()) == 5 and "loaded by ada" in run("show")[1]
    assert json.loads(run("fill")[1]) == {"loaded": [], "kept": ["expected-security"]}
    code, _, err = run("load", "moons", str(file), "--by", "ada")
    assert code == 1 and "no list is named 'moons'" in err
    file.write_text("{", "utf-8")
    assert run("load", "countries", str(file), "--by", "ada")[0] == 1
    assert json.loads(run("reset", "expected-security")[1])["written"] is True
    assert len(knowledge_expect.rows()) == 33 and run("show", "moons")[0] == 1
