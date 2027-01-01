"""The settings a person may change: what is declared, what a value must be, whose a value is,
and that the code reads the database's. Tests on one transaction roll back; the one with commits
cleans up."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import create_engine, delete
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_settings as ks
from podcast_scraper.assets import findings
from podcast_scraper.db import exposure, schema as t
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.extensions import load_extensions
from podcast_scraper.knowledge_cli import parse_knowledge_argv, run_knowledge_cli
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _forgotten() -> Iterator[None]:
    ks.forget()
    yield
    ks.forget()


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        connection.execute(delete(t.knowledge_settings))
        yield connection
        connection.rollback()
    engine.dispose()


def test_the_declared_settings_and_no_constant_left_in_code() -> None:
    from pathlib import Path

    declared = ks.declared()
    assert {n: s.default for n, s in declared.items()} == {
        "assets.watch_km": 300,
        "assets.max_shown_ranges": 8,
        "exposure.max_listed": 200,
        "exposure.max_documented": 10,
        "exposure.max_mentions": 10,
    }
    assert all(
        s.about and s.minimum is not None and s.maximum is not None for s in declared.values()
    )
    for module, gone in (
        (findings, ("WATCH_KM =", "MAX_SHOWN_RANGES =")),
        (exposure, ("MAX_LISTED =",)),
    ):
        text = Path(module.__file__).read_text("utf-8")
        assert not any(word in text for word in gone)
    # With no database the defaults are read.
    assert findings.watch_km() == 300 and exposure.max_listed() == 200
    assert (exposure.max_documented(), exposure.max_mentions(), findings.max_shown_ranges()) == (
        10,
        10,
        8,
    )
    with pytest.raises(ks.SettingError, match="no setting is named 'assets.colour'"):
        ks.value("assets.colour")


def test_a_value_is_of_the_settings_kind_and_within_its_bounds() -> None:
    km, ranges = ks.declared()["assets.watch_km"], ks.declared()["assets.max_shown_ranges"]
    assert km.checked("450") == 450 and km.checked(120) == 120 and ranges.checked("12") == 12
    for setting, value, why in (
        (km, "far", "takes a whole number"),
        (km, "450.5", "takes a whole number"),
        (km, "nan", "takes a whole number"),
        (km, 0, "is between 1 and 20000"),
        (km, 30000, "is between 1 and 20000"),
        (km, True, "takes a whole number"),
        (ranges, 2.5, "takes a whole number"),
        (ranges, "2.5", "takes a whole number"),
    ):
        with pytest.raises(ks.SettingError, match=why):
            setting.checked(value)
    flag = replace(km, kind="yes_no", default=True, minimum=None, maximum=None)
    assert flag.checked("no") is False and flag.checked(True) is True
    with pytest.raises(ks.SettingError, match="takes a yes or no"):
        flag.checked("perhaps")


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


def test_a_person_sets_a_value_that_stays_and_the_code_reads_it(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import engines

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    assert ks.stored(conn) == {} and findings.watch_km() == 300
    assert sorted(ks.ensure(conn)) == sorted(ks.declared()) and ks.ensure(conn) == []
    assert ks.stored(conn)["assets.watch_km"] == (300, "the platform")
    assert ks.set_value(conn, "assets.watch_km", "500", by="ada") == 500
    assert findings.watch_km() == 500 and ks.stored(conn)["assets.watch_km"] == (500, "ada")
    with pytest.raises(ks.SettingError, match="is between 1 and 20000"):
        ks.set_value(conn, "assets.watch_km", -3, by="ada")
    with pytest.raises(ks.SettingError, match="no setting is named"):
        ks.set_value(conn, "assets.colour", "red", by="ada")
    # A build that changes a default moves what the platform set, and not what a person set.
    later = {name: replace(one, default=one.default // 2) for name, one in ks.declared().items()}
    monkeypatch.setattr(ks, "_declared", (tuple(load_extensions()), later))
    assert sorted(ks.ensure(conn)) == sorted(set(later) - {"assets.watch_km"})
    assert findings.watch_km() == 500 and exposure.max_listed() == 100
    # A build that narrows the bounds past a person's value gives it back to the default.
    narrow = {
        **later,
        "assets.watch_km": replace(later["assets.watch_km"], maximum=400, default=250),
    }
    monkeypatch.setattr(ks, "_declared", (tuple(load_extensions()), narrow))
    assert findings.watch_km() == 250
    assert ks.ensure(conn) == ["assets.watch_km"]
    assert ks.stored(conn)["assets.watch_km"] == (250, "the platform")
    monkeypatch.setattr(ks, "_declared", None)
    assert ks.reset(conn, "exposure.max_listed") == 200 and exposure.max_listed() == 200


def test_a_value_the_database_holds_wrongly_and_a_database_that_goes_away(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from sqlalchemy import update

    from podcast_scraper.db import engines

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    ks.ensure(conn)
    ks.set_value(conn, "assets.watch_km", 450, by="ada")
    assert findings.watch_km() == 450
    # A value written past the command, of the wrong kind or out of bounds: the default is read.
    for wrong in ("far", 99999, 2.5, None):
        conn.execute(
            update(t.knowledge_settings)
            .where(t.knowledge_settings.c.name == "assets.watch_km")
            .values(value=wrong if wrong is not None else "x")
        )
        ks.forget()
        assert findings.watch_km() == 300
    ks.set_value(conn, "assets.watch_km", 450, by="ada")
    assert findings.watch_km() == 450

    class Broken:
        def connect(self) -> None:
            raise RuntimeError("the database went away")

    # The database goes away: the values it gave last stay, and it is said.
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: Broken())
    assert ks._kept is not None
    ks._kept = (0.0, ks._kept[1], True)
    with caplog.at_level("WARNING"):
        assert findings.watch_km() == 450
    assert "settings: not read from the database (the database went away)" in caplog.text


def test_the_commands_show_set_and_reset(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
    monkeypatch.setattr("podcast_scraper.db.engines.corpus_ro_engine", lambda: engine)
    log = logging.getLogger("test")

    def empty() -> None:
        with engine.begin() as c:
            c.execute(delete(t.knowledge_settings))
        ks.forget()

    def run(*argv: str) -> tuple[int, str, str]:
        code = run_knowledge_cli(parse_knowledge_argv(["settings", *argv]), log)
        said = capsys.readouterr()
        return code, said.out, said.err

    empty()
    try:
        shown = json.loads(run("show")[1])
        assert len(shown) == 5 and shown[0]["set_by"] == "nobody: the default is read"
        assert run("set", "assets.watch_km", "500")[0] == 2 and run("reset")[0] == 2
        code, out, _ = run("set", "assets.watch_km", "500", "--by", "ada")
        assert code == 0 and json.loads(out) == {"setting": "assets.watch_km", "value": 500}
        assert findings.watch_km() == 500
        row = next(r for r in json.loads(run("show")[1]) if r["name"] == "assets.watch_km")
        assert (row["value"], row["default"], row["set_by"]) == (500, 300, "ada")
        code, _, err = run("set", "assets.watch_km", "far", "--by", "ada")
        assert code == 1 and "takes a whole number" in err
        assert run("set", "assets.colour", "red", "--by", "ada")[0] == 1
        assert json.loads(run("reset", "assets.watch_km")[1])["value"] == 300
        assert findings.watch_km() == 300
    finally:
        empty()
        engine.dispose()
