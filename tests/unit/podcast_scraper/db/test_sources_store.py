"""The list of sources in the database: what a fill writes, what a person changes, what is kept
and what is refused. Tests on one transaction roll back; those with commits clean up."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_sources as ks, ontology
from podcast_scraper.db import schema as t
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.knowledge_cli import parse_knowledge_argv, run_knowledge_cli
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

OURS = """
without: [capec]
sources:
  - name: ours
    reader: stix
    url: https://intel.example.org/bundle.json
    title: Our own threat reports
    licence: Internal
    credit: Example Security Team
    authority: curator
    asserts: [security.uses]
    headers: {Authorization: "Bearer ${OUR_INTEL_TOKEN}"}
"""


def _empty(conn: Connection) -> None:
    conn.execute(delete(t.knowledge_sources))
    conn.execute(delete(t.knowledge_source_changes))
    conn.execute(delete(t.ontology_modules))
    conn.execute(delete(t.ontology_versions))


@pytest.fixture
def conn(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Connection]:  # noqa: F811
    monkeypatch.delenv(ks.ENV_SOURCES, raising=False)
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        _empty(connection)
        yield connection
        connection.rollback()
    engine.dispose()
    ontology.forget()


@pytest.fixture
def file(tmp_path: Path) -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(OURS, "utf-8")
    return path


def _log(conn: Connection) -> list[tuple[str, str, str]]:
    log = t.knowledge_source_changes
    rows = conn.execute(select(log.c.name, log.c.what, log.c.changed_by).order_by(log.c.change_id))
    return [tuple(r) for r in rows]


NOTHING = {k: [] for k in ("added", "changed", "disabled", "enabled", "removed", "kept", "clash")}


def _seeded(monkeypatch: pytest.MonkeyPatch, change: Any) -> None:
    """Make the seed what ``change`` makes of the shipped list: the next build's list."""
    shipped = [s for s, _ in ks.Seed(tuple((s, "shipped") for s in _SHIPPED), frozenset()).sources]
    wanted = tuple((s, "shipped") for s in change(shipped))
    monkeypatch.setattr(ks, "seed", lambda path=None: ks.Seed(wanted, frozenset()))


_SHIPPED = ks.seed().listed()


def _own(**given: Any) -> ks.Source:
    base = {
        "name": "ours",
        "reader": "stix",
        "url": "https://intel.example.org/bundle.json",
        "title": "Our own threat reports",
        "licence": "Internal",
        "credit": "Example Security Team",
    }
    return ks.Source.model_validate({**base, **given})


def test_an_empty_installation_is_filled_with_the_shipped_list_in_its_order(
    conn: Connection,
) -> None:
    assert ks.stored(conn) == [] and len(_SHIPPED) == 20
    said = ks.ensure(conn)
    assert said == {**NOTHING, "added": sorted(s.name for s in _SHIPPED)}
    held = ks.stored(conn)
    # Every field of every source comes back as it was written, in the order of the list.
    assert [h.source for h in held] == _SHIPPED
    assert [h.position for h in held] == list(range(1, 21))
    assert all(h.enabled and h.came_from == "shipped" and not h.own for h in held)
    assert {h.changed_by for h in held} == {"the platform"}
    # Again: nothing to do, and nothing logged twice.
    assert ks.ensure(conn) == NOTHING
    assert len(_log(conn)) == 20 and {w for _, w, _ in _log(conn)} == {"added"}
    # What says nothing is stored as no value, not as the word null.
    nulls = conn.execute(
        select(func.count())
        .select_from(t.knowledge_sources)
        .where(t.knowledge_sources.c.asserts.is_(None))
    ).scalar_one()
    assert nulls == sum(1 for s in _SHIPPED if s.asserts is None)


def test_the_next_builds_list_is_applied_and_every_source_stands_where_it_lists_it(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    ks.ensure(conn)
    kev = next(s for s in _SHIPPED if s.name == "cisa-kev")
    ks.put(conn, kev.model_copy(update={"about": "Ours now."}), by="ada")
    new = _own(name="early", provider="test", about="Read before all others.")

    def later(shipped: list[ks.Source]) -> list[ks.Source]:
        changed = [
            s.model_copy(update={"lacks": "Nothing we know of."}) if s.name == "capec" else s
            for s in shipped
            if s.name != "atlas"
        ]
        return [new, *changed]

    _seeded(monkeypatch, later)
    said = ks.ensure(conn)
    assert said == {
        **NOTHING,
        "added": ["early"],
        "changed": ["capec"],
        "disabled": ["atlas"],
        "kept": ["cisa-kev"],
    }
    held = {h.source.name: h for h in ks.stored(conn)}
    assert held["capec"].source.lacks == "Nothing we know of."
    assert (held["atlas"].enabled, held["atlas"].enabled_by) == (False, "seed")
    # A person's changed source moves with the others: the order is the seed's.
    order = [h.source.name for h in ks.stored(conn) if h.enabled]
    assert order[0] == "early" and order == [
        "early",
        *(s.name for s in _SHIPPED if s.name != "atlas"),
    ]
    assert len({h.position for h in held.values()}) == len(held)
    assert held["cisa-kev"].source.about == "Ours now." and held["cisa-kev"].own
    assert ("capec", "changed", "the platform") in _log(conn)
    # The build after that names it again: it is enabled again.
    monkeypatch.undo()
    assert ks.ensure(conn)["enabled"] == ["atlas"]


def test_the_deployments_file_adds_its_own_and_does_without_some(
    conn: Connection, file: Path
) -> None:
    said = ks.ensure(conn, file)
    assert "ours" in said["added"] and said["disabled"] == ["capec"]
    held = {h.source.name: h for h in ks.stored(conn)}
    assert (held["ours"].came_from, held["ours"].position) == ("file", 21)
    assert held["ours"].changed_by == "the deployment's file"
    assert (held["capec"].enabled, held["capec"].enabled_by) == (False, "file")
    # The key is not there: the header names the variable.
    assert held["ours"].source.headers == {"Authorization": "Bearer ${OUR_INTEL_TOKEN}"}
    # A process with no file named speaks for the shipped list only: the file's stay as they are.
    assert ks.ensure(conn) == NOTHING
    # The file no longer does without it, and no longer names its own: it speaks for both.
    other = file.with_name("other.yaml")
    other.write_text("sources: []\n", "utf-8")
    said = ks.ensure(conn, other)
    assert (said["enabled"], said["disabled"]) == (["capec"], ["ours"])
    # And `defaults: false` does without every shipped one.
    other.write_text("defaults: false\n" + OURS.replace("without: [capec]\n", ""), "utf-8")
    ks.ensure(conn, other)
    assert [h.source.name for h in ks.stored(conn) if h.enabled] == ["ours"]
    # A source the file dropped can be taken out: nothing names it any more.
    other.write_text("sources: []\n", "utf-8")
    ks.ensure(conn, other)
    assert ks.remove(conn, "ours", by="ada")


def test_a_mirror_of_a_shipped_dataset_takes_its_place(conn: Connection, file: Path) -> None:
    """The file does without the shipped source and writes its own for the same dataset."""
    mirror = (
        OURS.replace("without: [capec]", "without: [cisa-kev]")
        .replace(
            "    reader: stix", "    reader: cisa-kev\n    provider: cisa\n    dataset_id: kev"
        )
        .replace("    asserts: [security.uses]\n", "")
    )
    file.write_text(mirror, "utf-8")
    assert [s.name for s in ks.seed(file).listed()][-1] == "ours"
    said = ks.ensure(conn, file)
    assert said["disabled"] == ["cisa-kev"] and "ours" in said["added"] and not said["clash"]
    held = {h.source.name: h for h in ks.stored(conn)}
    assert not held["cisa-kev"].enabled and held["ours"].enabled
    assert ks.ensure(conn, file) == NOTHING


def test_a_source_is_renamed_and_two_exchange_their_datasets(conn: Connection, file: Path) -> None:
    row = (
        '  - {{name: {0}, reader: stix, url: "https://x.example/{0}", title: T, licence: L, '
        "credit: C, dataset_id: {1}}}\n"
    )
    two = "sources:\n" + row.format("a", "one") + row.format("b", "two")
    file.write_text(two, "utf-8")
    ks.ensure(conn, file)
    # Exchanged: each statement alone would make two sources of one dataset.
    file.write_text("sources:\n" + row.format("a", "two") + row.format("b", "one"), "utf-8")
    assert ks.ensure(conn, file)["changed"] == ["a", "b"]
    held = {h.source.name: h for h in ks.stored(conn)}
    assert (held["a"].source.dataset_id, held["b"].source.dataset_id) == ("two", "one")
    # Renamed: the old row is disabled and the new one stands for the dataset.
    file.write_text("sources:\n" + row.format("c", "two"), "utf-8")
    said = ks.ensure(conn, file)
    assert (said["added"], said["disabled"]) == (["c"], ["a", "b"])
    assert [h.source.name for h in ks.stored(conn) if h.enabled][-1] == "c"


def test_what_a_person_changed_a_fill_leaves_as_it_is(conn: Connection, file: Path) -> None:
    ks.ensure(conn)
    kev = next(h.source for h in ks.stored(conn) if h.source.name == "cisa-kev")
    mine = kev.model_copy(update={"about": "We read this one every morning."})
    assert ks.put(conn, mine, by="ada") == "changed" and ks.put(conn, mine, by="ada") == "unchanged"
    assert ks.enable(conn, "capec", False, by="bo") and not ks.enable(conn, "capec", False, by="bo")
    said = ks.ensure(conn)
    assert said == {**NOTHING, "kept": ["cisa-kev"]}
    held = {h.source.name: h for h in ks.stored(conn)}
    assert held["cisa-kev"].source.about == "We read this one every morning."
    assert (held["cisa-kev"].own, held["cisa-kev"].changed_by) == (True, "ada")
    assert held["cisa-kev"].came_from == "shipped"
    assert (held["capec"].enabled, held["capec"].enabled_by) == (False, "person")
    # Who disabled it is who changed it last.
    assert held["capec"].changed_by == "bo"
    assert _log(conn)[-2:] == [("cisa-kev", "changed", "ada"), ("capec", "disabled", "bo")]
    log = t.knowledge_source_changes
    before, after = conn.execute(
        select(log.c.before, log.c.after).where(log.c.what == "changed")
    ).one()
    assert (before["about"], after["about"]) == (kev.about, "We read this one every morning.")
    # A file that does without them does not undo a person's word either.
    file.write_text("without: [cisa-kev, atlas]\nsources: []\n", "utf-8")
    assert ks.ensure(conn, file)["disabled"] == ["atlas"]
    assert {h.source.name: h for h in ks.stored(conn)}["cisa-kev"].enabled


def test_a_person_who_enables_what_is_enabled_keeps_it_so_and_that_is_logged(
    conn: Connection, file: Path
) -> None:
    ks.ensure(conn)
    assert ks.enable(conn, "atlas", True, by="ada")
    held = {h.source.name: h for h in ks.stored(conn)}
    assert (held["atlas"].enabled_by, held["atlas"].changed_by) == ("person", "ada")
    assert _log(conn)[-1] == ("atlas", "enabled", "ada")
    file.write_text("without: [atlas]\nsources: []\n", "utf-8")
    assert ks.ensure(conn, file)["disabled"] == []


def test_a_person_gives_a_source_back_to_the_list(conn: Connection) -> None:
    ks.ensure(conn)
    kev = next(s for s in _SHIPPED if s.name == "cisa-kev")
    ks.put(conn, kev.model_copy(update={"about": "Ours."}), by="ada")
    ks.enable(conn, "cisa-kev", False, by="ada")
    said = ks.reset(conn, "cisa-kev", by="ada")
    assert (said["changed"], said["enabled"]) == (["cisa-kev"], ["cisa-kev"])
    held = {h.source.name: h for h in ks.stored(conn)}["cisa-kev"]
    assert (held.source, held.own, held.enabled, held.enabled_by) == (kev, False, True, "seed")
    ks.put(conn, _own(), by="ada")
    with pytest.raises(ks.SourceError, match="is on no list to go back to"):
        ks.reset(conn, "ours", by="ada")


def test_a_person_adds_a_source_of_their_own_after_the_seeds_and_removes_it(
    conn: Connection, file: Path
) -> None:
    ks.ensure(conn)
    (ours,), _ = ks.read_file(file)
    assert ks.put(conn, ours, by="ada") == "added"
    held = {h.source.name: h for h in ks.stored(conn)}
    assert (held["ours"].came_from, held["ours"].own, held["ours"].position) == ("person", True, 21)
    assert ks.ensure(conn) == NOTHING
    assert {h.source.name: h for h in ks.stored(conn)}["ours"].enabled
    assert ks.remove(conn, "ours", by="ada") and not ks.remove(conn, "ours", by="ada")
    assert _log(conn)[-2:] == [("ours", "added", "ada"), ("ours", "removed", "ada")]
    # One of the shipped list would come back: it is disabled, not removed.
    with pytest.raises(ks.SourceError, match="would come back with the next fill: disable it"):
        ks.remove(conn, "capec", by="ada")
    with pytest.raises(ks.SourceError, match="no source is named 'nothing'"):
        ks.enable(conn, "nothing", True, by="ada")


def test_a_persons_source_is_checked_when_it_is_written(conn: Connection, file: Path) -> None:
    """A slip in one source must not make the whole list unreadable."""
    ks.ensure(conn)
    (ours,), _ = ks.read_file(file)
    cases = [
        (
            ours.model_copy(update={"asserts": ["security.uses", "security.invented"]}),
            "not security.invented",
        ),
        (
            ours.model_copy(update={"provider": "cisa", "dataset_id": "kev"}),
            "stands for cisa/kev, as 'cisa-kev' does",
        ),
        (ours.model_copy(update={"reader": "stx"}), "no reader 'stx'; there are"),
        (
            ours.model_copy(update={"name": sorted(ks._code()[1])[0]}),
            "a module declares a dataset of this name",
        ),
    ]
    for source, why in cases:
        with pytest.raises(ks.SourceError, match=why):
            ks.put(conn, source, by="ada")
    assert len(ks.stored(conn)) == 20 and len(_log(conn)) == 20
    # The shipped one disabled, a mirror of its dataset is taken.
    ks.enable(conn, "cisa-kev", False, by="ada")
    assert (
        ks.put(conn, ours.model_copy(update={"provider": "cisa", "dataset_id": "kev"}), by="ada")
        == "added"
    )
    with pytest.raises(ks.SourceError, match="stands for cisa/kev"):
        ks.enable(conn, "cisa-kev", True, by="ada")
    # A module of one's own brings the type, and then the source may assert it.
    from tests.unit.podcast_scraper.test_ontology import SHOP

    ontology.ensure(conn)
    ontology.load(conn, ontology.parse(SHOP), by="ada")
    assert ks.put(conn, _own(name="shop", asserts=["shop.sells"]), by="ada") == "added"


def test_a_build_that_ships_what_a_person_already_added_does_not_stop_the_fill(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    ks.ensure(conn)
    ks.put(conn, _own(provider="test", dataset_id="feed"), by="ada")
    shipped_now = _own(name="test-feed", provider="test", dataset_id="feed", about="Shipped.")
    _seeded(monkeypatch, lambda shipped: [*shipped, shipped_now])
    said = ks.ensure(conn)
    assert said == {
        **NOTHING,
        "added": ["test-feed"],
        "disabled": ["test-feed"],
        "clash": ["test-feed"],
    }
    held = {h.source.name: h for h in ks.stored(conn)}
    assert held["ours"].enabled and not held["test-feed"].enabled
    # The person lets go of theirs: the shipped one takes over at the next fill.
    ks.enable(conn, "ours", False, by="ada")
    assert ks.ensure(conn)["enabled"] == ["test-feed"]


@pytest.mark.parametrize(
    "given",
    [
        {"headers": {"Authorization": "Bearer abc123"}},
        {"headers": {"Authorization": "token abc123"}},
        {"headers": {"Authorization": "abc123"}},
        {"headers": {"apiKey": "abc123"}},
        {"headers": {"Authorization": "Bearer abc123 ${TOKEN}"}},
        {"url": "https://user:abc123@intel.example.org/bundle.json"},
        {"url": "https://intel.example.org/bundle.json?apiKey=abc123"},
        {"landing_url": "https://intel.example.org/?access_token=abc123"},
    ],
)
def test_a_key_is_refused_wherever_it_is_written_and_the_refusal_does_not_repeat_it(
    given: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(ValueError) as refused:
        _own(**given)
    assert "abc123" not in str(refused.value)
    # Through a file too: what the command prints is this text.
    path = tmp_path / "keyed.yaml"
    path.write_text(json.dumps({"sources": [{**_own().model_dump(mode="json"), **given}]}), "utf-8")
    with pytest.raises(ks.SourceError) as refused_file:
        ks.read_file(path)
    assert "abc123" not in str(refused_file.value) and "sources.0" in str(refused_file.value)


def test_a_key_is_never_stored_and_a_plain_header_may_be(conn: Connection, file: Path) -> None:
    ks.ensure(conn)
    (ours,), _ = ks.read_file(file)
    asked = ours.model_copy(
        update={"headers": {**ours.headers, "Accept": "application/taxii+json;version=2.1"}}
    )
    ks.put(conn, ks.Source.model_validate(asked.model_dump()), by="ada")
    stored = [h for h in conn.execute(select(t.knowledge_sources.c.headers)).scalars() if h]
    assert stored == [
        {
            "Authorization": "Bearer ${OUR_INTEL_TOKEN}",
            "Accept": "application/taxii+json;version=2.1",
        }
    ]
    log = t.knowledge_source_changes
    (logged,) = conn.execute(select(log.c.after).where(log.c.name == "ours")).scalars().all()
    assert logged["headers"] == stored[0]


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


def test_the_platform_reads_the_list_from_the_database(
    conn: Connection, file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import engines

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine(conn))
    # Not filled yet: what it would be filled from.
    assert len(ks.listed()) == 20
    ks.ensure(conn, file)
    ks.enable(conn, "attack-ics", False, by="ada")
    monkeypatch.delenv(ks.ENV_SOURCES, raising=False)
    names = [s.name for s in ks.listed()]
    assert names[-1] == "ours" and len(names) == 19
    assert "capec" not in names and "attack-ics" not in names
    # The file named in the environment is what a fill reads, not what the platform reads.
    monkeypatch.setenv(ks.ENV_SOURCES, str(file.with_name("gone.yaml")))
    assert [s.name for s in ks.listed()] == names

    # Every source disabled is an empty list, not the shipped one.
    for name in names:
        ks.enable(conn, name, False, by="ada")
    assert ks.listed() == []

    class Broken:
        def connect(self) -> None:
            raise RuntimeError("the database went away")

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: Broken())
    with pytest.raises(ks.SourceError, match="was not read from the database: the database went"):
        ks.listed()


# --- Through the command line, with real commits. ---


@pytest.fixture
def committed(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:  # noqa: F811
    monkeypatch.delenv(ks.ENV_SOURCES, raising=False)
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
    monkeypatch.setattr("podcast_scraper.db.engines.corpus_ro_engine", lambda: engine)

    def empty() -> None:
        with engine.begin() as c:
            _empty(c)
        ontology.forget()

    empty()
    try:
        yield engine
    finally:
        empty()
        engine.dispose()


def test_the_commands_show_fill_load_enable_disable_remove_and_reset(
    committed: Any, capsys: pytest.CaptureFixture[str], file: Path
) -> None:
    log = logging.getLogger("test")

    def run(*argv: str) -> tuple[int, Any, str]:
        code = run_knowledge_cli(parse_knowledge_argv(["sources", *argv]), log)
        said = capsys.readouterr()
        return code, json.loads(said.out) if said.out.strip() else None, said.err

    code, out, err = run("show")
    assert (code, out) == (0, []) and "holds no sources yet" in err
    assert run("load", str(file))[0] == 2 and run("disable", "capec")[0] == 2
    # A person's first command on an empty list fills it first: the shipped ones are there.
    code, out, _ = run("load", str(file), "--by", "ada")
    assert code == 0 and out == {"capec": "disabled", "ours": "added"}
    assert [s.name for s in ks.listed()][-1] == "ours" and len(ks.listed()) == 20
    assert run("fill")[1] == NOTHING
    shown = run("show")[1]
    assert len(shown) == 21 and shown[0]["name"] == "attack-enterprise"
    assert (shown[0]["came_from"], shown[0]["enabled_by"]) == ("shipped", "seed")
    capec = next(r for r in shown if r["name"] == "capec")
    assert (capec["enabled"], capec["enabled_by"], capec["changed_by"]) == (False, "person", "ada")
    assert "headers" not in shown[0]
    assert run("enable", "capec", "--by", "ada")[1] == {"source": "capec", "changed": True}
    assert run("disable", "ours", "--by", "ada")[1] == {"source": "ours", "changed": True}
    assert "ours" not in [s.name for s in ks.listed()]
    assert run("reset", "capec", "--by", "ada")[1]["enabled"] == []
    assert run("remove", "ours", "--by", "ada")[1] == {"source": "ours", "removed": True}
    code, _, err = run("remove", "capec", "--by", "ada")
    assert code == 1 and "disable it instead" in err
    code, _, err = run("load", str(file.with_name("none.yaml")), "--by", "ada")
    assert code == 1 and err.startswith("refused, nothing was written:")
    # A file that does not read says which field and why, and never what was written in it.
    file.write_text(OURS.replace("${OUR_INTEL_TOKEN}", "abc123"), "utf-8")
    code, _, err = run("load", str(file), "--by", "ada")
    assert code == 1 and "headers" in err and "named as ${VARIABLE}" in err and "abc123" not in err
    # `defaults: false` does without every shipped one.
    file.write_text("defaults: false\n" + OURS.replace("without: [capec]\n", ""), "utf-8")
    code, out, _ = run("load", str(file), "--by", "ada")
    assert code == 0 and len(out) == 21 and out["ours"] == "added"
    assert [s.name for s in ks.listed()] == ["ours"]
    with committed.connect() as c:
        whats = [w for _, w, _ in _log(c)]
    assert whats.count("added") == 22 and whats.count("removed") == 1
    assert whats.count("disabled") == 1 + 1 + 20 and whats.count("enabled") == 1


def test_a_command_that_writes_fills_the_list_first_and_reads_it_from_the_database(
    committed: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    log = logging.getLogger("test")
    assert run_knowledge_cli(parse_knowledge_argv(["undo", "test/nothing"]), log) == 1
    with committed.connect() as c:
        assert len(ks.stored(c)) == 20 and len(ontology.stored(c)) == 4
    capsys.readouterr()
    with committed.begin() as c:
        ks.enable(c, "capec", False, by="ada")
    assert run_knowledge_cli(parse_knowledge_argv(["known"]), log) == 0
    names = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert "capec" not in names and "cisa-kev" in names
