"""Keeping published datasets up to date: finding CISA's advisories, the job, and the worker."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker, knowledge_refresh as kr, security_knowledge as sk
from podcast_scraper.db import knowledge_store as store
from podcast_scraper.db.schema import dataset_releases, datasets
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.extensions import use_extensions
from podcast_scraper.knowledge_data import DatasetSpec, Reader, Release, Thing, UnreadableDataset
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

LIST = DatasetSpec("cisa", "advisories", "A", "https://www.cisa.gov/list.xml", "", "L", "", "C")
PAGE = "https://www.cisa.gov/news-events/cybersecurity-advisories/"


def _item(number: str, title: str = "T") -> str:
    return f"<item><title>{title}</title><link>{PAGE}{number}</link></item>"


def _site(pages: dict[str, str], feed: str) -> Any:
    def fetch(address: str) -> bytes:
        if address == LIST.url:
            return feed.encode()
        return pages[address.removeprefix(PAGE)].encode()

    return fetch


def test_advisories_with_a_stix_file_are_found_and_the_corrected_one_holds() -> None:
    feed = _item("aa26-001a", "Ants &amp; Bees") + _item("aa26-002a") + _item("ics-3")
    old, new = (
        '<a href="/sites/default/files/2026-%s/AA26-001A.stix_.json">' % m for m in ("04", "07")
    )
    found = sk.cisa_advisories(_site({"aa26-001a": new + old, "aa26-002a": "no file"}, feed), LIST)
    assert list(found) == ["cisa-aa26-001a"]
    spec = found["cisa-aa26-001a"]
    assert spec.url == "https://www.cisa.gov/sites/default/files/2026-07/AA26-001A.stix_.json"
    assert (spec.title, spec.dataset_id) == ("AA26-001A Ants & Bees", "aa26-001a")
    assert spec.refresh


def test_only_a_file_on_cisas_own_site_is_taken() -> None:
    bad = '<a href="https://evil.test/sites/default/files/2026-07/x.stix.json">'
    assert sk.cisa_advisories(_site({"aa26-001a": bad}, _item("aa26-001a")), LIST) == {}


def test_a_list_that_changed_its_form_is_an_error_and_not_an_empty_list() -> None:
    with pytest.raises(UnreadableDataset, match="lists no advisory"):
        sk.cisa_advisories(_site({}, "<html>moved</html>"), LIST)


def test_what_is_kept_up_to_date_and_what_is_not() -> None:
    kept = {name for name, (_reader, spec) in kr.known().items() if spec.refresh}
    assert {"attack-enterprise", "attack-ics", "attack-mobile", "atlas", "capec"} <= kept
    assert "cisa-kev" in kept and not any(name.startswith("example") for name in kept)


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:  # noqa: F811
    made = create_engine(normalize_url(url))
    yield made
    with made.begin() as conn:
        for table in ("reference_things", "dataset_releases", "datasets", "dataset_show_changes"):
            conn.exec_driver_sql(f"TRUNCATE corpus.{table} CASCADE")
    made.dispose()
    _empty_corpus(url)


def _spec(name: str, refresh: bool = True) -> DatasetSpec:
    where = f"https://x.test/{name}"
    return DatasetSpec("test", name, name, where, where, "L", "", "C", refresh=refresh)


def _read(raw: bytes) -> Release:
    keys = json.loads(raw)
    things = tuple(Thing(key=k, scheme="t", kind="product", label=k) for k in keys)
    return Release("v", None, things, ())


def _known(monkeypatch: pytest.MonkeyPatch, discover: Any = None) -> None:
    reader, specs = Reader(_read), [_spec("a"), _spec("b"), _spec("still", refresh=False)]
    out = {s.dataset_id: (reader, s) for s in specs}
    if discover is not None:
        out["list"] = (Reader(_read, discover=discover), _spec("list"))
    monkeypatch.setattr(kr, "known", lambda: out)


def test_one_that_fails_leaves_the_others_loaded(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _known(monkeypatch, lambda _fetch, _list: {"new": _spec("new")})
    files = {"a": b'["x"]', "b": b"broken", "new": b'["y"]'}
    said: list[tuple[Any, ...]] = []

    def fetching(address: str) -> bytes:
        return files[address.rpartition("/")[2]]

    first = kr.refresh(engine, fetching=fetching, outcome=lambda *a: said.append(a))
    assert first.datasets == {"test/a": "loaded", "test/new": "loaded"}
    assert list(first.failed) == ["test/b"]
    assert [s[:2] for s in said] == [
        ("test/a", "loaded"),
        ("test/b", "failed"),
        ("test/new", "loaded"),
    ]
    files["b"] = b'["z"]'
    second = kr.refresh(engine, fetching=fetching)
    assert second.failed == {}
    assert second.datasets == {"test/a": "unchanged", "test/b": "loaded", "test/new": "unchanged"}
    with engine.connect() as conn:
        shown = conn.execute(select(datasets.c.dataset_id, datasets.c.show)).all()
        assert {tuple(r) for r in shown} == {(n, "to_verify") for n in ("a", "b", "new")}
        assert len(conn.execute(select(dataset_releases.c.ordinal)).all()) == 3


def test_agreed_sources_are_shown_as_they_come_in_and_a_no_stands(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _known(monkeypatch)
    monkeypatch.setenv(kr.ENV_SHOW, "agreed by the operator, 2026-12-30")
    assert kr.refresh(engine, fetching=lambda _address: b"[]").shown == ["test/a", "test/b"]
    with engine.begin() as conn:
        rows = conn.execute(select(datasets.c.show, datasets.c.show_basis, datasets.c.licence))
        assert {tuple(r) for r in rows} == {("yes", "agreed by the operator, 2026-12-30", "L")}
        store.set_show(conn, "test", "a", by="ann", show="no")
    assert kr.refresh(engine, fetching=lambda _address: b'["x"]').shown == []
    with engine.connect() as conn:
        shown = conn.execute(select(datasets.c.dataset_id, datasets.c.show)).all()
        assert {tuple(r) for r in shown} == {("a", "no"), ("b", "yes")}


def test_an_event_matters_for_as_long_as_its_source_says() -> None:
    spec = replace(_spec("a"), matters_days=10)
    seen = {"known_on": "2026-01-01", "seen_until": "2026-01-05"}
    event, month, land = (
        Thing("e", "t", "event.disaster", "E", seen),
        Thing("m", "t", "event.disaster", "M", {"known_on": "2026-01"}),
        Thing("l", "t", "country", "L", {"known_on": "2026-01-01"}),
    )
    release = Release("v", None, (event, month, land), ())
    got = kr.dated(release, spec).things
    assert got[0].props["matters_until"] == "2026-01-15" and got[1:] == (month, land)
    assert kr.dated(release, _spec("a")) is release


def test_a_publishers_page_that_fails_does_not_stop_the_rest(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def discover(_fetch: Any, _list: Any) -> Any:
        raise UnreadableDataset("page moved")

    _known(monkeypatch, discover)
    report = kr.refresh(engine, fetching=lambda _address: b"[]")
    assert report.failed == {"test/list": "page moved"}
    assert report.datasets == {"test/a": "loaded", "test/b": "loaded"}


def _schedule(path: Path, text: str) -> Path:
    file = path / "jobs.yaml"
    file.write_text(text)
    return file


@pytest.mark.parametrize(
    "text, there",
    [
        ("data_jobs:\n  - {name: k, cron: '0 5 * * *', kind: knowledge}\n", True),
        ("data_jobs:\n  - {name: k, cron: '0 5 * * *', kind: other}\n", False),
        ("data_jobs: []\n", False),
        ("- a\n", False),
        ("a: [\n", False),
        ("", False),
    ],
)
def test_the_worker_has_the_job_only_when_its_schedule_names_it(
    tmp_path: Path, text: str, there: bool
) -> None:
    found = jobs_worker._built_in(_schedule(tmp_path, text))
    assert found == ({"knowledge": kr.JOB} if there else {})
    assert jobs_worker._built_in(tmp_path / "none.yaml") == {}


def test_the_job_fails_as_one_and_says_what_was_not_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    report = kr.RefreshReport({"a": "loaded", "c": "unchanged"}, {"b": "gone"})
    monkeypatch.setattr(kr, "refresh", lambda *_a, **_k: report)
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: None)
    counts: list[Any] = []
    run: Any = SimpleNamespace(outcome=None, record=counts.append)
    with use_extensions([]), pytest.raises(RuntimeError, match="1 not loaded: b"):
        kr.JOB.run(run)
    assert counts == [{"loaded": 1, "unchanged": 1, "failed": 1}] and kr.JOB.writes_corpus
