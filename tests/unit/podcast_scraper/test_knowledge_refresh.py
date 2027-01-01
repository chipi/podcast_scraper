"""Keeping published datasets up to date: finding CISA's advisories, the job, and the worker."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker, knowledge_refresh as kr
from podcast_scraper.db import knowledge, knowledge_store as store, leases
from podcast_scraper.db.schema import assertions, dataset_releases, datasets
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.extensions import use_extensions
from podcast_scraper.knowledge_data import (
    DatasetSpec,
    Entity,
    Reader,
    Relationship,
    Release,
    UnreadableDataset,
)
from podcast_scraper.modules.security import readers as sk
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
        for table in (
            "dataset_entities",
            "dataset_releases",
            "datasets",
            "dataset_show_changes",
            "entity_same",
        ):
            conn.exec_driver_sql(f"TRUNCATE corpus.{table} CASCADE")
    made.dispose()
    _empty_corpus(url)


def _spec(name: str, refresh: bool = True) -> DatasetSpec:
    where = f"https://x.test/{name}"
    return DatasetSpec("test", name, name, where, where, "L", "", "C", refresh=refresh)


def _read(raw: bytes) -> Release:
    keys = json.loads(raw)
    things = tuple(Entity(key=k, scheme="t", entity_type="product", label=k) for k in keys)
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


def test_a_run_ends_by_storing_which_entities_are_one(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def groups(scheme: str) -> Reader:
        def read(raw: bytes) -> Release:
            names = json.loads(raw)
            made = (
                Entity(key=n, scheme=scheme, entity_type="security.group", label=n) for n in names
            )
            return Release("v", None, tuple(made), ())

        return Reader(read)

    out = {"a": (groups("one"), _spec("a")), "b": (groups("two"), _spec("b"))}
    monkeypatch.setattr(kr, "known", lambda: out)
    monkeypatch.setenv(kr.ENV_SHOW, "agreed by ann")
    first = kr.refresh(engine, fetching=lambda _address: b'["Turla", "Sandworm"]')
    assert first.failed == {} and first.as_dict()["same"] == first.same
    assert (first.same["sets"], first.same["entities_in_them"]) == (2, 4)
    with engine.connect() as conn:
        (found,) = knowledge.find(conn, "turla")
        # The first source in the list is the one whose entity is shown.
        assert (found["id"], found["datasets"]) == ("object:one:Turla", ["a", "b"])
    again = kr.refresh(engine, fetching=lambda _address: b'["Turla", "Sandworm"]')
    assert (again.same["newly_joined"], again.same["no_longer_joined"]) == (0, 0)


def test_agreeing_to_all_shows_every_source_and_reports_what_its_terms_note(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """How the data is used is for whoever runs the platform to decide: a source whose terms do not
    allow commercial use is loaded and shown as the others, and the run says what to read."""
    reader, note = Reader(_read), "commercial use is not allowed"
    out = {"open": (reader, _spec("a")), "closed": (reader, replace(_spec("b"), terms_note=note))}
    monkeypatch.setattr(kr, "known", lambda: out)
    monkeypatch.setenv(kr.ENV_SHOW, "agreed by ann")
    first = kr.refresh(engine, fetching=lambda _address: b"[]")
    assert first.shown == ["test/a", "test/b"] and first.failed == {}
    assert first.terms_notes == {"test/b": note}
    assert kr.refresh(engine, fetching=lambda _address: b'["x"]').terms_notes == {}


def test_a_key_goes_to_the_sources_own_host_and_to_no_other() -> None:
    asked: list[tuple[str, Any]] = []

    def gather(fetch: Any, spec: DatasetSpec) -> bytes:
        for where in (spec.url, "https://X.test/more", "https://other.test/scores"):
            fetch(where)
        return fetch("https://other.test/own", {"Accept": "text/csv"})

    def fetching(address: str, headers: Any = None) -> bytes:
        asked.append((address, headers))
        return b""

    spec = replace(_spec("a"), headers={"Authorization": "Bearer k"})
    kr.fetched(Reader(_read, gather=gather), spec, fetching)
    key = {"Authorization": "Bearer k"}
    assert [h for _where, h in asked] == [key, key, None, {"Accept": "text/csv"}]


def test_no_more_than_the_limit_is_read_of_a_file(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    read, closed = [], []

    def pieces(chunk_size: int) -> Iterator[bytes]:
        for _ in range(10):
            read.append(chunk_size)
            yield b"x" * 4

    answer = SimpleNamespace(iter_bytes=pieces, close=lambda: closed.append(True))
    monkeypatch.setattr("podcast_scraper.rss.downloader.fetch_url", lambda *_a, **_k: answer)
    monkeypatch.setattr(kr, "MAX_BYTES", 10)
    with pytest.raises(UnreadableDataset, match="larger than 10 bytes"):
        kr.fetch("https://x.test/big")
    assert len(read) == 3 and closed == [True]
    monkeypatch.setattr(kr, "MAX_BYTES", 40)
    assert kr.fetch("https://x.test/small") == b"x" * 40 and closed == [True, True]
    monkeypatch.setattr("podcast_scraper.rss.downloader.fetch_url", lambda *_a, **_k: None)
    with pytest.raises(UnreadableDataset, match="could not be fetched"):
        kr.fetch("https://x.test/none")


def test_a_packed_file_is_not_unpacked_past_its_limit() -> None:
    import gzip

    from podcast_scraper.knowledge_data import gunzip

    packed = gzip.compress(b"0" * 100_000)
    assert len(packed) < 1_000 and gunzip(packed, 100_000) == b"0" * 100_000
    with pytest.raises(UnreadableDataset, match="more than 99999 bytes"):
        gunzip(packed, 99_999)
    with pytest.raises(UnreadableDataset, match="not a gzip file"):
        gunzip(b"plain", 10)


def test_an_event_matters_for_as_long_as_its_source_says() -> None:
    spec = replace(_spec("a"), matters_days=10)
    seen = {"known_on": "2026-01-01", "seen_until": "2026-01-05"}
    event, month, land = (
        Entity("e", "t", "event.disaster", "E", seen),
        Entity("m", "t", "event.disaster", "M", {"known_on": "2026-01"}),
        Entity("l", "t", "country", "L", {"known_on": "2026-01-01"}),
    )
    release = Release("v", None, (event, month, land), ())
    got = kr.dated(release, spec).entities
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
    assert counts == [{"loaded": 1, "unchanged": 1, "failed": 1}]
    assert kr.JOB.writes_corpus


def test_a_dataset_found_on_a_publishers_list_asserts_what_the_listed_source_may(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list is where a source's authority is declared: what is found on it has no other."""

    def read(raw: bytes) -> Release:
        things = tuple(Entity(key=k, scheme="t", entity_type="product", label=k) for k in "xy")
        return Release("v", None, things, (Relationship("x>y", "replaced_by", "x", "y"),))

    def found(_fetch: Any, _list: Any) -> dict[str, DatasetSpec]:
        return {"new": replace(_spec("new"), authority="curator")}

    def stored() -> int:
        with engine.connect() as conn:
            now = select(assertions.c.claim_id).where(assertions.c.until_ordinal.is_(None))
            return len(conn.execute(now).all())

    for listed, held in (
        (replace(_spec("list"), authority="curator"), 1),
        (replace(_spec("list"), authority="curator", asserts=frozenset({"kind_of"})), 0),
        (_spec("list"), 0),
    ):
        monkeypatch.setattr(kr, "known", lambda: {"list": (Reader(read, discover=found), listed)})
        assert kr.refresh(engine, fetching=lambda _address: b"[]").failed == {}
        assert stored() == held, listed


def test_a_refresh_holds_the_corpus_with_others_and_is_refused_while_one_holds_it_alone(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A migration takes the corpus alone. While it does, nothing is fetched or loaded; while a
    refresh runs, a migration is refused; and afterwards the refresh holds nothing."""
    _known(monkeypatch)
    alone = [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)]
    leases.acquire(engine, alone, "a-migration")
    asked: list[str] = []

    def fetching(address: str) -> bytes:
        asked.append(address)
        # While the refresh runs, the corpus cannot be taken alone.
        with pytest.raises(leases.LeaseRefused):
            leases.acquire(engine, alone, "another-migration")
        return b'["x"]'

    try:
        with pytest.raises(leases.LeaseRefused):
            kr.refresh(engine, fetching=fetching)
        assert asked == []
    finally:
        leases.release(engine, "a-migration")
    assert kr.refresh(engine, fetching=fetching).failed == {} and len(asked) == 2
    with engine.connect() as conn:
        held = conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one()
    assert held == 0


def test_a_key_is_sent_to_the_sources_own_address_only_and_a_redirect_elsewhere_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = replace(_spec("s"), url="https://x.test/s", headers={"X-Key": "secret"})
    sent: list[tuple[str, Any]] = []

    def fetching(address: str, headers: Any = None) -> bytes:
        sent.append((address, headers))
        return b"[]"

    def gather(ask: Any, _spec: Any) -> bytes:
        for address in (
            "https://x.test/a",
            "http://x.test/a",
            "https://x.test:8443/a",
            "https://other.test/a",
        ):
            ask(address)
        return b"[]"

    kr.fetched(Reader(_read, gather=gather), spec, fetching)
    assert sent == [
        ("https://x.test/a", {"X-Key": "secret"}),
        # Not in the clear, not to another port, not to another host.
        ("http://x.test/a", None),
        ("https://x.test:8443/a", None),
        ("https://other.test/a", None),
    ]

    class Answer:
        def __init__(self) -> None:
            self.closed = False
            self.where = "https://elsewhere.test/s"

        def __getattr__(self, name: str) -> Any:
            if name == "url":
                return self.where
            raise AttributeError(name)

        def close(self) -> None:
            self.closed = True

    answer = Answer()
    monkeypatch.setattr("podcast_scraper.rss.downloader.fetch_url", lambda *a, **k: answer)
    with pytest.raises(UnreadableDataset, match="sent us on to elsewhere.test"):
        kr.fetch("https://x.test/s", {"X-Key": "secret"})
    assert answer.closed
