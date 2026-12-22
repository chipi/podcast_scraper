"""Publish and unpublish a show (RFC-138 §5): ``PUT /api/feeds/audience`` changes the spec entry,
its source row and items, and moves the catalog token, so the catalog read after it answers with
the new audience, with no restart and no cache cleared by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, update

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.schema import content_items, sources
from podcast_scraper.db.settings import (
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
    normalize_url,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

_FEED = "https://audience-route.example/feed.xml"


@pytest.fixture
def rows(url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:  # noqa: F811
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    engine = create_engine(normalize_url(url))
    doc = {
        "feed": {"feed_id": generate_feed_id(_FEED), "title": "Show"},
        "episode": {"episode_id": "aud-route-e1", "title": "E1", "published_date": "2024-01-02"},
    }
    with engine.begin() as conn:
        source_id = ensure_source(conn, doc)
        upsert_item(conn, doc, source_id, metadata_relpath="feeds/show/run/e1.metadata.json")
        conn.execute(update(sources).values(audience="review"))
        conn.execute(update(content_items).values(audience="review"))
    engine.dispose()
    (tmp_path / "feeds.spec.yaml").write_text(
        f"feeds:\n  - url: {_FEED}\n    audience: review\n", encoding="utf-8"
    )
    yield tmp_path
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)


def _shown(root: Path, viewer: Viewer) -> list[str]:
    """The catalog as the API reads it (``corpus_rows_settled``: no fixture import over the rows
    seeded here), waiting for the rebuild a moved token starts (``fresh``)."""
    from tests._corpus_rows import corpus_rows_settled

    with corpus_rows_settled(), perf_cache.fresh():
        return [r.episode_id or "" for r in catalog_cache.cached_catalog(root, viewer=viewer)]


def _put(root: Path, audience: str, url: str = _FEED) -> object:  # noqa: F811
    client = TestClient(create_app(root, static_dir=False, enable_feeds_api=True))
    return client.put(
        "/api/feeds/audience", params={"path": str(root), "url": url}, json={"audience": audience}
    )


def test_publish_shows_the_show_to_the_public_on_the_next_read(rows: Path) -> None:
    assert _shown(rows, Viewer.PUBLIC) == [] and _shown(rows, Viewer.ADMIN) == ["aud-route-e1"]
    token = catalog_cache._read_token()
    answer = _put(rows, "public")
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body["before"], body["after"], body["items"], body["revision_bumped"]) == (
        "review",
        "public",
        1,
        True,
    )
    assert catalog_cache._read_token() != token
    assert _shown(rows, Viewer.PUBLIC) == ["aud-route-e1"]
    assert "audience: public" in (rows / "feeds.spec.yaml").read_text(encoding="utf-8")


def test_unpublish_hides_the_show_from_the_public_again(rows: Path) -> None:
    assert _put(rows, "public").status_code == 200
    assert _shown(rows, Viewer.PUBLIC) == ["aud-route-e1"]
    assert _put(rows, "review").status_code == 200
    assert _shown(rows, Viewer.PUBLIC) == [] and _shown(rows, Viewer.ADMIN) == ["aud-route-e1"]


def test_an_unknown_feed_is_a_404_and_changes_nothing(rows: Path) -> None:
    before = (rows / "feeds.spec.yaml").read_text(encoding="utf-8")
    assert _put(rows, "public", url="https://other.example/feed.xml").status_code == 404
    assert (rows / "feeds.spec.yaml").read_text(encoding="utf-8") == before
    assert _shown(rows, Viewer.PUBLIC) == []


def test_the_file_is_put_back_when_the_rows_do_not_commit(
    rows: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.upgrade import rows as upgrade_rows

    before = (rows / "feeds.spec.yaml").read_text(encoding="utf-8")

    def broken(conn: object) -> bool:
        raise RuntimeError("revision table locked")

    monkeypatch.setattr(upgrade_rows, "bump_corpus_revision", broken)
    with pytest.raises(RuntimeError):
        _put(rows, "public")
    assert (rows / "feeds.spec.yaml").read_text(encoding="utf-8") == before
    assert _shown(rows, Viewer.PUBLIC) == []


def test_the_feed_list_write_refuses_to_change_a_stated_audience(rows: Path) -> None:
    client = TestClient(create_app(rows, static_dir=False, enable_feeds_api=True))
    answer = client.put(
        "/api/feeds",
        params={"path": str(rows)},
        json={"feeds": [{"url": _FEED, "audience": "public"}]},
    )
    assert answer.status_code == 409 and "/api/feeds/audience" in answer.text
    assert "audience: review" in (rows / "feeds.spec.yaml").read_text(encoding="utf-8")


_UNSTATED = "https://unstated.example/feed.xml"


def _put_list(root: Path, feeds: list[object]) -> object:
    client = TestClient(create_app(root, static_dir=False, enable_feeds_api=True))
    return client.put("/api/feeds", params={"path": str(root)}, json={"feeds": feeds})


def test_the_feed_list_write_works_on_a_spec_not_yet_stamped(rows: Path) -> None:
    """Prod's spec before its stamp (walk finding 7): an add keeps the unstated entry unstated."""
    spec = rows / "feeds.spec.yaml"
    spec.write_text(
        f"feeds:\n  - {_UNSTATED}\n  - url: {_FEED}\n    audience: review\n", encoding="utf-8"
    )
    added = {"url": "https://added.example/feed.xml", "audience": "review"}
    answer = _put_list(rows, [_UNSTATED, {"url": _FEED, "audience": "review"}, added])
    assert answer.status_code == 200, answer.text
    entries = {
        (e if isinstance(e, str) else e["url"]): (None if isinstance(e, str) else e.get("audience"))
        for e in yaml.safe_load(spec.read_text(encoding="utf-8"))["feeds"]
    }
    assert entries == {_UNSTATED: None, _FEED: "review", added["url"]: "review"}


def test_the_feed_list_write_refuses_to_drop_a_stated_audience(rows: Path) -> None:
    before = (rows / "feeds.spec.yaml").read_text(encoding="utf-8")
    answer = _put_list(rows, [_FEED])
    assert answer.status_code == 400 and "stated audience" in answer.text
    assert (rows / "feeds.spec.yaml").read_text(encoding="utf-8") == before


def test_the_feed_list_write_cannot_publish_by_removing_and_adding_again(rows: Path) -> None:
    """Publishing goes only through the audience route (the operator, 2026-12-11): a review show
    removed in one write is refused when the next adds it back as public."""
    assert _put_list(rows, []).status_code == 200
    answer = _put_list(rows, [{"url": _FEED, "audience": "public"}])
    assert answer.status_code == 409 and "/api/feeds/audience" in answer.text
    assert _FEED not in (rows / "feeds.spec.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("stored", ["", "  - https://audience-route.example/feed.xml\n"])
def test_the_feed_list_write_cannot_state_public_for_a_new_or_unstated_entry(
    rows: Path, stored: str
) -> None:
    spec = rows / "feeds.spec.yaml"
    spec.write_text("feeds:\n" + (stored or "  []\n"), encoding="utf-8")
    before = spec.read_text(encoding="utf-8")
    answer = _put_list(rows, [{"url": _FEED, "audience": "public"}])
    assert answer.status_code == 409 and "/api/feeds/audience" in answer.text
    assert spec.read_text(encoding="utf-8") == before


def test_the_feed_list_write_keeps_a_public_entry_public(rows: Path) -> None:
    spec = rows / "feeds.spec.yaml"
    spec.write_text(f"feeds:\n  - url: {_FEED}\n    audience: public\n", encoding="utf-8")
    extra = {"url": "https://added.example/feed.xml", "audience": "review"}
    answer = _put_list(rows, [{"url": _FEED, "audience": "public"}, extra])
    assert answer.status_code == 200, answer.text


def test_the_audience_route_reads_the_source_row_it_moves(
    rows: Path, url: str  # noqa: F811
) -> None:
    assert _put(rows, "public").status_code == 200
    engine = create_engine(normalize_url(url))
    with engine.connect() as conn:
        assert conn.execute(select(sources.c.audience)).scalars().all() == ["public"]
    engine.dispose()


def test_a_publish_rebuilds_the_projections_and_a_no_op_does_not(
    rows: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The counts are over public shows (RFC-138 §4): a publish changes them."""
    from podcast_scraper.db import projections

    built: list[int] = []

    def after_batch() -> str:
        built.append(1)
        return "published"

    monkeypatch.setattr(projections, "after_batch", after_batch)
    assert _put(rows, "public").status_code == 200
    assert built == [1]
    assert _put(rows, "public").status_code == 200
    assert built == [1]


def test_a_refused_projections_build_is_a_warning_naming_the_feed(
    rows: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from podcast_scraper.db import projections
    from podcast_scraper.server.routes import feed_audience

    monkeypatch.setattr(feed_audience, "_RETRY_WAITS", (0.0, 0.0), raising=False)
    monkeypatch.setattr(projections, "after_batch", lambda: "lease_refused")
    with caplog.at_level("WARNING"):
        assert _put(rows, "public").status_code == 200
    assert any(
        r.levelname == "WARNING" and _FEED in r.getMessage() and "lease_refused" in r.getMessage()
        for r in caplog.records
    )


def test_flips_under_a_held_lease_end_with_the_last_flip_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Five flips 3 s apart (the rehearsal): the first build held the lease, the next four were
    refused and never ran, so the counts missed the last flip until the next batch (batch 4 item
    43). The flips now coalesce: one build after the lease frees, over the final state."""
    import threading

    from podcast_scraper.db import projections
    from podcast_scraper.server.routes import feed_audience

    monkeypatch.setattr(feed_audience, "_RETRY_WAITS", (0.0,), raising=False)
    state = {"flips": 0}
    lease = threading.Lock()
    first_build_holds = threading.Event()
    release = threading.Event()
    built: list[int] = []

    def after_batch() -> str:
        if not lease.acquire(blocking=False):
            return "lease_refused"
        try:
            seen = state["flips"]  # a build reads its inputs when it starts
            if not built and not first_build_holds.is_set():
                first_build_holds.set()
                release.wait(10)
            built.append(seen)
            return "published"
        finally:
            lease.release()

    monkeypatch.setattr(projections, "after_batch", after_batch)
    workers = []
    for flip in range(1, 6):
        state["flips"] = flip
        t = threading.Thread(
            target=feed_audience._rebuild_projections,
            args=(_FEED, "public" if flip % 2 else "review"),
        )
        t.start()
        workers.append(t)
        if flip == 1:
            assert first_build_holds.wait(10)
    release.set()
    for t in workers:
        t.join(10)
    assert built[0] == 1
    assert built[-1] == 5, f"the last flip was never built: {built}"
    assert len(built) <= 2, f"the flips were not coalesced: {built}"


def test_a_build_refused_by_another_holder_is_retried_not_dropped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A batch's own build (another process) can hold the lease too: wait and build again."""
    from podcast_scraper.db import projections
    from podcast_scraper.server.routes import feed_audience

    monkeypatch.setattr(feed_audience, "_RETRY_WAITS", (0.0, 0.0), raising=False)
    outcomes = iter(["lease_refused", "lease_refused", "published"])
    monkeypatch.setattr(projections, "after_batch", lambda: next(outcomes))
    with caplog.at_level("WARNING"):
        feed_audience._rebuild_projections(_FEED, "public")
    assert next(outcomes, "drained") == "drained"
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_an_unpublished_show_is_gone_from_the_very_next_public_read(rows: Path) -> None:
    """No hold between an unpublish and the next public read (database, 2026-12-18): the read is
    the API's own (``corpus_rows_settled``), outside ``fresh`` as a request's is, and the token it
    read before the write is not reused after it."""
    from tests._corpus_rows import corpus_rows_settled

    assert _put(rows, "public").status_code == 200
    with corpus_rows_settled():

        def public() -> list[str]:
            return [
                r.episode_id or "" for r in catalog_cache.cached_catalog(rows, viewer=Viewer.PUBLIC)
            ]

        assert public() == ["aud-route-e1"]
        assert _put(rows, "review").status_code == 200
        assert public() == []
