"""A pending envelope that names a show unpublished since it was enqueued is withdrawn, not sent
(RFC-138 §3: a delivery reads as the public; Player's audit, 2026-12-12).

Envelopes are enqueued as the public viewer, so a digest written on Sunday may name a show the
operator moves to review on Monday; before this the email still went out until its TTL ran out.
Player writes what an envelope names into ``names`` (``episodes``: slugs, ``feeds``: feed ids);
the poll withdraws an envelope naming anything the public viewer no longer resolves as ``failed``
with detail ``withdrawn: …`` (not a suppressing status, so the channel stays on).

The committed corpus, its biggest show put in review as ``test_audience_filter_routes`` does."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import pytest
from sqlalchemy import create_engine, func, select, update

from podcast_scraper import perf_cache
from podcast_scraper.db import rw_engine
from podcast_scraper.db.schema import content_items, corpus_revision, outbox, sources
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server import app_comms_store, app_outbox_store  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.app_access import AccessPolicy  # noqa: E402
from podcast_scraper.server.catalog_cache import cached_catalog  # noqa: E402
from podcast_scraper.server.slugs import slug_for_row  # noqa: E402
from tests._corpus_rows import corpus_rows_settled  # noqa: E402
from tests._database import register_user, worker_database_url  # noqa: E402

pytestmark = [pytest.mark.integration]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"
_UID = "u_0123456789abcdef0123abcd"
_TOKEN = "tok-test-01"


class Show(NamedTuple):
    feed_id: str
    slug: str
    item_ids: list[int]


@pytest.fixture
def show(monkeypatch: pytest.MonkeyPatch) -> Iterator[Show]:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    by_feed: dict[str, list[Any]] = defaultdict(list)
    for row in cached_catalog(_FIXTURE, viewer=Viewer.ADMIN):
        by_feed[row.feed_id].append(row)
    feed = sorted(by_feed, key=lambda f: (-len(by_feed[f]), f))[0]
    rows = by_feed[feed]
    register_user(_UID)
    with corpus_rows_settled():
        yield Show(feed, slug_for_row(rows[0]), [r.item_id for r in rows if r.item_id is not None])


def _unpublish(item_ids: list[int]) -> None:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            source_ids = {
                r.source_id
                for r in conn.execute(
                    select(content_items.c.source_id).where(content_items.c.item_id.in_(item_ids))
                )
            }
            conn.execute(
                update(sources).where(sources.c.source_id.in_(source_ids)).values(audience="review")
            )
            conn.execute(
                update(content_items)
                .where(content_items.c.source_id.in_(source_ids))
                .values(audience="review")
            )
            conn.execute(
                update(corpus_revision)
                .where(corpus_revision.c.id == 1)
                .values(revision=corpus_revision.c.revision + 1, updated_at=func.now())
            )
    finally:
        engine.dispose()
    perf_cache.clear()


def _client(tmp_path: Path, *, with_corpus: bool = True) -> tuple[TestClient, Path]:
    app = create_app(_FIXTURE, static_dir=False)
    data_dir = tmp_path / "appdata"
    app.state.app_data_dir = data_dir
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    app.state.internal_outbox_token = _TOKEN
    if not with_corpus:
        app.state.output_dir = None
    app_comms_store.set_comms(data_dir, _UID, types={"digest": {"email": True}})
    return TestClient(app), data_dir


def _envelope(eid: str, names: dict[str, list[str]] | None) -> dict[str, Any]:
    env: dict[str, Any] = {
        "schema_version": "1",
        "id": eid,
        "user_id": _UID,
        "type": "digest",
        "channel": "email",
        "template": "your-week-digest.v1",
        "recipient": {"email": "u@x.com", "email_verified": True},
        "consent_snapshot": {"digest_enabled": True, "cadence": "weekly", "unsubscribe_ref": "r"},
        "payload": {"sections": []},
        "created_at": "2026-12-06T00:00:00Z",
    }
    if names is not None:
        env["names"] = names
    return env


def _pending_ids(client: TestClient) -> list[str]:
    resp = client.get(
        "/internal/outbox/pending",
        params={"channel": "email"},
        headers={"X-Internal-Token": _TOKEN},
    )
    assert resp.status_code == 200, resp.text
    return [e["id"] for e in resp.json()["envelopes"]]


def _status(eid: str) -> tuple[str, str | None]:
    with rw_engine().connect() as conn:
        row = conn.execute(
            select(outbox.c.status, outbox.c.detail).where(outbox.c.envelope_id == eid)
        ).one()
    return str(row.status), row.detail


def test_an_envelope_naming_an_unpublished_episode_is_withdrawn(show: Show, tmp_path: Path) -> None:
    client, data_dir = _client(tmp_path)
    app_outbox_store.enqueue(data_dir, _envelope("dgst_ep", {"episodes": [show.slug], "feeds": []}))
    app_outbox_store.enqueue(data_dir, _envelope("dgst_plain", None))
    assert _pending_ids(client) == ["dgst_ep", "dgst_plain"]

    _unpublish(show.item_ids)
    assert _pending_ids(client) == ["dgst_plain"]
    status, detail = _status("dgst_ep")
    assert status == "failed"
    assert detail is not None and detail.startswith("withdrawn:") and show.slug in detail
    # Withdrawn is final, and the channel stays on for the next digest.
    assert _pending_ids(client) == ["dgst_plain"]
    assert app_comms_store.channel_enabled(
        app_comms_store.get_comms(data_dir, _UID), "digest", "email"
    )


def test_an_envelope_naming_an_unpublished_feed_is_withdrawn(show: Show, tmp_path: Path) -> None:
    client, data_dir = _client(tmp_path)
    app_outbox_store.enqueue(
        data_dir, _envelope("dgst_feed", {"episodes": [], "feeds": [show.feed_id]})
    )
    assert _pending_ids(client) == ["dgst_feed"]
    _unpublish(show.item_ids)
    assert _pending_ids(client) == []
    status, detail = _status("dgst_feed")
    assert status == "failed" and detail is not None and show.feed_id in detail


def test_without_a_corpus_a_named_envelope_is_held_not_sent(show: Show, tmp_path: Path) -> None:
    client, data_dir = _client(tmp_path, with_corpus=False)
    app_outbox_store.enqueue(
        data_dir, _envelope("dgst_held", {"episodes": [show.slug], "feeds": []})
    )
    app_outbox_store.enqueue(data_dir, _envelope("dgst_plain", None))
    assert _pending_ids(client) == ["dgst_plain"]
    assert _status("dgst_held") == ("pending", None)
