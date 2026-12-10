"""Plan row 26 (Player 1.2): a news item's publisher carries ``icon_url`` when its organisation's
logo is registered in ``corpus.assets``, so no client fetches a favicon. It points at the
organisation logo route; a publisher with no logo row has none."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import insert, select
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import assets, entities
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.publishers import load_registry
from tests._corpus_rows import corpus_rows_settled
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_intents import _typed

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "app-validation-corpus" / "v3"
LOGO = "org:daily-example"
REGISTRY = FIXTURE.parent / "publishers.fixture.yaml"


def _entity(conn: Connection, natural_id: str) -> int:  # noqa: F811
    found = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    return int(found) if found is not None else _typed(conn, natural_id, "org", "Daily Example")


def test_a_publisher_with_a_registered_logo_carries_its_icon_url(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", str(REGISTRY))
    root = tmp_path / "corpus"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("lance_index"))
    import_corpus(conn, root, registry=load_registry(), unlisted="public")
    shutil.rmtree(root)
    root.mkdir()
    conn.execute(
        insert(assets).values(
            owner_kind="entity",
            owner_id=_entity(conn, LOGO),
            role="logo",
            path="org_logos/daily-example.png",
            content_type="image/png",
        )
    )

    @contextmanager
    def hold(_engine: Any) -> Iterator[Connection]:
        yield conn

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", hold)
    from podcast_scraper.server import news_access

    perf_cache.clear()
    with corpus_rows_settled():
        items = news_access.cached_served_items(root, viewer=Viewer.ADMIN)
    perf_cache.clear()
    conn.rollback()
    icons = {
        (i["publisher"]["id"], i["publisher"].get("icon_url")) for i in items if i["publisher"]
    }
    assert (LOGO, f"/api/app/organizations/{LOGO}/logo") in icons
    others = {icon for pid, icon in icons if pid != LOGO}
    assert others == {None}, "a publisher with no logo row has no icon"
