"""Served from rows with the corpus directory absent, the news items, their KG nodes and the news of
each theme and storyline are the files' (database, 2026-11-30: news_access and news_items under
rows, one builder for both).

Named, not hidden: a news item has no metadata file under rows, so its ``metadata_relative_path``
is ``news_items.rows_metadata_relative_path``, a path no file backs, and its ``kg_relative_path``
is None. The graph's expand reads the first (with ``.kg.json``), and that KG is served from rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from podcast_scraper import news_items
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.news_items import rows_metadata_relative_path
from podcast_scraper.server import catalog_cache, news_access
from podcast_scraper.server.app import create_app
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _cluster_ids(root: Path) -> List[str]:
    import json

    ids = []
    for rel in ("search/topic_clusters.json", "enrichments/topic_theme_clusters.json"):
        doc = json.loads((root / rel).read_text(encoding="utf-8"))
        holder = doc.get("data") if isinstance(doc.get("data"), dict) else doc
        ids += [c["graph_compound_parent_id"] for c in holder["clusters"]]
    return ids


def _served(
    monkeypatch: pytest.MonkeyPatch, rows: bool, root: Path, clusters: List[str]
) -> Dict[str, Any]:
    from tests._corpus_rows import corpus_rows_settled

    if rows:
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    else:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    client = TestClient(create_app(root, static_dir=False), raise_server_exceptions=False)
    with corpus_rows_settled() if rows else _nothing():
        p = {"path": str(root)}
        items = client.get("/api/corpus/news/items", params={**p, "limit": 500})
        assert items.status_code == 200, items.text
        listed = items.json()["items"]
        got: Dict[str, Any] = {
            "items": listed,
            "summary": client.get("/api/corpus/news/summary", params=p).json(),
            "publishers": client.get("/api/corpus/news/publishers", params=p).json(),
            "detail": {
                i["item_id"]: client.get(
                    "/api/corpus/news/item", params={**p, "item_id": i["item_id"]}
                ).json()
                for i in listed
            },
            "clusters": {
                c: [
                    i["item_id"]
                    for i in news_access.news_items_in_cluster(root, c, viewer=Viewer.ADMIN)
                ]
                for c in clusters
            },
            "has_news": news_access.corpus_has_news(root, viewer=Viewer.ADMIN),
        }
        nodes = {n["id"] for d in got["detail"].values() for n in d["kg_nodes"]}
        got["naming"] = {
            n: [
                (i["item_id"], i["node_role"])
                for i in news_access.news_items_naming(root, n, viewer=Viewer.ADMIN)
            ]
            for n in sorted(nodes)
        }
    return got


class _nothing:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: Any) -> None:
        return None


def _no_paths(item: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in item.items() if k != "metadata_relative_path"}


def test_the_news_served_from_rows_is_the_files_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    missing = tmp_path / "no-corpus-here"
    clusters = _cluster_ids(APP_VALIDATION_CORPUS)
    files = _served(monkeypatch, False, APP_VALIDATION_CORPUS, clusters)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    rows = _served(monkeypatch, True, missing, clusters)
    assert not missing.exists()

    # The fixture's equivalents of prod's 962 summaries and 914 own publishers: every served
    # summary and every publisher an item names itself, not only the shape.
    summaries = {i["item_id"]: i["summary"] for i in files["items"] if i["summary"]}
    publishers = {i["item_id"]: i["publisher"] for i in files["items"] if i["publisher"]}
    assert summaries and publishers
    assert {i["item_id"]: i["summary"] for i in rows["items"] if i["summary"]} == summaries
    assert {i["item_id"]: i["publisher"] for i in rows["items"] if i["publisher"]} == publishers
    assert any(p["id"] == "org:other-wire" for p in publishers.values())

    assert all(
        i["metadata_relative_path"] == rows_metadata_relative_path(i["item_id"])
        for i in rows["items"]
    )
    assert all(i["metadata_relative_path"] for i in files["items"])
    by_id = {i["item_id"]: _no_paths(i) for i in rows["items"]}
    assert by_id == {i["item_id"]: _no_paths(i) for i in files["items"]}
    published = [i["published_at"] for i in rows["items"]]
    assert published == sorted(published, reverse=True)
    assert rows["summary"] == {**files["summary"], "path": rows["summary"]["path"]}
    assert rows["publishers"] == {**files["publishers"], "path": rows["publishers"]["path"]}
    assert files["publishers"]["publishers"]
    assert rows["has_news"] is files["has_news"] is True

    for item_id, f in files["detail"].items():
        r = rows["detail"][item_id]
        assert f["kg_relative_path"] and r["kg_relative_path"] is None
        assert _no_paths(r["item"]) == _no_paths(f["item"])
        key = lambda n: n["id"]  # noqa: E731
        assert sorted(r["kg_nodes"], key=key) == sorted(f["kg_nodes"], key=key), item_id
    assert any(f["kg_nodes"] for f in files["detail"].values())

    assert {c: sorted(v) for c, v in rows["clusters"].items()} == {
        c: sorted(v) for c, v in files["clusters"].items()
    }
    assert any(files["clusters"].values())
    assert rows["naming"] == files["naming"] and files["naming"]


def test_a_withheld_item_on_a_theme_member_is_not_listed_from_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L3 review M3 on rows, with the corpus directory absent: the fixture's theme
    ``tc:risk-management`` names the withheld item on its member ``topic:management-risk``; the
    theme's rail lists only the served ones it names."""
    import json

    from tests._corpus_rows import corpus_rows_settled

    withheld = "item:news_article:2043d8230c86beddfb95"
    doc = json.loads((APP_VALIDATION_CORPUS / "search/topic_clusters.json").read_text("utf-8"))
    [theme] = [c for c in doc["clusters"] if c["graph_compound_parent_id"] == "tc:risk-management"]
    named = {i for m in theme["members"] for i in m.get("news_item_ids") or []}
    assert withheld in named
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    with corpus_rows_settled():
        served = {
            i["item_id"] for i in news_access.cached_served_items(missing, viewer=Viewer.ADMIN)
        }
        rail = [
            i["item_id"]
            for i in news_access.news_items_in_cluster(
                missing, "tc:risk-management", viewer=Viewer.ADMIN
            )
        ]
        assert withheld not in served and withheld not in rail
        assert sorted(rail) == sorted(named & served) and rail
        res = client.post(
            "/api/corpus/node-episodes",
            json={"node_id": "g:tc:risk-management", "content_types": ["news_article"]},
        )
    assert res.status_code == 200, res.text
    listed = [i["item_id"] for i in res.json()["news_items"]]
    assert sorted(listed) == sorted(named & served) and listed
    assert not missing.exists()


def test_a_served_items_kg_is_read_from_rows_where_its_path_says_and_a_withheld_ones_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The graph's expand (GraphCanvas) loads a news item's KG from its ``metadata_relative_path``
    with ``.kg.json`` for ``.metadata.json``, through ``/api/artifacts`` (UXS-019). Served from
    rows that path is the item's, and the KG is built from its rows: the nodes of its file."""
    import json

    from tests._corpus_rows import corpus_rows_settled

    withheld = "item:news_article:2043d8230c86beddfb95"
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    files = {
        i["item_id"]: i["metadata_relative_path"]
        for i in news_items.served_items(APP_VALIDATION_CORPUS)
    }
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    p = {"path": str(missing)}
    with corpus_rows_settled():
        items = client.get("/api/corpus/news/items", params={**p, "limit": 500}).json()["items"]
        got = {}
        for item in items:
            meta = item["metadata_relative_path"]
            assert meta.endswith(".metadata.json"), item
            kg = client.get(f"/api/artifacts/{meta[: -len('.metadata.json')]}.kg.json", params=p)
            assert kg.status_code == 200, (item["item_id"], kg.text)
            got[item["item_id"]] = kg.json()
        hidden = client.get(
            f"/api/artifacts/sources/news_article/{withheld.rsplit(':', 1)[-1]}.kg.json", params=p
        )
    assert sorted(got) == sorted(files) and got
    assert hidden.status_code == 404
    for item_id, doc in got.items():
        path = APP_VALIDATION_CORPUS / files[item_id].replace(".metadata.json", ".kg.json")
        want = json.loads(path.read_text(encoding="utf-8"))
        assert item_id in {n["id"] for n in doc["nodes"]}
        assert {n["id"] for n in doc["nodes"]} == {n["id"] for n in want["nodes"]}, item_id
    assert not missing.exists()
