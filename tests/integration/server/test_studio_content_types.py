"""Studio shows the registered content types (#2849, #2850, #2852), served from rows.

A test extension registers a catalogued written type (memos: no audio, no transcript, under
``sources/``) and a type it does not catalogue (reports). The corpus holds one podcast episode
beside them.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence

import pytest
from sqlalchemy import create_engine, select, update

from podcast_scraper import content_types as ct, perf_cache
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.extensions import Extension, use_extensions
from tests._database import worker_database_url
from tests._sample_content_type import ISSUER, MEMO, memo_type, TRANSPORT
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server import catalog_cache, rows_artifacts  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.routes import corpus_digest  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]

REPORT = "test_report"
RUN = "run_20261101-000000"
TOPIC = "topic:rates"


def _types(*, catalogued: bool = True) -> List[ct.ContentType]:
    memo = memo_type(catalogued=catalogued, label="Memos", card_kind="memo")
    report = memo_type(name=REPORT, card_kind="report", attribution=None, index_spec=None)
    return [memo, report]


@contextmanager
def _installed(types: Sequence[ct.ContentType]) -> Iterator[None]:
    extension = Extension(
        name="memos", content_types=lambda: list(types), transports=lambda: [TRANSPORT]
    )
    with use_extensions([extension]):
        perf_cache.clear("artifact_listing")
        yield


def _write(root: Path, base: str, doc: Dict[str, Any], *, kind: str = "", kg: bool = True) -> None:
    """One item's files: a podcast under ``feeds/``, another type's under ``sources/<kind>/``."""
    source = root / "sources" / kind / "desk" if kind else root / "feeds" / "rss_example"
    meta = source / RUN / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / f"{base}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    if not kg:
        return
    item_id = doc["episode"]["episode_id"]
    graph = {
        "schema_version": "3.0",
        "item_id": item_id,
        "content_type": kind or "podcast_episode",
        "nodes": [
            {"id": f"episode:{item_id}", "type": "ContentItem", "properties": {"title": base}},
            {"id": ISSUER, "type": "Organization", "properties": {"name": "The issuer"}},
            {"id": TOPIC, "type": "Topic", "properties": {"label": "Interest rates"}},
        ],
        "edges": [
            {"type": "MENTIONS", "from": n, "to": f"episode:{item_id}", "properties": {}}
            for n in (ISSUER, TOPIC)
        ],
    }
    (meta / f"{base}.kg.json").write_text(json.dumps(graph), encoding="utf-8")


def _written(kind: str, number: int) -> Dict[str, Any]:
    """A written item's metadata: no audio, no transcript."""
    doc = _episode(
        episode_id=f"{kind}-{number}",
        guid=f"{kind}-guid-{number}",
        title=f"{kind} {number}",
        published_date=f"2026-11-{number:02d}T08:00:00+00:00",
    )
    doc.pop("content")
    doc["content_type"] = kind
    doc["feed"] = {"feed_id": f"{kind}-desk", "title": "A desk"}
    return doc


def _corpus(root: Path, *, memos: int = 2, reports: int = 1, gap: bool = True) -> None:
    _write(root, "0001 - One", _episode())
    for n in range(1, memos + 1):
        _write(root, f"{n:04d} - Memo", _written(MEMO, n), kind=MEMO)
    if gap:
        _write(root, "0009 - Bare", _written(MEMO, 9), kind=MEMO, kg=False)
    for n in range(1, reports + 1):
        _write(root, f"{n:04d} - Report", _written(REPORT, n), kind=REPORT)


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The corpus imported into rows with both types installed, then held as imported."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    _corpus(tmp_path)
    with _installed(_types()):
        catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    with corpus_rows_settled():
        yield tmp_path


def _client(root: Path) -> TestClient:
    return TestClient(create_app(root, static_dir=False))


def _get(client: TestClient, root: Path, url: str, **params: Any) -> Any:
    got = client.get(url, params={"path": str(root), **params})
    assert got.status_code == 200, got.text
    return got.json()


def _listed(client: TestClient, root: Path) -> Dict[str, List[str]]:
    """The artifact listing's KG paths by content type (``podcast_episode`` omits its own)."""
    out: Dict[str, List[str]] = {}
    for a in _get(client, root, "/api/artifacts")["artifacts"]:
        if a["kind"] == "kg":
            out.setdefault(a.get("content_type", "podcast_episode"), []).append(a["relative_path"])
    return out


def _node_episodes(client: TestClient, root: Path, **body: Any) -> Dict[str, Any]:
    got = client.post(
        "/api/corpus/node-episodes", json={"path": str(root), "node_id": TOPIC, **body}
    )
    assert got.status_code == 200, got.text
    answer: Dict[str, Any] = got.json()
    return answer


# --- #2849: the catalogue -----------------------------------------------------------------------


def test_a_catalogued_types_graphs_are_listed_and_read_and_an_undeclared_types_are_not(
    corpus: Path,
) -> None:
    with _installed(_types()):
        client = _client(corpus)
        listed = _listed(client, corpus)
        assert sorted(listed) == ["podcast_episode", MEMO]
        assert len(listed[MEMO]) == 2 and all(p.startswith("sources/") for p in listed[MEMO])
        for path in listed[MEMO]:
            kg = _get(client, corpus, f"/api/artifacts/{path}")
            assert TOPIC in {n["id"] for n in kg["nodes"]}
        hidden = f"sources/{REPORT}/desk/{RUN}/metadata/0001 - Report.kg.json"
        assert (
            client.get(f"/api/artifacts/{hidden}", params={"path": str(corpus)}).status_code == 404
        )


def test_load_more_returns_each_listed_types_items_under_a_cap_of_its_own(corpus: Path) -> None:
    with _installed(_types()):
        client = _client(corpus)
        everything = _node_episodes(client, corpus)
        assert [e.get("content_type") for e in everything["episodes"]].count(MEMO) == 2
        assert everything["total_matched"] == 3 and everything["truncated"] is False
        capped = _node_episodes(client, corpus, max_episodes=1)
        assert [e.get("content_type") for e in capped["episodes"]] == [None, MEMO]
        assert capped["total_matched"] == 3 and capped["truncated"] is True
        assert capped["episodes"][1]["kg_relative_path"].startswith(f"sources/{MEMO}/")


def test_the_listing_names_at_most_the_cap_of_each_other_type_and_says_so(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rows_artifacts, "LISTED_PER_TYPE", 1)
    with _installed(_types()):
        body = _get(_client(corpus), corpus, "/api/artifacts")
        types = [a.get("content_type") for a in body["artifacts"] if a["kind"] == "kg"]
        assert sorted(types, key=str) == [None, MEMO]
        assert body["hints"] == ["Memos: the newest 1 of 2 items are listed."]
        # An item past the cap is still read by its path.
        older = f"sources/{MEMO}/desk/{RUN}/metadata/0001 - Memo.kg.json"
        assert older not in {a["relative_path"] for a in body["artifacts"]}
        _get(_client(corpus), corpus, f"/api/artifacts/{older}")


def test_the_library_lists_a_types_items_and_opens_one_without_audio_or_transcript(
    corpus: Path,
) -> None:
    with _installed(_types()):
        client = _client(corpus)
        podcasts = _get(client, corpus, "/api/corpus/episodes")
        assert [i["episode_id"] for i in podcasts["items"]] == ["guid-1"]
        assert "content_type" not in podcasts["items"][0]
        memos = _get(client, corpus, "/api/corpus/episodes", content_type=MEMO)
        assert [i["episode_id"] for i in memos["items"]] == [f"{MEMO}-guid-{n}" for n in (9, 2, 1)]
        assert {i["content_type"] for i in memos["items"]} == {MEMO}
        assert {i["source_id"] for i in memos["items"]} == {None}
        assert [i["has_kg"] for i in memos["items"]] == [False, True, True]
        detail = _get(
            client,
            corpus,
            "/api/corpus/episodes/detail",
            metadata_relpath=memos["items"][1]["metadata_relative_path"],
        )
        assert detail["content_type"] == MEMO
        assert (detail["audio_url"], detail["transcript_relative_path"]) == (None, None)
        for refused in (REPORT, "no_such_type"):
            got = client.get(
                "/api/corpus/episodes", params={"path": str(corpus), "content_type": refused}
            )
            assert got.status_code == 400, got.text
        # The Player's catalog and the shows stay the podcasts'.
        assert [
            r.episode_id for r in catalog_cache.cached_catalog(corpus, viewer=Viewer.ADMIN)
        ] == ["guid-1"]
        assert len(_get(client, corpus, "/api/corpus/feeds")["feeds"]) == 1


def test_the_digest_lists_each_listed_types_newest_items_under_caps_of_its_own(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One row a type: the memos are newer than the episode in number, and take nothing from it.
    monkeypatch.setattr(corpus_digest, "_MAX_ROWS_FULL_DEFAULT", 1)
    with _installed(_types()):
        body = _get(
            _client(corpus),
            corpus,
            "/api/corpus/digest",
            window="since",
            since="2026-01-01",
            include_topics=False,
        )
    assert sorted((r.get("content_type") for r in body["rows"]), key=str) == [None, MEMO]
    assert body["rows_in_window"] == 4


def test_an_item_in_review_is_the_admins_alone(corpus: Path) -> None:
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            update(content_items)
            .where(content_items.c.content_type == MEMO)
            .values(audience="review")
        )
    engine.dispose()
    perf_cache.clear("studio_catalog_rows")
    with _installed(_types()):
        # A caller with no session on the public operator surface reads as the public (RFC-138).
        client = _client(corpus)
        client.app.state.serve_posture = "operator_public"
        assert sorted(_listed(client, corpus)) == ["podcast_episode"]
        assert _node_episodes(client, corpus)["total_matched"] == 1
        memos = _get(client, corpus, "/api/corpus/episodes", content_type=MEMO)
        assert memos["items"] == []
        path = f"sources/{MEMO}/desk/{RUN}/metadata/0001 - Memo.kg.json"
        assert client.get(f"/api/artifacts/{path}", params={"path": str(corpus)}).status_code == 404
        health = _get(client, corpus, "/api/health")
        assert [i["name"] for i in health["content_type_info"]] == ["podcast_episode", REPORT]
        assert MEMO not in _by_type(client, corpus)
        public = catalog_cache.studio_catalog(corpus, viewer=Viewer.PUBLIC)
        admin = catalog_cache.studio_catalog(corpus, viewer=Viewer.ADMIN)
    assert {r.content_type for r in public} == {"podcast_episode"}
    assert [r.content_type for r in admin].count(MEMO) == 3


def test_with_no_catalogued_type_studios_catalog_is_the_podcast_catalog(corpus: Path) -> None:
    with _installed(_types(catalogued=False)):
        client = _client(corpus)
        assert sorted(_listed(client, corpus)) == ["podcast_episode"]
        assert _node_episodes(client, corpus)["total_matched"] == 1
        assert catalog_cache.studio_catalog(
            corpus, viewer=Viewer.ADMIN
        ) == catalog_cache.cached_catalog(corpus, viewer=Viewer.ADMIN)


def test_an_uninstalled_extensions_items_break_no_view_and_coverage_names_them(
    corpus: Path,
) -> None:
    with use_extensions([]):
        perf_cache.clear("artifact_listing")
        client = _client(corpus)
        assert sorted(_listed(client, corpus)) == ["podcast_episode"]
        assert _node_episodes(client, corpus)["total_matched"] == 1
        _get(client, corpus, "/api/corpus/digest", window="all")
        assert "content_type_info" not in _get(client, corpus, "/api/health")
        by_type = _by_type(client, corpus)
        for name, total in ((MEMO, 3), (REPORT, 1)):
            row = by_type[name]
            assert (row["registered"], row["counted"], row["total"]) == (False, False, total)
            assert (row["missing_kg"], row["unlisted"]) == (0, total)


# --- #2850: health ------------------------------------------------------------------------------


def test_health_lists_each_registered_type_the_corpus_holds_with_its_label(corpus: Path) -> None:
    with _installed(_types()):
        body = _get(_client(corpus), corpus, "/api/health")
    assert body["content_types"] == ["podcast_episode", MEMO, REPORT]
    info = {i["name"]: i for i in body["content_type_info"]}
    assert info[MEMO] == {
        "name": MEMO,
        "label": "Memos",
        "card_kind": "memo",
        "catalogued": True,
        "searchable": True,
    }
    assert (info[REPORT]["catalogued"], info[REPORT]["searchable"]) == (False, False)
    assert info[REPORT]["label"] == "Test report"
    assert info["podcast_episode"]["label"] == "Podcasts"


def test_health_of_a_corpus_holding_none_of_the_registered_types_is_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    _write(tmp_path, "0001 - One", _episode())
    with _installed(_types()):
        catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
        with corpus_rows_settled():
            body = _get(_client(tmp_path), tmp_path, "/api/health")
    assert body["content_types"] == ["podcast_episode"]
    assert "content_type_info" not in body


# --- #2852: coverage ----------------------------------------------------------------------------


def _by_type(client: TestClient, root: Path) -> Dict[str, Dict[str, Any]]:
    return {r["content_type"]: r for r in _get(client, root, "/api/corpus/coverage")["by_type"]}


def test_coverage_counts_each_type_and_expects_only_its_profiles_stages(corpus: Path) -> None:
    with _installed(_types()):
        client = _client(corpus)
        body = _get(client, corpus, "/api/corpus/coverage")
        by_type = _by_type(client, corpus)
    assert body["total_episodes"] == 1
    memo = by_type[MEMO]
    # The memo profile runs summary and KG, no GI: no memo is missing GI.
    assert (memo["total"], memo["with_kg"], memo["missing_kg"]) == (3, 2, 1)
    assert (memo["expects_kg"], memo["expects_gi"], memo["missing_gi"]) == (True, False, 0)
    assert (memo["counted"], memo["unlisted"]) == (True, 0)
    # Not catalogued: counted, and Studio lists none of them.
    assert (by_type[REPORT]["counted"], by_type[REPORT]["unlisted"]) == (True, 1)
    assert by_type["podcast_episode"]["total"] == 1


def test_coverage_counts_a_news_items_kg_from_its_rows_since_none_is_flagged(
    corpus: Path,
) -> None:
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            update(content_items)
            .where(content_items.c.content_type == REPORT)
            .values(content_type="news_article", has_kg=False)
        )
    engine.dispose()
    with _installed(_types()):
        news = _by_type(_client(corpus), corpus)["news_article"]
    assert (news["total"], news["with_kg"], news["missing_kg"], news["unlisted"]) == (1, 1, 0, 0)


def test_an_imported_item_of_another_type_carries_the_flags_of_its_rows(corpus: Path) -> None:
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    with engine.connect() as conn:
        flags = {
            str(t): bool(k)
            for t, k in conn.execute(
                select(content_items.c.natural_id, content_items.c.has_kg).where(
                    content_items.c.content_type == MEMO
                )
            )
        }
    engine.dispose()
    assert sorted(flags.values()) == [False, True, True]


def test_coverage_of_a_podcast_only_corpus_names_no_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    _write(tmp_path, "0001 - One", _episode())
    with _installed(_types()):
        catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
        with corpus_rows_settled():
            body = _get(_client(tmp_path), tmp_path, "/api/corpus/coverage")
    assert "by_type" not in body and body["total_episodes"] == 1
