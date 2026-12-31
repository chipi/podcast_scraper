"""Operator corpus rollback: DELETE a run or an episode, and undo it, on the corpus rows (row 53).

A rollback sets ``content_items.rolled_back``: the item is not served (the catalog, search, the
graph, the projections) and no file is read or moved. The rows tests seed items with the pipeline's
own writers and the run's outcomes, and read the rows back; the first test is the whole path over a
file corpus the harness imports: the catalog, the detail, and the rows index build before and after.
The jobs queue is stood in for (``_queue_nothing``): the index job's own tests are
``test_index_rebuild``'s.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, insert, select, update

from podcast_scraper import perf_cache
from podcast_scraper.db import engines, leases
from podcast_scraper.db.corpus_keys import source_natural_id
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.schema import (
    content_items,
    corpus_revision,
    ingestion_runs,
    item_rollback_items,
    item_rollbacks,
    run_item_outcomes,
    sources,
)
from podcast_scraper.db.settings import (
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
    normalize_url,
)
from podcast_scraper.search import two_tier_rows
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend
from podcast_scraper.server.app import create_app
from podcast_scraper.server.routes import corpus_rollback
from tests._corpus_rows import corpus_rows_settled, write_episode
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

_DIM = 8


def _queue_nothing(monkeypatch: pytest.MonkeyPatch, seen: Dict[str, Any] | None = None) -> None:
    """The rollback queues the incremental index job; record the call instead of writing a job
    row, and stand in for a server that runs the jobs queue."""

    def queue(_app: Any, root: Path, *, rebuild: bool, background: Any) -> Dict[str, Any]:
        if seen is not None:
            seen.update(root=root, rebuild=rebuild, calls=seen.get("calls", 0) + 1)
        return {"job_id": "j-rollback", "status": "queued"}

    monkeypatch.setattr(corpus_rollback, "queue_corpus_reindex", queue)
    monkeypatch.setattr(corpus_rollback, "require_job_queue", lambda _app: None)


def _projections_recorded(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    from podcast_scraper.db import projections

    built: List[str] = []

    def after_batch() -> str:
        built.append("built")
        return "published"

    monkeypatch.setattr(projections, "after_batch", after_batch)
    return built


def _client(root: Path, key: str = "k") -> TestClient:
    app = create_app(root, static_dir=False)
    app.state.operator_api_key = key
    client = TestClient(app)
    client.headers["X-Operator-Key"] = key
    return client


@pytest.fixture
def pipeline(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:  # noqa: F811
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)
    yield url
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)


# --- the rows tests' world: items seeded as the pipeline writes them -----------------------------


def _doc(feed: str, episode_id: str, title: str = "Title") -> Dict[str, Any]:
    return {
        "feed": {"feed_id": f"feed-{feed}", "title": feed.upper()},
        "episode": {"episode_id": episode_id, "title": title, "published_date": "2024-01-02"},
    }


def _seed(
    db: str,
    feed: str,
    run: str,
    episode_id: str,
    *,
    outcome: Optional[str] = "run",
    path_run: Optional[str] = None,
) -> None:
    """One public item filed under ``feeds/<feed>/run_<path_run or run>/``, with an outcome of
    ``outcome`` (``"run"``: this run; ``None``: no outcome row; any other: that run's key)."""
    doc = _doc(feed, episode_id)
    engine = create_engine(normalize_url(db))
    try:
        with engine.begin() as conn:
            source_id = ensure_source(conn, doc)
            item_id = upsert_item(
                conn,
                doc,
                source_id,
                metadata_relpath=f"feeds/{feed}/run_{path_run or run}/metadata/{episode_id}.json",
            )
            conn.execute(update(sources).values(audience="public"))
            conn.execute(update(content_items).values(audience="public"))
            if outcome is None:
                return
            key = run if outcome == "run" else outcome
            natural_id = f"{key}:{source_natural_id(doc)}"
            run_id = conn.execute(
                select(ingestion_runs.c.run_id).where(ingestion_runs.c.natural_id == natural_id)
            ).scalar_one_or_none()
            if run_id is None:
                run_id = conn.execute(
                    insert(ingestion_runs)
                    .values(natural_id=natural_id, status="succeeded", source_id=source_id)
                    .returning(ingestion_runs.c.run_id)
                ).scalar_one()
            conn.execute(
                insert(run_item_outcomes).values(run_id=run_id, item_id=item_id, outcome="written")
            )
    finally:
        engine.dispose()


def _row(db: str, natural_id: str) -> Dict[str, Any]:
    engine = create_engine(normalize_url(db))
    try:
        with engine.connect() as conn:
            found = conn.execute(
                select(content_items).where(content_items.c.natural_id == natural_id)
            ).mappings()
            return dict(found.one())
    finally:
        engine.dispose()


def _revision(db: str) -> int:
    engine = create_engine(normalize_url(db))
    try:
        with engine.connect() as conn:
            return int(conn.execute(select(corpus_revision.c.revision)).scalar_one())
    finally:
        engine.dispose()


def _count(db: str, table: Any) -> int:
    from sqlalchemy import func

    engine = create_engine(normalize_url(db))
    try:
        with engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(table)).scalar_one())
    finally:
        engine.dispose()


def _served(db: str) -> List[str]:
    engine = create_engine(normalize_url(db))
    try:
        with engine.connect() as conn:
            return sorted(
                conn.execute(
                    select(content_items.c.natural_id).where(content_items.c.served == 1)
                ).scalars()
            )
    finally:
        engine.dispose()


def _delete(client: TestClient, kind: str, target: str, **params: Any) -> Any:
    params = {"confirm": target, **params}
    return client.request("DELETE", f"/api/corpus/{kind}/{target}", params=params)


@pytest.fixture
def world(pipeline: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """Feed ``a``: runs R1 (ep-a1, ep-a2) and R2 (ep-a3); feed ``b``: run R1 too (ep-b1); a queue
    and a projections build that record their calls."""
    for episode in ("ep-a1", "ep-a2"):
        _seed(pipeline, "a", "R1", episode)
    _seed(pipeline, "a", "R2", "ep-a3")
    _seed(pipeline, "b", "R1", "ep-b1")
    queued: Dict[str, Any] = {}
    _queue_nothing(monkeypatch, queued)
    return {
        "url": pipeline,
        "client": _client(tmp_path),
        "queued": queued,
        "built": _projections_recorded(monkeypatch),
        "root": tmp_path,
    }


# --- the whole path over a file corpus ---------------------------------------------------------


def _embed(texts: List[str]) -> Sequence[Sequence[float]]:
    return [[b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:_DIM]] for t in texts]


def _file_corpus(root: Path) -> None:
    for n, eid in ((1, "ep-gone"), (2, "ep-kept")):
        name = f"{n:04d} - Ep {n}"
        transcript = root / "feeds" / "f" / "run_R1" / "transcripts" / f"{name}.txt"
        transcript.parent.mkdir(parents=True, exist_ok=True)
        transcript.write_text(f"Episode {n} talks about compound interest and rivers.", "utf-8")
        write_episode(
            root,
            f"feeds/f/run_R1/metadata/{name}",
            episode_id=eid,
            title=f"Ep {n}",
            content={"transcript_file_path": f"transcripts/{name}.txt"},
        )


def _episode_ids(body: Any) -> List[str]:
    found: List[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "episode_id" and isinstance(v, str):
                    found.append(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(body)
    return sorted(set(found))


def _indexed(lance: Path) -> List[str]:
    """The episode ids the built index holds, over every table."""
    backend = LanceDBBackend(str(lance), embed_dim=_DIM)
    found: set[str] = set()
    for name in backend.db.table_names():
        for row in backend.db.open_table(name).to_arrow().to_pylist():
            meta = row.get("metadata")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except ValueError:
                    meta = {}
            eid = (meta or {}).get("episode_id") or row.get("episode_id")
            if eid:
                found.add(str(eid))
    return sorted(found)


def _build_index(root: Path, lance: Path, db: str) -> None:
    engine = create_engine(normalize_url(db))
    try:
        two_tier_rows.build_two_tier_index_from_rows(
            root, lance, engine=engine, embed=_embed, drop_existing=True
        )
    finally:
        engine.dispose()


def test_a_rolled_back_episode_leaves_the_catalog_and_the_index_build_and_comes_back(
    pipeline: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = pipeline
    corpus = tmp_path / "corpus"
    _file_corpus(corpus)
    queued: Dict[str, Any] = {}
    _queue_nothing(monkeypatch, queued)
    built = _projections_recorded(monkeypatch)
    client = _client(corpus)
    params = {"path": str(corpus)}
    relpath = "feeds/f/run_R1/metadata/0001 - Ep 1.metadata.json"

    assert _episode_ids(client.get("/api/corpus/episodes", params=params).json()) == [
        "ep-gone",
        "ep-kept",
    ]
    with corpus_rows_settled():
        assert _served(db) == ["ep-gone", "ep-kept"]
        gone = _delete(client, "episodes", "ep-gone")
        assert gone.status_code == 200, gone.text
        body = gone.json()
        assert (body["withdrawn"], body["already_rolled_back"], body["scope"]) == (
            ["ep-gone"],
            [],
            "episode",
        )
        assert body["index"] == {"job_id": "j-rollback", "status": "queued"}
        assert queued["rebuild"] is False and built == ["built"]
        assert _served(db) == ["ep-kept"]
        assert body["served_items"] == len(_served(db))
        listed = client.get("/api/corpus/episodes", params=params)
        assert _episode_ids(listed.json()) == ["ep-kept"]
        detail = client.get(
            "/api/corpus/episodes/detail", params={**params, "metadata_relpath": relpath}
        )
        assert detail.status_code == 404
        _build_index(corpus, tmp_path / "lance-after", db)
        assert (corpus / relpath).is_file()  # no file moved
        assert not (corpus / ".trash").exists()

        undone = client.post(
            f"/api/corpus/rollbacks/{body['rollback_id']}/undo",
            params={"confirm": str(body["rollback_id"])},
        )
        assert undone.status_code == 200, undone.text
        assert undone.json()["restored"] == ["ep-gone"]
        assert undone.json()["served_items"] == 2 == len(_served(db))
        assert _episode_ids(client.get("/api/corpus/episodes", params=params).json()) == [
            "ep-gone",
            "ep-kept",
        ]
        _build_index(corpus, tmp_path / "lance-back", db)
    assert _indexed(tmp_path / "lance-after") == ["ep-kept"]
    assert _indexed(tmp_path / "lance-back") == ["ep-gone", "ep-kept"]


# --- the contract --------------------------------------------------------------------------------


def test_deleting_an_episode_sets_the_flag_and_writes_the_receipt(world: Dict[str, Any]) -> None:
    url_, client = world["url"], world["client"]
    before = _row(url_, "ep-a1")
    revision = _revision(url_)

    r = _delete(client, "episodes", "ep-a1")

    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["withdrawn"], body["feed"], body["served_items"]) == (["ep-a1"], None, 3)
    row = _row(url_, "ep-a1")
    assert (row["rolled_back"], row["served"]) == (True, 0)
    assert row["updated_at"] > before["updated_at"]
    assert _revision(url_) == revision + 1
    assert world["built"] == ["built"] and world["queued"]["rebuild"] is False
    engine = create_engine(normalize_url(url_))
    try:
        with engine.connect() as conn:
            receipt = conn.execute(select(item_rollbacks)).mappings().one()
            held = conn.execute(select(item_rollback_items)).mappings().one()
    finally:
        engine.dispose()
    assert (receipt["scope"], receipt["target"], receipt["feed"]) == ("episode", "ep-a1", None)
    assert receipt["actor_kind"] == "operator_key" and receipt["undone_at"] is None
    assert receipt["audit_id"] is None and body["rollback_id"] == receipt["rollback_id"]
    assert held["open"] is True
    assert held["before"] == {
        "rolled_back": False,
        "served": 1,
        "unusable": False,
        "withheld": False,
        "text_kept": True,
        "updated_at": before["updated_at"].isoformat(),
    }
    assert held["after"] == {
        **held["before"],
        "rolled_back": True,
        "served": 0,
        "updated_at": row["updated_at"].isoformat(),
    }


def test_a_second_delete_names_the_item_as_already_rolled_back_and_writes_nothing(
    world: Dict[str, Any],
) -> None:
    client = world["client"]
    assert _delete(client, "episodes", "ep-a1").status_code == 200
    revision = _revision(world["url"])

    again = _delete(client, "episodes", "ep-a1")

    assert again.status_code == 200
    assert (again.json()["withdrawn"], again.json()["already_rolled_back"]) == ([], ["ep-a1"])
    assert again.json()["rollback_id"] is None and again.json()["index"] is None
    assert _count(world["url"], item_rollbacks) == 1 and _revision(world["url"]) == revision


def test_dry_run_writes_nothing(world: Dict[str, Any]) -> None:
    url_, client = world["url"], world["client"]
    revision = _revision(url_)

    r = client.request("DELETE", "/api/corpus/runs/R1", params={"feed": "a", "dry_run": "true"})

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dry_run"] is True and body["would_withdraw"] == ["ep-a1", "ep-a2"]
    assert body["found_by"] == {"path": 0, "outcomes": 0, "both": 2}
    assert body["sources"] == {"podcast:feed-a": 2}
    assert body["served_items"] == {"now": 4, "after": 2}
    assert _served(url_) == ["ep-a1", "ep-a2", "ep-a3", "ep-b1"]
    assert _count(url_, item_rollbacks) == 0 and _revision(url_) == revision
    assert world["built"] == [] and world["queued"] == {}


def test_a_run_takes_only_its_feeds_items_when_two_feeds_share_the_run_id(
    world: Dict[str, Any],
) -> None:
    r = _delete(world["client"], "runs", "R1", feed="a")

    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["withdrawn"], body["feed"], body["scope"]) == (["ep-a1", "ep-a2"], "a", "run")
    assert _served(world["url"]) == ["ep-a3", "ep-b1"]  # R2 of the same feed, and feed b's R1
    assert body["served_items"] == 2


def test_a_run_needs_its_feed(world: Dict[str, Any]) -> None:
    r = _delete(world["client"], "runs", "R1")
    assert r.status_code == 400 and "feed" in r.text
    assert _count(world["url"], item_rollbacks) == 0


def test_an_item_with_no_outcome_row_is_found_by_its_path(
    world: Dict[str, Any],
) -> None:
    _seed(world["url"], "a", "R1", "ep-a9", outcome=None)

    dry = world["client"].request(
        "DELETE", "/api/corpus/runs/R1", params={"feed": "a", "dry_run": "true"}
    )
    assert dry.json()["found_by"] == {"path": 1, "outcomes": 0, "both": 2}

    r = _delete(world["client"], "runs", "R1", feed="a")
    assert r.json()["withdrawn"] == ["ep-a1", "ep-a2", "ep-a9"]


def test_an_item_the_two_sources_place_in_different_runs_refuses_the_run_and_writes_nothing(
    world: Dict[str, Any],
) -> None:
    """Its file says run R1 and its outcomes say R7."""
    _seed(world["url"], "a", "R1", "ep-odd", outcome="R7")
    revision = _revision(world["url"])

    r = _delete(world["client"], "runs", "R1", feed="a")

    assert r.status_code == 409 and "ep-odd" in r.text
    assert _served(world["url"]) == ["ep-a1", "ep-a2", "ep-a3", "ep-b1", "ep-odd"]
    assert _count(world["url"], item_rollbacks) == 0 and _revision(world["url"]) == revision


def test_a_run_of_no_item_and_a_feed_of_no_item_are_404(world: Dict[str, Any]) -> None:
    assert _delete(world["client"], "runs", "NOPE", feed="a").status_code == 404
    assert _delete(world["client"], "runs", "R1", feed="zzz").status_code == 404
    assert _delete(world["client"], "episodes", "nope-9").status_code == 404


def test_a_news_item_is_no_episode_to_roll_back(world: Dict[str, Any]) -> None:
    """The file rollback found podcast episodes only; the rows route keeps that."""
    from sqlalchemy import text

    engine = create_engine(normalize_url(world["url"]))
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO corpus.sources (natural_id, content_type, title, audience) "
                    "VALUES ('source:news', 'news_article', 'N', 'public')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO corpus.content_items (natural_id, slug, source_id, "
                    "external_item_id, content_type, title, audience) "
                    "SELECT 'news-1', 'news-1', source_id, 'news-1', 'news_article', 'T', 'public' "
                    "FROM corpus.sources WHERE natural_id = 'source:news'"
                )
            )
    finally:
        engine.dispose()

    assert _delete(world["client"], "episodes", "news-1").status_code == 404
    assert _row(world["url"], "news-1")["rolled_back"] is False


def test_a_lease_held_on_the_source_refuses_the_rollback_and_writes_nothing(
    world: Dict[str, Any],
) -> None:
    url_ = world["url"]
    engine = create_engine(normalize_url(url_))
    revision = _revision(url_)
    leases.acquire(
        engine,
        [leases.LeaseRequest(leases.source_resource("podcast:feed-a"), leases.EXCLUSIVE)],
        "pipeline:sync-in-progress",
    )
    try:
        r = _delete(world["client"], "episodes", "ep-a1")
        assert r.status_code == 409 and "podcast:feed-a" in r.text
        other = _delete(world["client"], "episodes", "ep-b1")  # another source: no conflict
        assert other.status_code == 200
    finally:
        leases.release(engine, "pipeline:sync-in-progress")
        engine.dispose()
    assert _row(url_, "ep-a1")["rolled_back"] is False
    assert _count(url_, item_rollbacks) == 1  # ep-b1's, none for ep-a1
    assert _revision(url_) == revision + 1


def test_the_rollback_leaves_no_lease_behind(world: Dict[str, Any]) -> None:
    from podcast_scraper.db.schema import job_leases

    assert _delete(world["client"], "episodes", "ep-a1").status_code == 200
    assert _count(world["url"], job_leases) == 0


def test_confirm_must_equal_the_id(world: Dict[str, Any]) -> None:
    client = world["client"]
    r = client.request("DELETE", "/api/corpus/episodes/ep-a1", params={"confirm": "wrong"})
    assert r.status_code == 400
    r = client.request("DELETE", "/api/corpus/runs/R1", params={"feed": "a"})
    assert r.status_code == 400
    assert _served(world["url"]) == ["ep-a1", "ep-a2", "ep-a3", "ep-b1"]


@pytest.mark.parametrize("bad", ["../../etc", "..%2f..", "a/b", "..", "with space"])
def test_an_unsafe_run_id_or_feed_is_refused_and_nothing_changes(
    world: Dict[str, Any], bad: str
) -> None:
    client = world["client"]
    for path, params in (
        (f"/api/corpus/runs/{bad}", {"feed": "a", "confirm": bad}),
        ("/api/corpus/runs/R1", {"feed": bad, "confirm": "R1"}),
    ):
        r = client.request("DELETE", path, params=params)
        assert r.status_code in (400, 404)
    assert _served(world["url"]) == ["ep-a1", "ep-a2", "ep-a3", "ep-b1"]


def test_without_a_jobs_queue_nothing_is_written(
    pipeline: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(pipeline, "a", "R1", "ep-a1")
    client = _client(tmp_path)  # a server that runs no jobs queue
    r = _delete(client, "episodes", "ep-a1")
    assert r.status_code == 503
    assert _row(pipeline, "ep-a1")["rolled_back"] is False


def test_without_a_pipeline_database_it_is_a_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _queue_nothing(monkeypatch)
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    engines.reset_engines()
    client = _client(tmp_path)
    assert _delete(client, "episodes", "ep-a1").status_code == 503
    assert client.get("/api/corpus/rollbacks").status_code == 503


# --- undo ----------------------------------------------------------------------------------------


def _undo(client: TestClient, rollback_id: Any, confirm: Any = None) -> Any:
    return client.post(
        f"/api/corpus/rollbacks/{rollback_id}/undo",
        params={"confirm": str(rollback_id if confirm is None else confirm)},
    )


def test_an_undo_with_no_change_since_restores_the_exact_before_state(
    world: Dict[str, Any],
) -> None:
    url_, client = world["url"], world["client"]
    before = _row(url_, "ep-a1")
    rollback_id = _delete(client, "runs", "R1", feed="a").json()["rollback_id"]
    revision = _revision(url_)

    r = _undo(client, rollback_id)

    assert r.status_code == 200, r.text
    assert r.json()["restored"] == ["ep-a1", "ep-a2"] and r.json()["served_items"] == 4
    after = _row(url_, "ep-a1")
    for column in ("rolled_back", "served", "unusable", "withheld", "text_kept", "title"):
        assert after[column] == before[column], column
    assert _served(url_) == ["ep-a1", "ep-a2", "ep-a3", "ep-b1"]
    assert _revision(url_) == revision + 1
    assert world["built"] == ["built", "built"] and world["queued"]["calls"] == 2
    engine = create_engine(normalize_url(url_))
    try:
        with engine.connect() as conn:
            receipt = conn.execute(select(item_rollbacks)).mappings().one()
            assert (receipt["undone_by_kind"], receipt["undone_at"] is not None) == (
                "operator_key",
                True,
            )
            assert not any(conn.execute(select(item_rollback_items.c.open)).scalars())
    finally:
        engine.dispose()
    assert _undo(client, rollback_id).status_code == 409  # already undone


def test_an_undo_after_a_re_sync_changed_the_item_is_a_409_and_writes_nothing(
    world: Dict[str, Any],
) -> None:
    url_, client = world["url"], world["client"]
    rollback_id = _delete(client, "runs", "R1", feed="a").json()["rollback_id"]
    engine = create_engine(normalize_url(url_))
    try:
        with engine.begin() as conn:
            source_id = ensure_source(conn, _doc("a", "ep-a1"))
            upsert_item(
                conn,
                _doc("a", "ep-a1", "Renamed"),
                source_id,
                metadata_relpath="feeds/a/run_R1/metadata/ep-a1.json",
            )
    finally:
        engine.dispose()
    changed = _row(url_, "ep-a1")
    assert (changed["title"], changed["rolled_back"]) == ("Renamed", True)  # a re-sync keeps it
    revision = _revision(url_)

    r = _undo(client, rollback_id)

    assert r.status_code == 409, r.text
    assert r.json()["detail"]["items"] == ["ep-a1"]
    assert _row(url_, "ep-a1") == changed and _row(url_, "ep-a2")["rolled_back"] is True
    assert _revision(url_) == revision
    assert _served(url_) == ["ep-a3", "ep-b1"]


def test_an_undo_needs_its_confirm_and_a_known_rollback(world: Dict[str, Any]) -> None:
    client = world["client"]
    rollback_id = _delete(client, "episodes", "ep-a1").json()["rollback_id"]
    assert _undo(client, rollback_id, confirm="wrong").status_code == 400
    assert _undo(client, 999999).status_code == 404
    assert _row(world["url"], "ep-a1")["rolled_back"] is True


def test_the_rollbacks_are_listed_open_and_undone(world: Dict[str, Any]) -> None:
    client = world["client"]
    first = _delete(client, "episodes", "ep-a1").json()["rollback_id"]
    second = _delete(client, "runs", "R2", feed="a").json()["rollback_id"]
    assert _undo(client, first).status_code == 200

    r = client.get("/api/corpus/rollbacks")

    assert r.status_code == 200
    listed = {x["rollback_id"]: x for x in r.json()["rollbacks"]}
    assert [x["rollback_id"] for x in r.json()["rollbacks"]] == [second, first]
    assert (listed[first]["open"], listed[first]["items"], listed[first]["undone_by_kind"]) == (
        False,
        ["ep-a1"],
        "operator_key",
    )
    assert (listed[second]["open"], listed[second]["items"]) == (True, ["ep-a3"])
    assert (listed[second]["scope"], listed[second]["target"], listed[second]["feed"]) == (
        "run",
        "R2",
        "a",
    )
    assert "@" not in json.dumps(r.json())


def test_an_item_rolled_back_again_after_its_undo_has_a_second_receipt(
    world: Dict[str, Any],
) -> None:
    client = world["client"]
    first = _delete(client, "episodes", "ep-a1").json()["rollback_id"]
    assert _undo(client, first).status_code == 200
    again = _delete(client, "episodes", "ep-a1")
    assert again.status_code == 200 and again.json()["withdrawn"] == ["ep-a1"]
    assert _count(world["url"], item_rollbacks) == 2


# --- the guard -----------------------------------------------------------------------------------


def test_the_operator_guard_blocks_every_rollback_route_without_the_key(
    world: Dict[str, Any], tmp_path: Path
) -> None:
    app = create_app(tmp_path, static_dir=False)
    app.state.operator_api_key = "secret-key"
    anonymous = TestClient(app)
    for method, path, params in (
        ("DELETE", "/api/corpus/episodes/ep-a1", {"confirm": "ep-a1"}),
        ("DELETE", "/api/corpus/runs/R1", {"feed": "a", "confirm": "R1"}),
        ("POST", "/api/corpus/rollbacks/1/undo", {"confirm": "1"}),
        ("GET", "/api/corpus/rollbacks", {}),
    ):
        assert anonymous.request(method, path, params=params).status_code == 403, path
    assert _served(world["url"]) == ["ep-a1", "ep-a2", "ep-a3", "ep-b1"]


def test_a_destructive_call_fails_closed_without_any_credential(
    world: Dict[str, Any], tmp_path: Path
) -> None:
    client = TestClient(create_app(tmp_path, static_dir=False))  # no key, no session secret
    for method, path in (
        ("DELETE", "/api/corpus/episodes/ep-a1"),
        ("DELETE", "/api/corpus/runs/R1"),
        ("POST", "/api/corpus/rollbacks/1/undo"),
    ):
        r = client.request(method, path, params={"confirm": "x", "feed": "a"})
        assert r.status_code == 403, path
    assert _row(world["url"], "ep-a1")["rolled_back"] is False


def test_the_consumer_episodes_get_stays_open_under_the_write_gate(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    app.state.operator_api_key = "secret-key"
    r = TestClient(app).get("/api/corpus/episodes", params={"path": str(tmp_path)})
    assert r.status_code != 403


def test_the_audit_record_names_the_target_and_what_was_taken(
    world: Dict[str, Any], tmp_path: Path
) -> None:
    from podcast_scraper.server.app_audit import read_audit

    app = world["client"].app
    app.state.audit_path = tmp_path / "audit.jsonl"
    r = _delete(world["client"], "runs", "R1", feed="a")
    assert r.status_code == 200
    taken = [x for x in read_audit(app.state.audit_path) if x.get("action") == "corpus_rollback"]
    assert len(taken) == 1
    assert (taken[0]["scope"], taken[0]["target"], taken[0]["feed"]) == ("run", "R1", "a")
    assert (taken[0]["withdrawn"], taken[0]["via"]) == (2, "operator_key")
