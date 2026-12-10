"""``/api/artifacts`` never lists a backup or trash copy as a corpus artifact.

Prod 2026-10-07: 1,444 of the 2,587 artifacts it listed to the operator viewer's graph were
``.podcast_scraper/upgrade-backups/`` copies from BEFORE a repair (see utils/corpus_walk.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app

pytestmark = [pytest.mark.integration]

LIVE = "feeds/f/run_1/metadata/ep"
BOOKKEEPING = (
    ".podcast_scraper/upgrade-backups/0020/feeds/f/run_1/metadata/ep",
    ".trash/20261001T000000Z/feeds/f/run_1/metadata/ep",
)


def test_concurrent_listings_of_one_corpus_compute_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retries while a listing runs share it instead of starting another (2026-10-15 pile-up)."""
    import threading
    import time

    import podcast_scraper.server.routes.artifacts as route

    path = tmp_path / f"{LIVE}.gi.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    real, calls = route._list_artifacts, []

    def slow(base, **kw):
        calls.append(1)
        time.sleep(0.5)
        return real(base, **kw)

    monkeypatch.setattr(route, "_list_artifacts", slow)
    client = TestClient(create_app(tmp_path, static_dir=False))
    codes: list = []

    def get():
        codes.append(client.get("/api/artifacts", params={"path": str(tmp_path)}).status_code)

    threads = [threading.Thread(target=get) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert codes == [200] * 5
    assert calls == [1]


def test_without_the_insight_stage_only_kg_artifacts_are_listed(tmp_path: Path) -> None:
    from unittest.mock import patch

    from podcast_scraper import builtin_stage_hooks
    from podcast_scraper.extensions import use_extensions
    from podcast_scraper.stage_hooks import PipelineHooks

    for suffix in (".gi.json", ".kg.json", ".bridge.json", ".metadata.json"):
        path = tmp_path / f"{LIVE}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    with (
        patch.object(builtin_stage_hooks, "BUILTIN", PipelineHooks(name="b")),
        use_extensions([]),
    ):
        client = TestClient(create_app(tmp_path, static_dir=False))
        resp = client.get("/api/artifacts", params={"path": str(tmp_path)})
        assert {a["relative_path"] for a in resp.json()["artifacts"]} == {f"{LIVE}.kg.json"}
        gi = client.get(f"/api/artifacts/{LIVE}.gi.json", params={"path": str(tmp_path)})
        assert gi.status_code == 400


def test_backups_are_not_listed_kg_only(tmp_path: Path) -> None:
    """Public's own kind: backup and trash copies of a kg.json are never listed."""
    for stem in (LIVE, *BOOKKEEPING):
        for suffix in (".kg.json", ".metadata.json"):
            path = tmp_path / f"{stem}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    client = TestClient(create_app(tmp_path, static_dir=False))
    resp = client.get("/api/artifacts", params={"path": str(tmp_path)})
    assert resp.status_code == 200
    assert {a["relative_path"] for a in resp.json()["artifacts"]} == {f"{LIVE}.kg.json"}


def test_only_the_latest_run_is_listed_kg_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The latest-run filter runs before the per-file publish-date work."""
    for run in ("run_1", "run_2", "run_3"):
        path = tmp_path / f"feeds/f/{run}/metadata/ep.kg.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    dated: list[str] = []

    def spy(base, rel, mtime):
        dated.append(rel)
        return "2026-10-15"

    monkeypatch.setattr(
        "podcast_scraper.server.routes.artifacts.publish_calendar_date_for_artifact_listing", spy
    )
    client = TestClient(create_app(tmp_path, static_dir=False))
    resp = client.get("/api/artifacts", params={"path": str(tmp_path)})
    assert resp.status_code == 200
    latest = ["feeds/f/run_3/metadata/ep.kg.json"]
    assert [a["relative_path"] for a in resp.json()["artifacts"]] == latest
    assert dated == latest


def test_every_member_episode_is_listed_newest_copy_only_kg(tmp_path: Path) -> None:
    """The central membership rule, on kg.json: each episode once, from its newest run."""
    older = "feeds/f/run_ffff0000-0000-0000-0000-000000000000_20260101-000000_aaaa/metadata"
    newer = "feeds/f/run_00000000-0000-0000-0000-00000000ffff_20260201-000000_bbbb/metadata"
    episodes = {
        f"{older}/only_old": "ep_old",
        f"{older}/both": "ep_both",
        f"{newer}/both": "ep_both",
        f"{newer}/only_new": "ep_new",
    }
    for stem, eid in episodes.items():
        path = tmp_path / f"{stem}.kg.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
        (tmp_path / f"{stem}.metadata.json").write_text(
            json.dumps({"feed": {"feed_id": "f"}, "episode": {"episode_id": eid}}),
            encoding="utf-8",
        )
    client = TestClient(create_app(tmp_path, static_dir=False))
    resp = client.get("/api/artifacts", params={"path": str(tmp_path)})
    assert resp.status_code == 200
    kg = {a["relative_path"] for a in resp.json()["artifacts"] if a["kind"] == "kg"}
    assert kg == {f"{older}/only_old.kg.json", f"{newer}/both.kg.json", f"{newer}/only_new.kg.json"}
