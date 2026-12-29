"""Pytest E2E: FastAPI viewer app (``create_app`` + ``TestClient``).

Exercises ``podcast_scraper.server`` in the E2E coverage job (full-package denominator).
Complements integration tests under ``tests/integration/server/``; kept here so CI E2E
coverage includes the HTTP layer.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.search.corpus_search import CorpusSearchOutcome
from podcast_scraper.server.app import create_app

pytestmark = [pytest.mark.e2e, pytest.mark.critical_path]


#: One episode of the app-validation corpus, as the pipeline writes it: metadata, GI, KG, bridge
#: and transcript under ``feeds/<feed>/<run>/``.
_FIXTURE_RUN = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "app-validation-corpus"
    / "v3"
    / "feeds"
    / "p01"
    / "run_20260101-000000"
)
_STEM = "p01_e01"
_RUN = "feeds/p01/run_20260101-000000"


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    """A copy of one episode (a test never writes into a fixture corpus, ``tests._corpus_rows``):
    its ``.metadata.json`` is what the rows import keys on."""
    for sub in ("metadata", "transcripts"):
        dest = tmp_path / _RUN / sub
        dest.mkdir(parents=True)
        for src in sorted((_FIXTURE_RUN / sub).glob(f"{_STEM}.*")):
            if src.is_file():
                shutil.copy2(src, dest / src.name)
    return tmp_path


@pytest.fixture()
def client(corpus: Path) -> TestClient:
    return TestClient(create_app(corpus, static_dir=False))


def _cil_bundle(directory: Path, stem: str, *, episode_id: str, person: str, topic: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    bridge = {
        "schema_version": "3.0",
        "episode_id": episode_id,
        "identities": [
            {
                "id": person,
                "type": "person",
                "sources": {"gi": True, "kg": True},
                "display_name": "P",
                "aliases": [],
            },
            {
                "id": topic,
                "type": "topic",
                "sources": {"gi": True, "kg": True},
                "display_name": "T",
                "aliases": [],
            },
        ],
    }
    gi = {
        "episode_id": episode_id,
        "nodes": [
            {
                "id": "insight-1",
                "type": "Insight",
                "properties": {"text": "Hello", "insight_type": "claim", "position_hint": 0.1},
            },
            {"id": "quote-1", "type": "Quote", "properties": {"text": "said"}},
        ],
        "edges": [
            {"type": "SPOKEN_BY", "from": "quote-1", "to": person},
            {"type": "SUPPORTED_BY", "from": "insight-1", "to": "quote-1"},
            {"type": "ABOUT", "from": "insight-1", "to": topic},
        ],
    }
    kg = {
        "nodes": [
            {
                "id": "ep1",
                "type": "Episode",
                "properties": {"publish_date": "2024-05-01"},
            }
        ],
        "edges": [],
    }
    (directory / f"{stem}.bridge.json").write_text(json.dumps(bridge), encoding="utf-8")
    (directory / f"{stem}.gi.json").write_text(json.dumps(gi), encoding="utf-8")
    (directory / f"{stem}.kg.json").write_text(json.dumps(kg), encoding="utf-8")


@pytest.fixture()
def cil_corpus(tmp_path: Path) -> Path:
    meta = tmp_path / "metadata"
    _cil_bundle(
        meta,
        "ep1",
        episode_id="episode:one",
        person="person:pat",
        topic="topic:science",
    )
    return tmp_path


@pytest.fixture()
def cil_client(cil_corpus: Path) -> TestClient:
    return TestClient(create_app(cil_corpus, static_dir=False))


class TestServerViewerHealthArtifacts:
    def test_health_ok_without_the_insight_stage(self, client: TestClient) -> None:
        """Public alone: healthy, and the CIL query routes (the extension's) are not advertised."""
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body.get("cil_queries_api") is False

    def test_artifacts_lists_the_kg_files(self, client: TestClient, corpus: Path) -> None:
        """Public alone lists its own kind; gi and bridge are listed when the extension is in."""
        resp = client.get("/api/artifacts", params={"path": str(corpus)})
        assert resp.status_code == 200
        assert sorted(a["name"] for a in resp.json()["artifacts"]) == [f"{_STEM}.kg.json"]

    def test_index_stats_no_index(
        self, client: TestClient, corpus: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The staleness reads the corpus rows (plan row 22 search M5), as corpus_ro."""
        from podcast_scraper.db import engines
        from podcast_scraper.db.settings import ENV_CORPUS_RO_URL
        from tests._database import worker_database_url

        url = worker_database_url()
        if url is None:
            pytest.fail("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
        monkeypatch.setenv(ENV_CORPUS_RO_URL, url)
        engines.reset_engines()
        resp = client.get("/api/index/stats", params={"path": str(corpus)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["available"] is False


class TestServerViewerCorpusLibrary:
    def test_corpus_feeds_minimal_metadata(self, tmp_path: Path) -> None:
        """``GET /api/corpus/feeds`` with one flat metadata row."""
        meta = tmp_path / "metadata"
        meta.mkdir()
        episode_doc = {
            "feed": {"feed_id": "e2efeed", "title": "E2E Show"},
            "episode": {
                "episode_id": "ep-e2e",
                "title": "Hello",
                "published_date": "2024-03-10T00:00:00",
            },
            "summary": {
                "title": "Sum",
                "bullets": ["a"],
                "short_summary": "Short.",
            },
        }
        (meta / "row.metadata.json").write_text(
            json.dumps(episode_doc),
            encoding="utf-8",
        )
        (meta / "row.gi.json").write_text("{}", encoding="utf-8")

        app = create_app(tmp_path, static_dir=False)
        http_client = TestClient(app)
        resp = http_client.get("/api/corpus/feeds", params={"path": str(tmp_path)})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["feeds"]) == 1
        assert body["feeds"][0]["feed_id"] == "e2efeed"

        er = http_client.get(
            "/api/corpus/episodes",
            params={"path": str(tmp_path), "limit": 5},
        )
        assert er.status_code == 200
        items = er.json()["items"]
        assert len(items) == 1
        assert items[0]["episode_title"] == "Hello"


class TestServerViewerSearchPatched:
    def test_search_mocked_corpus_search(
        self,
        corpus: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: Dict[str, Any] = {}

        def fake_run(
            output_dir: Path,
            query: str,
            **kwargs: Any,
        ) -> CorpusSearchOutcome:
            captured["output_dir"] = output_dir
            captured["query"] = query
            return CorpusSearchOutcome(
                results=[
                    {
                        "doc_id": "insight:ep1:n1",
                        "score": 0.88,
                        "metadata": {"doc_type": "insight", "episode_id": "ep1"},
                        "text": "hit",
                    }
                ],
                lift_stats={"transcript_hits_returned": 0, "lift_applied": 0},
            )

        monkeypatch.setattr(
            "podcast_scraper.search.capability.run_corpus_search",
            fake_run,
        )
        app = create_app(corpus, static_dir=False)
        http_client = TestClient(app)
        resp = http_client.get(
            "/api/search",
            params={"q": "climate", "path": str(corpus), "top_k": "3"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["error"] is None
        assert len(body["results"]) == 1
        assert captured["query"] == "climate"


class TestServerViewerCorpusTextFile:
    """``GET /api/corpus/text-file`` served from files — inline transcripts and JSON (viewer
    parity). Pinned to files: from rows only a served transcript is found (the class below)."""

    @pytest.fixture(autouse=True)
    def _from_files(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)

    def test_serves_txt_under_corpus_root(self, tmp_path: Path) -> None:
        notes = tmp_path / "notes"
        notes.mkdir()
        (notes / "hello.txt").write_text("transcript body", encoding="utf-8")
        http_client = TestClient(create_app(tmp_path, static_dir=False))
        resp = http_client.get(
            "/api/corpus/text-file",
            params={"path": str(tmp_path), "relpath": "notes/hello.txt"},
        )
        assert resp.status_code == 200
        assert resp.text == "transcript body"
        ctype = (resp.headers.get("content-type") or "").lower()
        assert "text/plain" in ctype

    def test_cleaned_txt_fallback_when_raw_missing(self, tmp_path: Path) -> None:
        transcripts = tmp_path / "transcripts"
        transcripts.mkdir()
        (transcripts / "ep.cleaned.txt").write_text("cleaned-only", encoding="utf-8")
        http_client = TestClient(create_app(tmp_path, static_dir=False))
        resp = http_client.get(
            "/api/corpus/text-file",
            params={"path": str(tmp_path), "relpath": "transcripts/ep.txt"},
        )
        assert resp.status_code == 200
        assert resp.text == "cleaned-only"

    def test_json_uses_json_media_type(self, tmp_path: Path) -> None:
        (tmp_path / "sidecar.json").write_text('{"a": 1}', encoding="utf-8")
        http_client = TestClient(create_app(tmp_path, static_dir=False))
        resp = http_client.get(
            "/api/corpus/text-file",
            params={"path": str(tmp_path), "relpath": "sidecar.json"},
        )
        assert resp.status_code == 200
        assert resp.json() == {"a": 1}
        ctype = (resp.headers.get("content-type") or "").lower()
        assert "application/json" in ctype

    def test_disallowed_suffix_returns_400(self, tmp_path: Path) -> None:
        http_client = TestClient(create_app(tmp_path, static_dir=False))
        resp = http_client.get(
            "/api/corpus/text-file",
            params={"path": str(tmp_path), "relpath": "evil.bin"},
        )
        assert resp.status_code == 400

    def test_missing_file_returns_404(self, tmp_path: Path) -> None:
        http_client = TestClient(create_app(tmp_path, static_dir=False))
        resp = http_client.get(
            "/api/corpus/text-file",
            params={"path": str(tmp_path), "relpath": "missing.txt"},
        )
        assert resp.status_code == 404

    def test_empty_relpath_returns_400(self, tmp_path: Path) -> None:
        http_client = TestClient(create_app(tmp_path, static_dir=False))
        resp = http_client.get(
            "/api/corpus/text-file",
            params={"path": str(tmp_path), "relpath": ""},
        )
        assert resp.status_code == 400


class TestServerViewerCorpusTextFileFromRows:
    """``GET /api/corpus/text-file`` served from rows: a served transcript's path gives its body;
    any other path, a bad suffix included, is not found, and the answer names nothing of it."""

    @pytest.fixture(autouse=True)
    def _from_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")

    def _get(self, corpus: Path, relpath: str) -> Any:
        http_client = TestClient(create_app(corpus, static_dir=False))
        return http_client.get(
            "/api/corpus/text-file", params={"path": str(corpus), "relpath": relpath}
        )

    def _transcript(self, corpus: Path) -> str:
        http_client = TestClient(create_app(corpus, static_dir=False))
        detail = http_client.get(
            "/api/corpus/episodes/detail",
            params={
                "metadata_relpath": f"{_RUN}/metadata/{_STEM}.metadata.json",
                "path": str(corpus),
            },
        )
        assert detail.status_code == 200, detail.text[:300]
        relpath = detail.json()["transcript_relative_path"]
        assert relpath == f"{_RUN}/transcripts/{_STEM}.txt"
        return str(relpath)

    def test_a_served_transcript_path_gives_its_body(self, corpus: Path) -> None:
        resp = self._get(corpus, self._transcript(corpus))
        assert resp.status_code == 200
        want = (corpus / _RUN / "transcripts" / f"{_STEM}.txt").read_text(encoding="utf-8")
        assert resp.text == want
        assert "text/plain" in (resp.headers.get("content-type") or "").lower()

    def test_the_cleaned_variant_is_served_by_its_transcript_path(self, corpus: Path) -> None:
        cleaned = corpus / _RUN / "transcripts" / f"{_STEM}.cleaned.txt"
        cleaned.write_text("Maya: cleaned body.\n", encoding="utf-8")
        relpath = self._transcript(corpus)[: -len(".txt")] + ".cleaned.txt"
        resp = self._get(corpus, relpath)
        assert resp.status_code == 200
        assert resp.text == "Maya: cleaned body.\n"

    @pytest.mark.parametrize("relpath", ["notes/hello.txt", "sidecar.json", "evil.bin"])
    def test_a_path_that_is_no_served_transcript_is_not_found(
        self, corpus: Path, relpath: str
    ) -> None:
        (corpus / "notes").mkdir()
        (corpus / "notes" / "hello.txt").write_text("transcript body", encoding="utf-8")
        (corpus / "sidecar.json").write_text('{"a": 1}', encoding="utf-8")
        (corpus / "evil.bin").write_bytes(b"\x00secret")
        self._transcript(corpus)
        resp = self._get(corpus, relpath)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "File not found."}
