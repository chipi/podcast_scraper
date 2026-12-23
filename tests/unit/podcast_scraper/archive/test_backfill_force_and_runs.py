"""Item 76: ``archive backfill --force`` must not report a write it did not make, and a harvest
must take the audio of the guid's latest run.

Prod, 2026-12-23: 19 ``backfill_harvest_local`` provenance rows record more or fewer bytes than
cold holds. ``store_via`` dedupes on key existence (``RcloneStorageBackend.upload`` returns True
without writing when the key exists), so a harvest or a ``--force`` re-fetch of an existing key
wrote nothing and still reported HARVESTED/STORED and appended a provenance row. These tests use a
backend that dedupes as the real one does; the older ``_FakeBackend`` of ``test_backfill``
overwrites on upload, which is why its ``--force`` test passed.
"""

# mypy: disable-error-code="arg-type"
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper.archive import backfill as bf
from podcast_scraper.utils.audio_cache import rel_key_for_guid

pytestmark = [pytest.mark.unit]

GUID = "guid-force"


def _key(guid: str = GUID, ext: str = ".mp3") -> str:
    key = rel_key_for_guid(guid, ext)
    assert key is not None
    return key


class _DedupeBackend:
    """Stores like the real backends: ``upload`` of an existing key succeeds and writes nothing."""

    def __init__(self, preloaded: Optional[Dict[str, bytes]] = None) -> None:
        self.store: Dict[str, bytes] = dict(preloaded or {})
        self.writes: List[str] = []

    def exists(self, rel_key: str) -> bool:
        return rel_key in self.store

    def size(self, rel_key: str) -> Optional[int]:
        blob = self.store.get(rel_key)
        return len(blob) if blob else None

    def upload(self, src_path: str, rel_key: str) -> bool:
        if rel_key in self.store:
            return True
        with open(src_path, "rb") as fh:
            self.store[rel_key] = fh.read()
        self.writes.append(rel_key)
        return True

    def download(self, rel_key: str, dest_path: str) -> bool:  # pragma: no cover - unused
        return False


class _Resp:
    def __init__(self, payload: bytes) -> None:
        self._payload, self._sent = payload, False

    def read(self, _n: int = -1) -> bytes:
        if self._sent:
            return b""
        self._sent = True
        return self._payload

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_a: Any) -> None:
        return None


def _opener(payload: bytes = b"downloaded-bytes"):
    def _open(_req: Any, timeout: int = 0) -> _Resp:  # noqa: ARG001
        return _Resp(payload)

    return _open


def _ep() -> Dict[str, Any]:
    return {
        "guid": GUID,
        "title": "An Episode",
        "feed_title": "Feed",
        "media_url": "https://cdn.example.com/ep.mp3",
        "media_type": "audio/mpeg",
    }


def _run(
    corpus: Path,
    name: str,
    guid: str,
    payload: bytes,
    *,
    stamp: Optional[str] = None,
    stem: str = "0001-ep",
    write_media: bool = True,
    ext: str = ".mp3",
) -> Path:
    """One run dir holding the episode's metadata and (optionally) its media file."""
    run_dir = corpus / "feeds" / "somefeed" / name
    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    rel = f"media/{stem}{ext}"
    if write_media:
        (run_dir / rel).write_bytes(payload)
    doc: Dict[str, Any] = {"episode": {"guid": guid}, "content": {"audio_relpath": rel}}
    if stamp:
        doc["processing"] = {"processing_timestamp": stamp}
    (run_dir / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    return run_dir / rel


def _provenance(corpus: Path) -> List[dict]:
    path = corpus / ".podcast_scraper" / "audio-archive-provenance.jsonl"
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class TestForceIsHonest:
    def test_force_over_an_existing_key_does_not_report_a_store_it_did_not_make(
        self, tmp_path: Path
    ) -> None:
        backend = _DedupeBackend({_key(): b"older-download"})
        out = bf.backfill_episode(
            _ep(), backend, corpus_dir=str(tmp_path), force=True, opener=_opener()
        )
        assert out.outcome not in (bf.STORED, bf.HARVESTED)
        assert backend.store == {_key(): b"older-download"}
        assert _provenance(tmp_path) == []

    def test_force_over_an_existing_key_does_not_report_a_harvest_it_did_not_make(
        self, tmp_path: Path
    ) -> None:
        _run(tmp_path, "run_20260101T000000Z", GUID, b"local-original-bytes")
        lookup = bf.build_local_lookup(str(tmp_path))
        backend = _DedupeBackend({_key(): b"older-download"})
        out = bf.backfill_episode(
            _ep(),
            backend,
            corpus_dir=str(tmp_path),
            force=True,
            local_lookup=lookup,
            opener=_opener(),
        )
        assert out.outcome not in (bf.STORED, bf.HARVESTED)
        assert backend.store == {_key(): b"older-download"}
        assert _provenance(tmp_path) == []

    def test_the_refusal_is_named_and_carries_the_key(self, tmp_path: Path) -> None:
        backend = _DedupeBackend({_key(): b"older-download"})
        out = bf.backfill_episode(
            _ep(), backend, corpus_dir=str(tmp_path), force=True, opener=_opener()
        )
        assert out.outcome == "refused_exists"
        assert out.rel_key == _key()
        assert "archive replace" in (out.detail or "")

    def test_the_result_summary_counts_the_refusals(self) -> None:
        report = bf.BackfillReport(
            outcomes=[bf.EpisodeOutcome("g", "T", "F", "refused_exists", rel_key="k")]
        )
        assert "1 refused" in bf.format_result(report)

    def test_force_with_nothing_in_cold_still_stores(self, tmp_path: Path) -> None:
        backend = _DedupeBackend()
        out = bf.backfill_episode(
            _ep(), backend, corpus_dir=str(tmp_path), force=True, opener=_opener(b"fresh")
        )
        assert out.outcome == bf.STORED
        assert backend.store == {_key(): b"fresh"}


class TestHarvestTakesTheLatestRun:
    def test_two_runs_of_one_guid_harvest_the_later_runs_file_only(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260101T000000Z_aaaaaaaa", GUID, b"old-download")
        newer = _run(tmp_path, "run_20260301T000000Z_bbbbbbbb", GUID, b"newer-download-longer")
        lookup = bf.build_local_lookup(str(tmp_path))
        assert lookup(GUID) == str(newer)

        backend = _DedupeBackend()
        out = bf.backfill_episode(
            _ep(), backend, corpus_dir=str(tmp_path), local_lookup=lookup, opener=_opener()
        )
        assert out.outcome == bf.HARVESTED
        assert backend.store == {_key(): b"newer-download-longer"}
        assert backend.writes == [_key()]

    def test_when_the_latest_runs_file_is_gone_an_older_runs_is_not_harvested(
        self, tmp_path: Path
    ) -> None:
        _run(tmp_path, "run_20260101T000000Z_aaaaaaaa", GUID, b"old-download")
        _run(tmp_path, "run_20260301T000000Z_bbbbbbbb", GUID, b"", write_media=False)
        lookup = bf.build_local_lookup(str(tmp_path))
        assert lookup(GUID) is None
