"""Item 76, group B: a stale older-run local file goes only when cold holds the latest run's bytes.

``plan_replace`` marks a group B file ``stale_local`` when the latest run's file is on disk and
its size and sha256 equal cold's; ``--remove-stale`` re-checks that right before each delete,
removes the file and appends a receipt. Group A rows are never hashed.
"""

# mypy: disable-error-code="arg-type"
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper.archive import replace as rp
from podcast_scraper.archive.cli_handlers import parse_archive_argv, run_archive
from podcast_scraper.utils.audio_cache import rel_key_for_guid
from podcast_scraper.utils.storage_backend import LocalStorageBackend

pytestmark = [pytest.mark.unit]

GUID = "guid-stale"
LATEST = b"the-latest-runs-original-bytes!"
SAME_SIZE_OTHER = b"the-latest-runs-original-BYTES!"
STALE = b"older-runs-stale-copy"


class _CountingBackend(LocalStorageBackend):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.sha_calls: List[str] = []

    def sha256_of(self, rel_key: str, scratch_dir: Optional[str] = None) -> Optional[str]:
        self.sha_calls.append(rel_key)
        return super().sha256_of(rel_key, scratch_dir)


def _key(guid: str = GUID) -> str:
    key = rel_key_for_guid(guid, ".mp3")
    assert key is not None
    return key


def _run(corpus: Path, name: str, payload: Optional[bytes], stem: str = "0001-ep") -> Path:
    run_dir = corpus / "feeds" / "somefeed" / name
    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    rel = f"media/{stem}.mp3"
    if payload is not None:
        (run_dir / rel).write_bytes(payload)
    doc: Dict[str, Any] = {"episode": {"guid": GUID}, "content": {"audio_relpath": rel}}
    (run_dir / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    return run_dir / rel


def _setup(tmp_path: Path, cold: bytes, latest: Optional[bytes], stale: bytes = STALE):
    corpus = tmp_path / "corpus"
    stale_path = _run(corpus, "run_20260101-000000_aa", stale)
    latest_path = _run(corpus, "run_20260301-000000_bb", latest)
    archive = tmp_path / "archive"
    (archive / _key()).parent.mkdir(parents=True)
    (archive / _key()).write_bytes(cold)
    return corpus, _CountingBackend(archive), stale_path, latest_path


def _receipts(corpus: Path) -> List[dict]:
    path = corpus / ".podcast_scraper" / rp.STALE_RECEIPTS_FILE
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _b(entries: List[rp.Entry]) -> rp.Entry:
    (entry,) = [e for e in entries if e.group == rp.GROUP_B]
    return entry


class TestPlan:
    def test_cold_holding_the_latest_runs_bytes_makes_the_older_file_stale(self, tmp_path) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entry = _b(rp.plan_replace(str(corpus), backend))
        assert entry.status == rp.STALE_LOCAL and entry.local_path == str(stale)
        assert entry.cold_sha256 == hashlib.sha256(LATEST).hexdigest()

    def test_same_size_other_bytes_is_refused_on_the_sha(self, tmp_path) -> None:
        corpus, backend, _stale, _latest = _setup(tmp_path, cold=SAME_SIZE_OTHER, latest=LATEST)
        entry = _b(rp.plan_replace(str(corpus), backend))
        assert entry.status == rp.REFUSED and "sha256" in entry.reason

    def test_a_latest_file_that_is_not_on_disk_cannot_be_checked(self, tmp_path) -> None:
        corpus, backend, _stale, _latest = _setup(tmp_path, cold=LATEST, latest=None)
        entry = _b(rp.plan_replace(str(corpus), backend))
        assert entry.status != rp.STALE_LOCAL
        assert "cold cannot be checked against the latest run: its file is not on disk" in (
            entry.reason
        )

    def test_a_latest_file_of_another_size_than_cold_is_not_stale(self, tmp_path) -> None:
        corpus, backend, _stale, _latest = _setup(tmp_path, cold=b"older-download", latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        assert _b(entries).status == rp.REFUSED
        assert any(e.group == rp.GROUP_A for e in entries)

    def test_a_group_a_row_is_hashed_once_its_old_object_before_the_swap(self, tmp_path) -> None:
        """Planning hashes no group A row; the apply reads one hash per replaced row, the old
        object's, for the receipt (row 46, option 1)."""
        corpus, backend, _stale, _latest = _setup(tmp_path, cold=b"older-download", latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        assert backend.sha_calls == []
        (a,) = [e for e in entries if e.group == rp.GROUP_A]
        rp.apply_replace(str(corpus), backend, entries)
        assert backend.sha_calls == [a.rel_key]


class TestRemoveStale:
    def test_removes_the_stale_file_and_receipts_it(self, tmp_path) -> None:
        corpus, backend, stale, latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        rp.remove_stale(str(corpus), backend, entries)
        assert _b(entries).status == rp.REMOVED
        assert not stale.exists()
        assert latest.read_bytes() == LATEST
        assert (tmp_path / "archive" / _key()).read_bytes() == LATEST
        (row,) = _receipts(corpus)
        assert row["guid"] == GUID and row["rel_key"] == _key()
        assert row["removed_path"] == str(stale) and row["removed_size"] == len(STALE)
        assert row["removed_sha256"] == hashlib.sha256(STALE).hexdigest()
        assert row["latest_path"] == str(latest)
        assert row["cold_sha256"] == hashlib.sha256(LATEST).hexdigest()
        assert row["removed_at"].endswith("Z")

    def test_a_dry_run_deletes_and_writes_nothing(self, tmp_path) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        report = rp.format_report(entries, applied=False)
        assert stale.exists() and _receipts(corpus) == []
        assert not (corpus / ".podcast_scraper").exists()
        assert "stale_local" in report and str(len(STALE)) in report

    def test_nothing_not_planned_stale_is_removed(self, tmp_path) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=SAME_SIZE_OTHER, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        rp.remove_stale(str(corpus), backend, entries)
        assert stale.exists() and _receipts(corpus) == []

    def test_cold_changed_since_the_plan_refuses(self, tmp_path) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        cold = tmp_path / "archive" / _key()
        cold.write_bytes(SAME_SIZE_OTHER)
        os.utime(cold, (1, 1))
        rp.remove_stale(str(corpus), backend, entries)
        assert _b(entries).status == rp.REFUSED and "cold changed" in _b(entries).reason
        assert stale.exists() and _receipts(corpus) == []

    def test_a_latest_file_changed_since_the_plan_refuses(self, tmp_path) -> None:
        corpus, backend, stale, latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        latest.write_bytes(SAME_SIZE_OTHER)
        rp.remove_stale(str(corpus), backend, entries)
        assert _b(entries).status == rp.REFUSED and "latest" in _b(entries).reason
        assert stale.exists() and _receipts(corpus) == []

    def test_a_same_size_rewrite_of_the_stale_file_refuses(self, tmp_path) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        stale.write_bytes(STALE.upper())
        rp.remove_stale(str(corpus), backend, entries)
        assert _b(entries).status == rp.REFUSED and "stale file" in _b(entries).reason
        assert stale.read_bytes() == STALE.upper() and _receipts(corpus) == []

    def test_a_stale_file_changed_since_the_plan_refuses(self, tmp_path) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        stale.write_bytes(STALE + b"more")
        rp.remove_stale(str(corpus), backend, entries)
        assert _b(entries).status == rp.REFUSED
        assert stale.exists() and _receipts(corpus) == []

    def test_the_latest_file_is_never_removed(self, tmp_path) -> None:
        corpus, backend, _stale, latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)
        _b(entries).local_path = str(latest)
        rp.remove_stale(str(corpus), backend, entries)
        assert latest.exists() and _b(entries).status == rp.REFUSED and _receipts(corpus) == []


class TestCli:
    def _args(self, tmp_path: Path, extra: List[str]):
        return parse_archive_argv(
            [
                "replace",
                "--corpus",
                str(tmp_path / "corpus"),
                "--local-root",
                str(tmp_path / "archive"),
                *extra,
            ]
        )

    def test_without_remove_stale_nothing_is_deleted_even_with_apply(self, tmp_path, capsys):
        _corpus, _backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        assert run_archive(self._args(tmp_path, ["--apply"])) == 0
        assert stale.exists()
        assert "stale_local" in capsys.readouterr().out

    def test_remove_stale_removes_and_exits_zero(self, tmp_path, capsys) -> None:
        corpus, _backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        assert run_archive(self._args(tmp_path, ["--remove-stale"])) == 0
        assert not stale.exists() and len(_receipts(corpus)) == 1
        assert "1 removed" in capsys.readouterr().out

    def test_a_refused_removal_exits_one(self, tmp_path, monkeypatch) -> None:
        _corpus, _backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        real = rp.plan_replace

        def plan_then_change(corpus_dir, backend):
            entries = real(corpus_dir, backend)
            stale.write_bytes(STALE + b"more")
            return entries

        monkeypatch.setattr(rp, "plan_replace", plan_then_change)
        assert run_archive(self._args(tmp_path, ["--remove-stale"])) == 1
        assert stale.exists()


class TestReceiptBeforeDelete:
    def test_a_receipt_that_cannot_be_written_removes_nothing(self, tmp_path, monkeypatch) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)

        def no_receipt(*_a: Any, **_k: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(rp, "_append_receipt", no_receipt)
        rp.remove_stale(str(corpus), backend, entries)
        assert stale.exists()
        assert _b(entries).status == rp.FAILED and "nothing removed" in _b(entries).reason

    def test_a_delete_that_fails_is_receipted_as_not_removed(self, tmp_path, monkeypatch) -> None:
        corpus, backend, stale, _latest = _setup(tmp_path, cold=LATEST, latest=LATEST)
        entries = rp.plan_replace(str(corpus), backend)

        def no_remove(_path: str) -> None:
            raise OSError("read-only")

        monkeypatch.setattr(rp.os, "remove", no_remove)
        rp.remove_stale(str(corpus), backend, entries)
        assert stale.exists() and _b(entries).status == rp.FAILED
        first, second = _receipts(corpus)
        assert first["removed_path"] == str(stale)
        assert second == {
            "guid": GUID,
            "rel_key": _key(),
            "status": "not_removed",
            "error": "read-only",
        }
