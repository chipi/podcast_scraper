"""Pytest E2E: ``archive replace`` against a real corpus on disk and a real local cold archive.

Drives ``archive/replace.py`` through the ``archive replace`` CLI handler (``--apply`` and
``--remove-stale``) and its public functions (``plan_replace``, ``apply_replace``,
``remove_stale``, ``format_report``). Cold is a ``LocalStorageBackend`` directory; every
audio payload is synthetic bytes.
"""

from __future__ import annotations

import json
import os
import stat as stat_mod
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper.archive import replace as rp
from podcast_scraper.archive.cli_handlers import parse_archive_argv, run_archive
from podcast_scraper.utils.audio_cache import rel_key_for_guid
from podcast_scraper.utils.storage_backend import LocalStorageBackend, StorageBackendError

pytestmark = [pytest.mark.e2e, pytest.mark.critical_path]

GUID = "guid-e2e-replace"
OLD = b"older-download-from-the-publisher"
NEW = b"the-latest-runs-original-bytes!"
OTHER = b"an-older-runs-file-of-other-size-xx"
SAME_SIZE_AS_NEW = b"X" * len(NEW)
RUN_OLD = "run_20260101-000000_aa"
RUN_NEW = "run_20260301-000000_bb"


def _key(guid: str = GUID, ext: str = ".mp3") -> str:
    key = rel_key_for_guid(guid, ext)
    assert key is not None
    return key


def _run(
    corpus: Path,
    name: str,
    payload: Optional[bytes],
    *,
    stem: str = "0001-ep",
    ext: str = ".mp3",
    guid: str = GUID,
) -> Path:
    run_dir = corpus / "feeds" / "somefeed" / name
    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    rel = f"media/{stem}{ext}"
    if payload is not None:
        (run_dir / rel).write_bytes(payload)
    doc: Dict[str, Any] = {"episode": {"guid": guid}, "content": {"audio_relpath": rel}}
    (run_dir / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    return run_dir / rel


def _cold(archive: Path, payload: bytes, guid: str = GUID) -> str:
    key = _key(guid)
    (archive / key).parent.mkdir(parents=True, exist_ok=True)
    (archive / key).write_bytes(payload)
    return key


def _lines(corpus: Path, name: str) -> List[dict]:
    path = corpus / ".podcast_scraper" / name
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _cli(corpus: Path, archive: Path, *extra: str) -> int:
    return run_archive(
        parse_archive_argv(
            ["replace", "--corpus", str(corpus), "--local-root", str(archive), *extra]
        )
    )


class _Backend(LocalStorageBackend):
    """The real local backend with one injectable misbehaviour."""

    def __init__(self, root: Path, **opts: Any) -> None:
        super().__init__(root)
        self.opts = opts

    def replace(self, src_path: str, rel_key: str) -> Any:
        if self.opts.get("raises"):
            raise StorageBackendError("the verified new bytes are kept at tmp")
        if self.opts.get("fail"):
            return None
        done = super().replace(src_path, rel_key)
        if self.opts.get("shrink_after"):
            (self.root / rel_key).write_bytes(b"s")
        return done

    def stat(self, rel_key: str) -> Any:
        if self.opts.get("stat_raises"):
            raise RuntimeError("backend exploded")
        return super().stat(rel_key)


class TestGroupAViaCli:
    def test_dry_run_lists_and_writes_nothing(self, tmp_path: Path, capsys) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_NEW, NEW)
        key = _cold(archive, OLD)
        assert _cli(corpus, archive) == 0
        out = capsys.readouterr().out
        assert "would_replace" in out and key in out and "dry run, nothing written" in out
        assert (archive / key).read_bytes() == OLD
        assert not (corpus / ".podcast_scraper").exists()

    def test_apply_overwrites_cold_and_receipts(self, tmp_path: Path, capsys) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_NEW, NEW)
        key = _cold(archive, OLD)
        assert _cli(corpus, archive, "--apply") == 0
        assert (archive / key).read_bytes() == NEW
        (row,) = _lines(corpus, rp.RECEIPTS_FILE)
        assert row["old_size"] == len(OLD) and row["new_size"] == len(NEW)
        assert row["guid"] == GUID and row["origin"] == "archive_replace_latest_run"
        assert "1 replaced" in capsys.readouterr().out
        assert _cli(corpus, archive, "--apply") == 0
        assert len(_lines(corpus, rp.RECEIPTS_FILE)) == 1

    def test_refused_group_a_exits_1_and_cold_is_unchanged(self, tmp_path: Path, capsys) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_NEW, NEW, ext=".wav")
        key = _cold(archive, OLD)
        assert _cli(corpus, archive, "--apply") == 1
        assert "extension differs" in capsys.readouterr().out
        assert (archive / key).read_bytes() == OLD
        assert _lines(corpus, rp.RECEIPTS_FILE) == []


class TestPlan:
    def test_matching_size_and_uncold_keys_are_not_listed(self, tmp_path: Path) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_NEW, SAME_SIZE_AS_NEW)
        _run(corpus, RUN_NEW, NEW, stem="0002-ep", guid="guid-not-in-cold")
        _cold(archive, NEW)
        assert rp.plan_replace(str(corpus), LocalStorageBackend(archive)) == []

    def test_empty_local_file_is_refused(self, tmp_path: Path) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_NEW, b"")
        _cold(archive, OLD)
        (entry,) = rp.plan_replace(str(corpus), LocalStorageBackend(archive))
        assert (entry.status, entry.reason) == (rp.REFUSED, "the local file is empty")

    def test_ambiguous_latest_run_is_refused_unless_sizes_agree(self, tmp_path: Path) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, "run_20260301-000000_aa", NEW)
        _run(corpus, "run_20260301-000000_bb", OTHER)
        _cold(archive, OLD)
        backend = LocalStorageBackend(archive)
        (entry,) = rp.plan_replace(str(corpus), backend)
        assert entry.status == rp.REFUSED and "latest run cannot be told" in entry.reason
        assert rp.apply_replace(str(corpus), backend, [entry])[0].status == rp.REFUSED
        _cold(archive, NEW)
        # NEW and OTHER differ in size, so one of them still differs from cold
        assert rp.plan_replace(str(corpus), backend)[0].status == rp.REFUSED
        (archive / _key()).write_bytes(OTHER)
        (corpus / "feeds/somefeed/run_20260301-000000_aa/media/0001-ep.mp3").write_bytes(OTHER)
        assert rp.plan_replace(str(corpus), backend) == []

    def test_one_failing_guid_does_not_end_the_listing(self, tmp_path: Path) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_NEW, NEW)
        _cold(archive, OLD)
        broken = _Backend(archive, stat_raises=True)
        assert rp.plan_replace(str(corpus), broken) == []


class TestApplyRefusals:
    def _planned(self, tmp_path: Path, **opts: Any):
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        local = _run(corpus, RUN_NEW, NEW)
        key = _cold(archive, OLD)
        backend = _Backend(archive, **opts)
        entries = rp.plan_replace(str(corpus), backend)
        assert [e.status for e in entries] == [rp.WOULD_REPLACE]
        return corpus, archive, key, local, backend, entries

    def test_cold_removed_since_the_listing(self, tmp_path: Path) -> None:
        corpus, archive, key, _l, backend, entries = self._planned(tmp_path)
        (archive / key).unlink()
        (entry,) = rp.apply_replace(str(corpus), backend, entries)
        assert (entry.status, entry.reason) == (rp.REFUSED, "the cold object cannot be read")

    def test_cold_changed_since_the_listing(self, tmp_path: Path) -> None:
        corpus, archive, key, _l, backend, entries = self._planned(tmp_path)
        (archive / key).write_bytes(OLD + b"-changed")
        (entry,) = rp.apply_replace(str(corpus), backend, entries)
        assert (entry.status, entry.reason) == (rp.REFUSED, "cold changed since the listing")
        assert (archive / key).read_bytes() == OLD + b"-changed"

    def test_local_file_changed_since_the_listing(self, tmp_path: Path) -> None:
        corpus, archive, key, local, backend, entries = self._planned(tmp_path)
        local.write_bytes(NEW + b"-grew")
        (entry,) = rp.apply_replace(str(corpus), backend, entries)
        assert entry.reason == "the local file changed since the listing"
        assert (archive / key).read_bytes() == OLD

    def test_backend_returning_nothing_is_failed(self, tmp_path: Path) -> None:
        corpus, archive, key, _l, backend, entries = self._planned(tmp_path, fail=True)
        (entry,) = rp.apply_replace(str(corpus), backend, entries)
        assert entry.status == rp.FAILED and "cold unchanged" in entry.reason
        assert (archive / key).read_bytes() == OLD
        assert _lines(corpus, rp.RECEIPTS_FILE) == []

    def test_backend_error_is_reported_with_its_message(self, tmp_path: Path) -> None:
        corpus, _a, _k, _l, backend, entries = self._planned(tmp_path, raises=True)
        (entry,) = rp.apply_replace(str(corpus), backend, entries)
        assert entry.status == rp.FAILED and "kept at tmp" in entry.reason

    def test_stored_size_that_is_not_the_locals_is_failed(self, tmp_path: Path) -> None:
        corpus, _a, _k, _l, backend, entries = self._planned(tmp_path, shrink_after=True)
        (entry,) = rp.apply_replace(str(corpus), backend, entries)
        assert entry.status == rp.FAILED and "after the move" in entry.reason

    def test_unwritable_receipt_marks_the_replace_failed_with_the_row(self, tmp_path: Path) -> None:
        corpus, archive, key, _l, backend, entries = self._planned(tmp_path)
        (corpus / ".podcast_scraper").write_text("a file where the receipts dir goes")
        (entry,) = rp.apply_replace(str(corpus), backend, entries)
        assert entry.status == rp.FAILED and "REPLACED but the receipt" in entry.reason
        assert (archive / key).read_bytes() == NEW

    def test_entries_that_are_not_would_replace_are_skipped(self, tmp_path: Path) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        entry = rp.Entry(GUID, _cold(archive, OLD), rp.GROUP_A, rp.REFUSED, len(OLD))
        assert rp.apply_replace(str(corpus), LocalStorageBackend(archive), [entry]) == [entry]
        assert entry.status == rp.REFUSED


class TestGroupB:
    def _stale(self, tmp_path: Path):
        """Latest run's file equals cold; an older run holds a different file."""
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        stale = _run(corpus, RUN_OLD, OTHER)
        latest = _run(corpus, RUN_NEW, NEW)
        key = _cold(archive, NEW)
        return corpus, archive, key, stale, latest, LocalStorageBackend(archive)

    def test_stale_copy_is_listed_then_removed_via_cli(self, tmp_path: Path, capsys) -> None:
        corpus, archive, key, stale, latest, _b = self._stale(tmp_path)
        assert _cli(corpus, archive) == 0
        out = capsys.readouterr().out
        assert "stale_local" in out and "--remove-stale would remove 1 stale local file(s)" in out
        assert stale.exists()
        assert _cli(corpus, archive, "--remove-stale") == 0
        out = capsys.readouterr().out
        assert "1 removed" in out and "--remove-stale would remove" not in out
        assert not stale.exists() and latest.read_bytes() == NEW
        assert (archive / key).read_bytes() == NEW
        (row,) = _lines(corpus, rp.STALE_RECEIPTS_FILE)
        assert row["removed_path"] == str(stale) and row["removed_size"] == len(OTHER)
        assert _lines(corpus, rp.RECEIPTS_FILE) == []

    def test_group_b_is_never_written_to_cold_by_apply(self, tmp_path: Path) -> None:
        corpus, archive, key, stale, _l, backend = self._stale(tmp_path)
        entries = rp.apply_replace(str(corpus), backend, rp.plan_replace(str(corpus), backend))
        assert [e.status for e in entries] == [rp.STALE_LOCAL]
        assert stale.read_bytes() == OTHER and (archive / key).read_bytes() == NEW

    def test_cold_that_differs_from_the_latest_run_is_refused(self, tmp_path: Path) -> None:
        corpus, archive, key, _s, _l, backend = self._stale(tmp_path)
        (archive / key).write_bytes(SAME_SIZE_AS_NEW)
        (entry,) = rp.plan_replace(str(corpus), backend)
        assert entry.status == rp.REFUSED and "sha256 differs" in entry.reason
        (archive / key).write_bytes(OLD)
        statuses = {e.group: e for e in rp.plan_replace(str(corpus), backend)}
        assert statuses[rp.GROUP_A].status == rp.WOULD_REPLACE
        assert "the sizes differ" in statuses[rp.GROUP_B].reason

    def test_missing_latest_file_is_report_only(self, tmp_path: Path) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_OLD, OTHER)
        _run(corpus, RUN_NEW, None)
        _cold(archive, NEW)
        (entry,) = rp.plan_replace(str(corpus), LocalStorageBackend(archive))
        assert entry.status == rp.REPORT_ONLY and "not on disk" in entry.reason
        assert rp.remove_stale(str(corpus), LocalStorageBackend(archive), [entry]) == []

    def test_unreadable_stale_file_is_refused(self, tmp_path: Path) -> None:
        corpus, archive, key, stale, _l, backend = self._stale(tmp_path)
        stale.chmod(0)
        try:
            if os.access(stale, os.R_OK):
                pytest.skip("permission bits are not enforced here")
            (entry,) = rp.plan_replace(str(corpus), backend)
        finally:
            stale.chmod(stat_mod.S_IRUSR | stat_mod.S_IWUSR)
        assert entry.status == rp.REFUSED and "cannot be read" in entry.reason

    def test_one_verdict_covers_every_older_file_of_the_guid(self, tmp_path: Path) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        _run(corpus, RUN_OLD, OTHER)
        _run(corpus, "run_20260201-000000_cc", OLD)
        _run(corpus, RUN_NEW, NEW)
        _cold(archive, NEW)
        entries = rp.plan_replace(str(corpus), LocalStorageBackend(archive))
        assert [e.status for e in entries] == [rp.STALE_LOCAL, rp.STALE_LOCAL]
        assert len({e.local_path for e in entries}) == 2


class TestRemoveStaleRechecks:
    def _planned(self, tmp_path: Path):
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        stale = _run(corpus, RUN_OLD, OTHER)
        latest = _run(corpus, RUN_NEW, NEW)
        key = _cold(archive, NEW)
        backend = LocalStorageBackend(archive)
        entries = rp.plan_replace(str(corpus), backend)
        assert [e.status for e in entries] == [rp.STALE_LOCAL]
        return corpus, archive, key, stale, latest, backend, entries

    def _refused(self, corpus, backend, entries, why: str, stale: Path) -> None:
        tried = rp.remove_stale(str(corpus), backend, entries)
        assert [e.status for e in tried] == [rp.REFUSED]
        assert why in tried[0].reason
        assert stale.exists()
        assert _lines(corpus, rp.STALE_RECEIPTS_FILE) == []

    def test_cold_content_changed(self, tmp_path: Path) -> None:
        corpus, archive, key, stale, _l, backend, entries = self._planned(tmp_path)
        (archive / key).write_bytes(SAME_SIZE_AS_NEW)
        self._refused(corpus, backend, entries, "cold changed since the listing", stale)

    def test_latest_file_changed_with_the_same_size(self, tmp_path: Path) -> None:
        corpus, _a, _k, stale, latest, backend, entries = self._planned(tmp_path)
        latest.write_bytes(SAME_SIZE_AS_NEW)
        self._refused(corpus, backend, entries, "the latest run's file changed", stale)

    def test_stale_file_changed_with_the_same_size(self, tmp_path: Path) -> None:
        corpus, _a, _k, stale, _l, backend, entries = self._planned(tmp_path)
        stale.write_bytes(b"Z" * len(OTHER))
        self._refused(corpus, backend, entries, "the stale file changed", stale)

    def test_a_file_that_vanished_is_refused_as_unreadable(self, tmp_path: Path) -> None:
        corpus, _a, _k, stale, latest, backend, entries = self._planned(tmp_path)
        latest.unlink()
        self._refused(corpus, backend, entries, "a sha256 could not be read", stale)

    def test_cold_timestamp_changed_with_the_same_bytes(self, tmp_path: Path) -> None:
        corpus, archive, key, stale, _l, backend, entries = self._planned(tmp_path)
        os.utime(archive / key, (1_000_000_000, 1_000_000_000))
        self._refused(corpus, backend, entries, "cold changed since the listing", stale)

    def test_plan_without_a_file_or_naming_the_latest_file_is_refused(self, tmp_path: Path) -> None:
        corpus, _a, _k, stale, latest, backend, entries = self._planned(tmp_path)
        entries[0].latest_path = None
        self._refused(corpus, backend, entries, "names no stale file", stale)
        entries[0].status, entries[0].latest_path = rp.STALE_LOCAL, str(latest)
        entries[0].local_path = str(latest)
        self._refused(corpus, backend, entries, "is the latest run's file", stale)

    def test_receipt_that_cannot_be_written_removes_nothing(self, tmp_path: Path) -> None:
        corpus, _a, _k, stale, _l, backend, entries = self._planned(tmp_path)
        (corpus / ".podcast_scraper").write_text("a file where the receipts dir goes")
        (entry,) = rp.remove_stale(str(corpus), backend, entries)
        assert entry.status == rp.FAILED and "nothing removed" in entry.reason
        assert stale.exists()

    def test_a_delete_that_fails_is_failed_and_receipted(self, tmp_path: Path) -> None:
        corpus, _a, _k, stale, _l, backend, entries = self._planned(tmp_path)
        media = stale.parent
        media.chmod(stat_mod.S_IRUSR | stat_mod.S_IXUSR)
        try:
            if os.access(media, os.W_OK):
                pytest.skip("directory permissions are not enforced here")
            (entry,) = rp.remove_stale(str(corpus), backend, entries)
        finally:
            media.chmod(stat_mod.S_IRWXU)
        assert entry.status == rp.FAILED and "not removed" in entry.reason
        assert stale.exists()
        rows = _lines(corpus, rp.STALE_RECEIPTS_FILE)
        assert [r.get("status") for r in rows] == [None, "not_removed"]

    def test_cli_remove_stale_deletes_the_older_file_and_exits_0(
        self, tmp_path: Path, capsys
    ) -> None:
        corpus, archive = tmp_path / "corpus", tmp_path / "archive"
        stale = _run(corpus, RUN_OLD, OTHER)
        _run(corpus, RUN_NEW, NEW)
        _cold(archive, NEW)
        assert _cli(corpus, archive, "--remove-stale") == 0
        assert not stale.exists()
        assert "1 removed" in capsys.readouterr().out


class TestFormatReport:
    def test_report_totals_and_dry_run_marker(self) -> None:
        entries = [
            rp.Entry("g1", "k1", rp.GROUP_A, rp.WOULD_REPLACE, 5, local_size=7),
            rp.Entry("g2", "k2", rp.GROUP_A, rp.REFUSED, 5, reason="why"),
            rp.Entry("g3", "k3", rp.GROUP_B, rp.STALE_LOCAL, 5, local_path="p", local_size=11),
        ]
        text = rp.format_report(entries, applied=False)
        assert "1 would_replace" in text and "1 refused" in text and "-- why" in text
        assert "dry run, nothing written" in text
        assert "would remove 1 stale local file(s), freeing 11 bytes" in text
        done = rp.format_report(entries, applied=True, remove_stale=True)
        assert "dry run" not in done and "would remove" not in done
