"""Item 76: ``archive replace`` overwrites a cold object only with the latest run's local file.

Groups from prod (2026-12-23, 31 local files whose size differs from cold's): A, the local file is
the latest run's; B, an older run's. A replaces through the backend's verified path and is
receipted; B is reported and never written.
"""

# mypy: disable-error-code="arg-type"
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper.archive import replace as rp
from podcast_scraper.archive.cli_handlers import parse_archive_argv, run_archive
from podcast_scraper.utils.audio_cache import rel_key_for_guid
from podcast_scraper.utils.storage_backend import (
    ColdStat,
    Replaced,
    StorageBackendError,
)

pytestmark = [pytest.mark.unit]

GUID = "guid-replace"
OLD = b"older-download-from-the-publisher"
NEW = b"the-latest-runs-original-bytes!"


def _key(guid: str = GUID, ext: str = ".mp3") -> str:
    key = rel_key_for_guid(guid, ext)
    assert key is not None
    return key


class _FakeBackend:
    """Stores bytes by key; ``replace`` follows the real contract: it writes, or it changes nothing.
    ``fail`` makes it write nothing; ``raises`` makes it raise; ``on_replace`` runs first.
    ``unreadable`` set makes ``stat`` answer ``None``, as a cold object that cannot be read."""

    def __init__(self, preloaded: Optional[Dict[str, bytes]] = None, **opts: Any) -> None:
        self.store: Dict[str, bytes] = dict(preloaded or {})
        self.replace_calls: List[str] = []
        self.opts = opts
        self.unreadable = False

    def exists(self, rel_key: str) -> bool:
        return rel_key in self.store

    def size(self, rel_key: str) -> Optional[int]:
        blob = self.store.get(rel_key)
        return len(blob) if blob else None

    def stat(self, rel_key: str) -> Optional[ColdStat]:
        if self.unreadable:
            return None
        blob = self.store.get(rel_key)
        return ColdStat(len(blob), "2026-08-25T03:00:00Z") if blob else None

    def sha256_of(self, rel_key: str, scratch_dir: Optional[str] = None) -> Optional[str]:
        if self.opts.get("hash_raises"):
            raise StorageBackendError("the remote did not answer")
        blob = self.store.get(rel_key)
        if blob is None or self.opts.get("no_hash"):
            return None
        return hashlib.sha256(blob).hexdigest()

    def replace(self, src_path: str, rel_key: str) -> Optional[Replaced]:
        self.replace_calls.append(rel_key)
        if self.opts.get("on_replace"):
            self.opts["on_replace"](self)
        if self.opts.get("raises"):
            raise StorageBackendError("the verified new bytes are kept at tmp")
        if self.opts.get("fail"):
            return None
        data = Path(src_path).read_bytes()
        self.store[rel_key] = data
        return Replaced(hashlib.sha256(data).hexdigest(), "k.1234abcd.backup")


def _run(
    corpus: Path,
    name: str,
    payload: Optional[bytes],
    *,
    stamp: Optional[str] = None,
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
    if stamp:
        doc["processing"] = {"processing_timestamp": stamp}
    (run_dir / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    return run_dir / rel


def _receipts(corpus: Path) -> List[dict]:
    path = corpus / ".podcast_scraper" / rp.RECEIPTS_FILE
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _nothing_else_written(corpus: Path) -> bool:
    return not (corpus / ".podcast_scraper").exists()


class TestGroupA:
    def test_the_latest_runs_local_file_overwrites_a_differing_cold_object(
        self, tmp_path: Path
    ) -> None:
        _run(tmp_path, "run_20260101-000000_aa", b"x" * 7)
        newest = _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD})

        entries = rp.plan_replace(str(tmp_path), backend)
        assert [(e.group, e.status, e.local_path) for e in entries if e.group == "A"] == [
            ("A", rp.WOULD_REPLACE, str(newest))
        ]
        rp.apply_replace(str(tmp_path), backend, entries)

        assert backend.store == {_key(): NEW}
        (entry,) = [e for e in entries if e.group == "A"]
        assert entry.status == rp.REPLACED

    def test_a_receipt_records_what_was_overwritten_and_what_was_written(
        self, tmp_path: Path
    ) -> None:
        newest = _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD})
        rp.apply_replace(str(tmp_path), backend, rp.plan_replace(str(tmp_path), backend))
        (row,) = _receipts(tmp_path)
        assert row["rel_key"] == _key()
        assert row["old_size"] == len(OLD)
        assert row["old_modtime"] == "2026-08-25T03:00:00Z"
        assert row["new_size"] == len(NEW)
        assert row["new_sha256"] == hashlib.sha256(NEW).hexdigest()
        assert row["source_path"] == str(newest)
        # The old bytes are gone once the replace succeeds: the receipt says what they were
        # (row 46, option 1), and names the swap key as what it was, not as an undo.
        assert row["old_sha256"] == hashlib.sha256(OLD).hexdigest()
        assert row["swap_key"] == "k.1234abcd.backup"
        assert "backup_key" not in row

    @pytest.mark.parametrize("opt", ["no_hash", "hash_raises"])
    def test_a_replace_whose_old_sha256_cannot_be_read_is_refused(
        self, tmp_path: Path, opt: str
    ) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD}, **{opt: True})
        entries = rp.apply_replace(str(tmp_path), backend, rp.plan_replace(str(tmp_path), backend))
        (entry,) = [e for e in entries if e.group == "A"]
        assert entry.status == rp.REFUSED and "sha256" in entry.reason
        assert backend.replace_calls == [] and backend.store == {_key(): OLD}
        assert not (tmp_path / ".podcast_scraper" / rp.RECEIPTS_FILE).exists()

    def test_a_replace_appends_a_provenance_row_a_failed_one_does_not(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        prov = tmp_path / ".podcast_scraper" / "audio-archive-provenance.jsonl"
        failing = _FakeBackend({_key(): OLD}, fail=True)
        rp.apply_replace(str(tmp_path), failing, rp.plan_replace(str(tmp_path), failing))
        assert not prov.exists()
        backend = _FakeBackend({_key(): OLD})
        rp.apply_replace(str(tmp_path), backend, rp.plan_replace(str(tmp_path), backend))
        (row,) = [json.loads(x) for x in prov.read_text().splitlines()]
        assert row["origin"] == "replace_latest_run_local" and row["rel_key"] == _key()
        assert row["bytes"] == len(NEW) and row["byte_identical_to_transcribed_audio"] is True

    def test_a_local_file_the_size_of_cold_is_not_listed(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260301-000000_bb", OLD)
        assert rp.plan_replace(str(tmp_path), _FakeBackend({_key(): OLD})) == []

    def test_a_key_cold_does_not_hold_is_not_listed(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        assert rp.plan_replace(str(tmp_path), _FakeBackend()) == []

    def test_an_extension_other_than_the_cold_keys_is_refused(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW, ext=".m4a")
        backend = _FakeBackend({_key(): OLD})
        entries = rp.plan_replace(str(tmp_path), backend)
        rp.apply_replace(str(tmp_path), backend, entries)
        (entry,) = entries
        assert entry.status == rp.REFUSED and "extension" in entry.reason
        assert backend.replace_calls == [] and backend.store == {_key(): OLD}

    def test_a_cold_object_that_cannot_be_read_at_apply_time_is_refused(
        self, tmp_path: Path
    ) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD})
        entries = rp.plan_replace(str(tmp_path), backend)
        backend.unreadable = True
        rp.apply_replace(str(tmp_path), backend, entries)
        assert entries[0].status == rp.REFUSED and "cannot be read" in entries[0].reason
        assert backend.replace_calls == [] and backend.store == {_key(): OLD}

    def test_a_cold_object_that_changed_since_the_listing_is_refused(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD})
        entries = rp.plan_replace(str(tmp_path), backend)
        backend.store[_key()] = b"someone-else-wrote-this"
        rp.apply_replace(str(tmp_path), backend, entries)
        assert entries[0].status == rp.REFUSED and "changed" in entries[0].reason
        assert backend.replace_calls == []
        assert _nothing_else_written(tmp_path)


class TestGroupBAndDuplicates:
    def test_an_older_runs_file_is_refused_and_reported(self, tmp_path: Path) -> None:
        older = _run(tmp_path, "run_20260101-000000_aa", b"older-runs-file")
        _run(tmp_path, "run_20260301-000000_bb", None)  # the latest run's file is gone
        backend = _FakeBackend({_key(): OLD})

        entries = rp.plan_replace(str(tmp_path), backend)
        rp.apply_replace(str(tmp_path), backend, entries)

        assert [(e.group, e.status, e.local_path) for e in entries] == [
            ("B", rp.REPORT_ONLY, str(older))
        ]
        assert backend.replace_calls == [] and backend.store == {_key(): OLD}
        assert _nothing_else_written(tmp_path)

    def test_two_runs_of_one_guid_replace_with_the_latest_file_only_once(
        self, tmp_path: Path
    ) -> None:
        older = _run(tmp_path, "run_20260101-000000_aa", b"older-runs-file")
        newest = _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD})

        entries = rp.plan_replace(str(tmp_path), backend)
        rp.apply_replace(str(tmp_path), backend, entries)

        assert backend.replace_calls == [_key()]
        assert backend.store == {_key(): NEW}
        assert {(e.group, e.local_path) for e in entries} == {
            ("A", str(newest)),
            ("B", str(older)),
        }
        assert len(_receipts(tmp_path)) == 1

    def test_an_unreferenced_file_in_the_latest_run_is_not_the_latest_runs_file(
        self, tmp_path: Path
    ) -> None:
        run_file = _run(tmp_path, "run_20260301-000000_bb", NEW, stem="0001 - Ep")
        orphan = run_file.parent / "0001 - Ep (variant).mp3"
        orphan.write_bytes(b"leftover-variant-bytes")
        backend = _FakeBackend({_key(): OLD})
        entries = rp.plan_replace(str(tmp_path), backend)
        assert {(e.group, e.local_path) for e in entries} == {
            ("A", str(run_file)),
            ("B", str(orphan)),
        }

    def test_run_names_and_stamps_that_disagree_refuse_the_key(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_zzz_custom", b"one-file", stamp="2026-01-01T00:00:00Z", stem="a")
        _run(tmp_path, "run_20260301-000000_bb", NEW, stamp="2026-03-01T00:00:00Z", stem="a")
        backend = _FakeBackend({_key(): OLD})
        entries = rp.plan_replace(str(tmp_path), backend)
        rp.apply_replace(str(tmp_path), backend, entries)
        (entry,) = entries
        assert entry.status == rp.REFUSED and "cannot be told" in entry.reason
        assert backend.replace_calls == [] and backend.store == {_key(): OLD}

    def test_stamps_that_agree_with_the_names_pick_the_latest(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260101-000000_aa", b"older", stamp="2026-01-01T00:00:00Z")
        newest = _run(tmp_path, "run_20260301-000000_bb", NEW, stamp="2026-03-01T00:00:00Z")
        entries = rp.plan_replace(str(tmp_path), _FakeBackend({_key(): OLD}))
        assert [e.local_path for e in entries if e.group == "A"] == [str(newest)]


class TestFailuresAndDryRun:
    def test_a_failed_replace_leaves_cold_untouched_and_writes_no_receipt(
        self, tmp_path: Path
    ) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD}, fail=True)
        entries = rp.plan_replace(str(tmp_path), backend)
        rp.apply_replace(str(tmp_path), backend, entries)
        assert entries[0].status == rp.FAILED
        assert backend.store == {_key(): OLD}
        assert _receipts(tmp_path) == []

    def test_a_backend_error_is_reported_with_its_message(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD}, raises=True)
        entries = rp.plan_replace(str(tmp_path), backend)
        rp.apply_replace(str(tmp_path), backend, entries)
        assert entries[0].status == rp.FAILED and "kept at tmp" in entries[0].reason
        assert _receipts(tmp_path) == []

    def test_planning_alone_writes_nothing(self, tmp_path: Path) -> None:
        _run(tmp_path, "run_20260301-000000_bb", NEW)
        backend = _FakeBackend({_key(): OLD})
        entries = rp.plan_replace(str(tmp_path), backend)
        assert entries[0].status == rp.WOULD_REPLACE
        assert backend.replace_calls == [] and backend.store == {_key(): OLD}
        assert _nothing_else_written(tmp_path)


class TestCli:
    def _corpus(self, tmp_path: Path):
        corpus = tmp_path / "corpus"
        _run(corpus, "run_20260301-000000_bb", NEW)
        archive = tmp_path / "archive"
        key = _key()
        (archive / key).parent.mkdir(parents=True)
        (archive / key).write_bytes(OLD)
        return corpus, archive, key

    def _args(self, corpus: Path, archive: Path, extra: List[str]):
        return parse_archive_argv(
            ["replace", "--corpus", str(corpus), "--local-root", str(archive), *extra]
        )

    def test_without_apply_it_lists_and_writes_nothing(self, tmp_path, capsys) -> None:
        corpus, archive, key = self._corpus(tmp_path)
        assert run_archive(self._args(corpus, archive, [])) == 0
        out = capsys.readouterr().out
        assert "would_replace" in out and key in out and "dry run, nothing written" in out
        assert (archive / key).read_bytes() == OLD
        assert _nothing_else_written(corpus)

    def test_apply_replaces_through_the_local_backend_and_receipts(self, tmp_path, capsys) -> None:
        corpus, archive, key = self._corpus(tmp_path)
        assert run_archive(self._args(corpus, archive, ["--apply"])) == 0
        assert (archive / key).read_bytes() == NEW
        (row,) = _receipts(corpus)
        assert row["old_size"] == len(OLD) and row["new_size"] == len(NEW)
        assert "1 replaced" in capsys.readouterr().out
        assert sorted(p.name for p in (archive / key).parent.iterdir()) == [Path(key).name]

    def test_a_second_apply_finds_nothing_to_replace(self, tmp_path, capsys) -> None:
        corpus, archive, _key_ = self._corpus(tmp_path)
        run_archive(self._args(corpus, archive, ["--apply"]))
        capsys.readouterr()
        assert run_archive(self._args(corpus, archive, ["--apply"])) == 0
        assert "0 replaced" in capsys.readouterr().out
        assert len(_receipts(corpus)) == 1

    def test_no_backend_selector_exits_before_anything_is_read(self, tmp_path) -> None:
        with pytest.raises(SystemExit):
            run_archive(parse_archive_argv(["replace", "--corpus", str(tmp_path)]))
