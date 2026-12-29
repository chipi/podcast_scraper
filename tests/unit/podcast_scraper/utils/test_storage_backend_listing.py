"""One listing of cold answers what per-key probes answered (batch 5 row 43).

A failed listing is None, never an empty archive: an empty listing would report every episode
as missing from cold, and the caller must fall back to probing each key instead.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, List, Sequence

import pytest

from podcast_scraper.archive import backfill as bf
from podcast_scraper.utils.storage_backend import LocalStorageBackend, RcloneStorageBackend

pytestmark = pytest.mark.unit


class _Runner:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: List[List[str]] = []

    def __call__(self, args: Sequence[str], timeout: int) -> "subprocess.CompletedProcess":
        self.calls.append(list(args))
        if isinstance(self.result, BaseException):
            raise self.result
        done: "subprocess.CompletedProcess" = self.result
        return done


def _done(stdout: str, rc: int = 0) -> "subprocess.CompletedProcess":
    return subprocess.CompletedProcess([], rc, stdout, "" if rc == 0 else "not found")


def _be(runner: _Runner) -> RcloneStorageBackend:
    return RcloneStorageBackend("testremote", "archive", runner=runner, sleep=lambda s: None)


def test_one_recursive_lsjson_gives_each_non_empty_object_by_its_key() -> None:
    runner = _Runner(
        _done(
            json.dumps(
                [
                    {"Path": "ab", "IsDir": True},
                    {"Path": "ab/cd/x.mp3", "Size": 5, "IsDir": False},
                    {"Path": "ab/cd/empty.mp3", "Size": 0, "IsDir": False},
                    {"Path": "ef/01/y.m4a", "Size": 7},
                ]
            )
        )
    )
    assert _be(runner).list_sizes("sha256") == {
        "sha256/ab/cd/x.mp3": 5,
        "sha256/ef/01/y.m4a": 7,
    }
    assert runner.calls == [
        ["rclone", "lsjson", "-R", "--no-modtime", "--files-only", "testremote:archive/sha256"]
    ]


@pytest.mark.parametrize(
    "result",
    [
        _done("", rc=3),
        _done("not json"),
        _done(json.dumps({"Path": "x"})),
        subprocess.TimeoutExpired(["rclone"], 1),
        OSError("rclone vanished"),
    ],
    ids=["non-zero", "unparsable", "not-a-list", "timeout", "os-error"],
)
def test_a_failed_listing_is_none_not_an_empty_archive(result: Any) -> None:
    assert _be(_Runner(result)).list_sizes("sha256") is None


def test_the_listing_waits_longer_than_a_single_probe() -> None:
    seen: List[int] = []

    def runner(args: Sequence[str], timeout: int) -> "subprocess.CompletedProcess":
        seen.append(timeout)
        return _done("[]")

    RcloneStorageBackend("r", runner=runner, timeout_s=300).list_sizes("sha256")
    assert seen == [1800]


def test_the_local_backend_lists_by_key_and_skips_empty_files(tmp_path: Path) -> None:
    be = LocalStorageBackend(tmp_path)
    (tmp_path / "sha256" / "ab" / "cd").mkdir(parents=True)
    (tmp_path / "sha256" / "ab" / "cd" / "x.mp3").write_bytes(b"12345")
    (tmp_path / "sha256" / "ab" / "cd" / "empty.mp3").write_bytes(b"")
    assert be.list_sizes("sha256") == {"sha256/ab/cd/x.mp3": 5}
    assert LocalStorageBackend(tmp_path / "missing").list_sizes("sha256") is None


def test_already_archived_answers_from_the_listing_without_asking_the_backend() -> None:
    from podcast_scraper.utils.audio_cache import rel_key_for_guid

    key = rel_key_for_guid("guid-1", ".m4a")
    assert key is not None

    class _Refuses:
        def exists(self, rel_key: str) -> bool:
            raise AssertionError("probed a key the listing answers")

    listing = bf.ColdListing({key: 10})
    assert bf.already_archived(_Refuses(), "guid-1", listing) == key
    assert bf.already_archived(_Refuses(), "guid-2", listing) is None


def test_a_backend_that_cannot_list_gives_no_listing() -> None:
    class _NoLister:
        def exists(self, rel_key: str) -> bool:
            return False

    class _Raises(_NoLister):
        def list_sizes(self, prefix: str) -> Any:
            raise RuntimeError("listing broke")

    assert bf.list_cold(_NoLister()) is None
    assert bf.list_cold(_Raises()) is None
