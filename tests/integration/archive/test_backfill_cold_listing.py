"""``archive backfill`` reads cold once, by one listing, not once per episode (batch 5 row 43).

Prod's dry run of 2026-12-29 (infra run 52470426280: 4,109 episodes, 3,981 in cold) took 34 min,
07:10:41 to 07:43:48, because ``already_archived`` ran an ``rclone lsjson`` subprocess for each
episode and audio extension it probed: 0.50 s an episode. These tests drive the CLI against a
real rclone remote of ``type=local`` and count the ``lsjson`` calls rclone is asked to make.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

from podcast_scraper.archive.cli_handlers import parse_archive_argv, run_archive
from podcast_scraper.utils import storage_backend
from podcast_scraper.utils.audio_cache import rel_key_for_guid

pytestmark = [pytest.mark.integration]

if shutil.which("rclone") is None:
    pytest.skip("rclone binary not on PATH", allow_module_level=True)

EPISODES = 40
IN_COLD = range(0, 30)
LOCAL_ONLY = range(30, 35)


def _untimed(out: str) -> str:
    return re.sub(r" in [0-9.]+s$", " in Ns", out, flags=re.M)


def _guid(i: int) -> str:
    return f"guid-{i:03d}"


def _write_corpus(root: Path) -> Dict[int, Path]:
    run_dir = root / "feeds" / "Gossamer Radio" / "run_20260815T120000Z"
    (run_dir / "metadata").mkdir(parents=True)
    (run_dir / "media").mkdir()
    local: Dict[int, Path] = {}
    for i in range(EPISODES):
        stem = f"{i + 1:04d} - Episode {i}"
        content: Dict[str, Any] = {
            "media_url": f"http://127.0.0.1:9/ep{i}.mp3",
            "media_type": "audio/mpeg",
        }
        if i in LOCAL_ONLY or i in IN_COLD:
            media_rel = f"media/{stem}.mp3"
            (run_dir / media_rel).write_bytes(b"ID3" + bytes([i]) * 512)
            content["audio_relpath"] = media_rel
            local[i] = run_dir / media_rel
        doc = {
            "episode": {"guid": _guid(i), "episode_id": _guid(i), "title": f"Episode {i}"},
            "feed": {"title": "Gossamer Radio", "feed_id": "Gossamer Radio"},
            "content": content,
        }
        (run_dir / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc))
    return local


def _fill_cold(cold: Path, local: Dict[int, Path]) -> None:
    for i in IN_COLD:
        key = rel_key_for_guid(_guid(i), ".mp3")
        assert key is not None
        (cold / key).parent.mkdir(parents=True, exist_ok=True)
        (cold / key).write_bytes(local[i].read_bytes())


@pytest.fixture()
def lsjson_calls(monkeypatch: pytest.MonkeyPatch) -> List[List[str]]:
    calls: List[List[str]] = []
    real = storage_backend._default_runner

    def counting(args: Sequence[str], timeout: int) -> "subprocess.CompletedProcess":
        if len(args) > 1 and args[1] == "lsjson":
            calls.append(list(args))
        return real(args, timeout)

    monkeypatch.setattr(storage_backend, "_default_runner", counting)
    monkeypatch.setenv("RCLONE_CONFIG_LISTINGTEST_TYPE", "local")
    return calls


def _run(corpus: Path, cold: Path, *extra: str) -> int:
    args = parse_archive_argv(
        [
            "backfill",
            "--corpus",
            str(corpus),
            "--rclone-remote",
            "listingtest",
            "--base-path",
            str(cold),
            "--rate-limit",
            "0",
            "--timeout",
            "1",
            "--max-retries",
            "1",
            *extra,
        ]
    )
    return run_archive(args)


def test_a_dry_run_lists_cold_once_for_every_episode(
    tmp_path: Path, lsjson_calls: List[List[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, cold = tmp_path / "corpus", tmp_path / "cold"
    _fill_cold(cold, _write_corpus(corpus))
    assert _run(corpus, cold, "--dry-run") == 0
    assert len(lsjson_calls) == 1, lsjson_calls
    assert "-R" in lsjson_calls[0]
    out = capsys.readouterr().out
    assert "dry-run" in out


def test_the_listing_gives_the_per_key_probes_report(
    tmp_path: Path,
    lsjson_calls: List[List[str]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus, cold = tmp_path / "corpus", tmp_path / "cold"
    _fill_cold(cold, _write_corpus(corpus))
    assert _run(corpus, cold, "--dry-run") == 0
    listed = capsys.readouterr().out
    monkeypatch.setattr(storage_backend.RcloneStorageBackend, "list_sizes", lambda self, p: None)
    assert _run(corpus, cold, "--dry-run") == 0
    probed = capsys.readouterr().out
    # The sweep line ends with its own wall time, the one thing the listing is meant to change.
    assert _untimed(listed) == _untimed(probed)
    assert "40 episode(s) — 30 already in cold, 5 to move from local, 5 to download" in listed


def test_a_real_run_harvests_then_sweeps_with_a_fresh_listing(
    tmp_path: Path, lsjson_calls: List[List[str]]
) -> None:
    corpus, cold = tmp_path / "corpus", tmp_path / "cold"
    local = _write_corpus(corpus)
    _fill_cold(cold, local)
    # Episodes 35-39 have no local audio and an unreachable media_url: they fail to fetch.
    assert _run(corpus, cold) == 1
    for i in LOCAL_ONLY:
        key = rel_key_for_guid(_guid(i), ".mp3")
        assert key is not None and (cold / key).read_bytes() == b"ID3" + bytes([i]) * 512
    # The sweep after the backfill saw the just-harvested objects: their local copies are gone.
    assert not any(local[i].exists() for i in LOCAL_ONLY)
    assert not any(local[i].exists() for i in IN_COLD)
    recursive = [c for c in lsjson_calls if "-R" in c]
    assert len(recursive) == 2, recursive
    # Per-key probes remain only where a write is about to happen (the upload's own check).
    assert len(lsjson_calls) - len(recursive) < EPISODES


def test_a_failed_listing_falls_back_to_the_per_key_probe(
    tmp_path: Path,
    lsjson_calls: List[List[str]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus, cold = tmp_path / "corpus", tmp_path / "cold"
    _fill_cold(cold, _write_corpus(corpus))
    counting = storage_backend._default_runner

    def listing_fails(args: Sequence[str], timeout: int) -> "subprocess.CompletedProcess":
        if "-R" in args:
            lsjson_calls.append(list(args))
            return subprocess.CompletedProcess(list(args), 3, "", "directory not found")
        return counting(args, timeout)

    monkeypatch.setattr(storage_backend, "_default_runner", listing_fails)
    assert _run(corpus, cold, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "40 episode(s) — 30 already in cold, 5 to move from local, 5 to download" in out
    assert len([c for c in lsjson_calls if "-R" not in c]) >= 30


def test_a_replace_plan_lists_cold_once_and_reads_no_key_without_local_audio(
    tmp_path: Path, lsjson_calls: List[List[str]]
) -> None:
    corpus, cold = tmp_path / "corpus", tmp_path / "cold"
    local = _write_corpus(corpus)
    _fill_cold(cold, local)
    assert _run(corpus, cold) == 1
    lsjson_calls.clear()
    args = parse_archive_argv(
        [
            "replace",
            "--corpus",
            str(corpus),
            "--rclone-remote",
            "listingtest",
            "--base-path",
            str(cold),
        ]
    )
    assert run_archive(args) == 0
    assert len(lsjson_calls) == 1 and "-R" in lsjson_calls[0], lsjson_calls
