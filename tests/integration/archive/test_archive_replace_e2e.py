"""``archive replace`` against REAL rclone on a ``local`` remote (item 76): the dry run changes
nothing; ``--apply`` overwrites the cold object with the latest run's file, verified by sha256, leaves
no temporary key behind, and receipts the old size and modtime."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

if shutil.which("rclone") is None:
    pytest.skip("rclone binary not on PATH", allow_module_level=True)

GUID = "guid-replace-e2e"
OLD = b"older-download"
NEW = b"the-latest-runs-original-bytes"


def test_replace_overwrites_with_the_latest_runs_file_and_leaves_no_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("RCLONE_CONFIG_LOCALARCHIVE_TYPE", "local")
    from podcast_scraper.archive.cli_handlers import parse_archive_argv, run_archive
    from podcast_scraper.utils.audio_cache import rel_key_for_guid

    key = rel_key_for_guid(GUID, ".mp3")
    assert key is not None
    corpus = tmp_path / "corpus"
    for name, payload in (
        ("run_20260101-000000_aa", b"older-run"),
        ("run_20260301-000000_bb", NEW),
    ):
        run = corpus / "feeds" / "f" / name
        (run / "media").mkdir(parents=True)
        (run / "metadata").mkdir()
        (run / "media" / "0001-ep.mp3").write_bytes(payload)
        (run / "metadata" / "0001-ep.metadata.json").write_text(
            json.dumps(
                {"episode": {"guid": GUID}, "content": {"audio_relpath": "media/0001-ep.mp3"}}
            )
        )
    cold = tmp_path / "cold"
    (cold / key).parent.mkdir(parents=True)
    (cold / key).write_bytes(OLD)
    argv = [
        "replace",
        "--corpus",
        str(corpus),
        "--rclone-remote",
        "localarchive",
        "--base-path",
        str(cold),
    ]

    assert run_archive(parse_archive_argv(argv)) == 0
    assert "would_replace" in capsys.readouterr().out
    assert (cold / key).read_bytes() == OLD
    assert not (corpus / ".podcast_scraper").exists()

    assert run_archive(parse_archive_argv(argv + ["--apply"])) == 0
    assert "1 replaced" in capsys.readouterr().out
    assert (cold / key).read_bytes() == NEW
    assert sorted(p.name for p in (cold / key).parent.iterdir()) == [Path(key).name]
    receipts = corpus / ".podcast_scraper" / "audio-archive-replacements.jsonl"
    (row,) = [json.loads(x) for x in receipts.read_text().splitlines()]
    assert row["old_size"] == len(OLD) and row["old_modtime"]
    assert row["old_sha256"] == hashlib.sha256(OLD).hexdigest()
    assert row["swap_key"].endswith(".backup") and "backup_key" not in row
    assert row["new_size"] == len(NEW) and row["new_sha256"] == hashlib.sha256(NEW).hexdigest()
