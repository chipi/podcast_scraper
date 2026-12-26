"""A record's ``Dated:`` stamp carries its zone and is no later than the commit that adds it.

Batch 3, 2026-12-14: stamps were written from no clock, hours in the future ("Dated:
2026-12-14T17:00" in a commit made at 11:19 UTC). The revision rule only asks that the newest stamp
be later than the gate report, so a future stamp passed it whatever came first.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from podcast_scraper.quality import change_gate as cg

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
HOOK = REPO / "scripts" / "hooks" / "corpus_change_gate_hook.py"
AT = datetime(2026, 12, 14, 11, 19, 22, tzinfo=timezone.utc)


def test_a_stamp_later_than_its_commit_is_refused() -> None:
    [problem] = cg.stamp_problems(["Dated: 2026-12-14T17:00Z"], AT, "r.md")
    assert "r.md" in problem and "later than" in problem and "2026-12-14T17:00Z" in problem


def test_a_stamp_without_a_zone_is_refused() -> None:
    [problem] = cg.stamp_problems(["Dated: 2026-12-14T11:00"], AT, "r.md")
    assert "zone" in problem


def test_a_bare_date_in_a_dated_line_is_refused() -> None:
    [problem] = cg.stamp_problems(["Dated: 2026-12-14"], AT, "r.md")
    assert "zone" in problem


@pytest.mark.parametrize(
    "line",
    [
        "Dated: 2026-12-14T11:19Z",
        "Dated: 2026-12-14T11:06Z, before any code.",
        "### Revised (Dated: 2026-12-12T23:20Z)",
        "Dated: 2026-12-14T12:19+01:00",
        "decided on 2026-12-12 by database, and on 2026-12-15 by nobody",
        "Dated: YYYY-MM-DDTHH:MMZ",
    ],
)
def test_a_zoned_stamp_no_later_than_its_commit_and_prose_dates_pass(line: str) -> None:
    assert cg.stamp_problems([line], AT, "r.md") == []


def test_an_offset_is_read_as_its_zone() -> None:
    [problem] = cg.stamp_problems(["Dated: 2026-12-14T13:20+01:00"], AT, "r.md")
    assert "later than" in problem


def test_the_revision_rule_reads_an_offset_as_its_zone(tmp_path: Path) -> None:
    rec = tmp_path / "r.md"
    rec.write_text("x", encoding="utf-8")
    stamps = cg.dated_stamps("Dated: 2026-12-14T12:19+01:00\nDated: 2026-12-14T11:30Z")
    assert stamps == [
        datetime(2026, 12, 14, 11, 19, tzinfo=timezone.utc),
        datetime(2026, 12, 14, 11, 30, tzinfo=timezone.utc),
    ]


def _git(root: Path, *args: str, env: dict | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **(env or {})},
    ).stdout


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    shutil.copy(REPO / cg.CONFIG_PATH, root / cg.CONFIG_PATH)
    (root / "docs/changes").mkdir(parents=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    (root / "README.md").write_text("x\n", encoding="utf-8")
    _git(root, "add", "README.md")
    _git(root, "commit", "-q", "-m", "base")
    return root


def _hook(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HOOK), *args, "--root", str(root)],
        capture_output=True,
        text=True,
    )


def test_the_commit_hook_refuses_a_staged_stamp_from_the_future(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rec = root / "docs/changes/0099_x.md"
    rec.write_text("## 4. Prediction\n\nDated: 2999-01-01T00:00Z\n", encoding="utf-8")
    _git(root, "add", str(rec))
    out = _hook(root, "--staged")
    assert out.returncode == 1
    assert "later than" in out.stderr and "0099_x.md" in out.stderr


def test_the_commit_hook_refuses_a_staged_stamp_without_a_zone(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rec = root / "docs/changes/0099_x.md"
    rec.write_text("## 4. Prediction\n\nDated: 2026-12-14\n", encoding="utf-8")
    _git(root, "add", str(rec))
    out = _hook(root, "--staged")
    assert out.returncode == 1 and "zone" in out.stderr


def test_the_commit_hook_passes_a_stamp_read_from_the_clock(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    rec = root / "docs/changes/0099_x.md"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    rec.write_text(f"## 4. Prediction\n\nDated: {now}\n", encoding="utf-8")
    _git(root, "add", str(rec))
    out = _hook(root, "--staged")
    assert out.returncode == 0, out.stderr


def test_a_range_check_refuses_a_stamp_later_than_the_ranges_last_commit(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    base = _git(root, "rev-parse", "HEAD").strip()
    rec = root / "docs/changes/0099_x.md"
    rec.write_text("Dated: 2026-12-14T11:06Z\n", encoding="utf-8")
    _git(root, "add", str(rec))
    when = {"GIT_AUTHOR_DATE": "2026-12-14T11:07:18+00:00"}
    _git(root, "commit", "-q", "-m", "on time", env=when)
    assert _hook(root, "--range", f"{base}..HEAD").returncode == 0
    rec.write_text("Dated: 2026-12-14T11:06Z\nDated: 2026-12-14T15:30Z\n", encoding="utf-8")
    _git(root, "add", str(rec))
    _git(root, "commit", "-q", "-m", "late", env={"GIT_AUTHOR_DATE": "2026-12-14T11:13:00+00:00"})
    out = _hook(root, "--range", f"{base}..HEAD")
    assert out.returncode == 1
    assert "2026-12-14T15:30Z" in out.stderr and "2026-12-14T11:06Z" not in out.stderr


def test_a_range_check_refuses_a_zoneless_stamp_the_range_leaves(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    base = _git(root, "rev-parse", "HEAD").strip()
    rec = root / "docs/changes/0099_x.md"
    rec.write_text("Dated: 2026-12-14T17:00\n", encoding="utf-8")
    _git(root, "add", str(rec))
    _git(root, "commit", "-q", "-m", "zoneless", env={"GIT_AUTHOR_DATE": "2026-12-14T18:00:00Z"})
    out = _hook(root, "--range", f"{base}..HEAD")
    assert out.returncode == 1 and "zone" in out.stderr and "0099_x.md" in out.stderr


def test_a_range_check_passes_a_stamp_a_later_commit_in_it_corrected(tmp_path: Path) -> None:
    # A merged branch's history is immutable: a stamp it wrote wrong and then fixed is not what
    # lands, so judging each commit kept batch-3/public's gate red over a line no file holds
    # (ba6406897's 0080 record, fixed by a63823bf1; 2026-12-15).
    root = _repo(tmp_path)
    base = _git(root, "rev-parse", "HEAD").strip()
    rec = root / "docs/changes/0099_x.md"
    rec.write_text("Dated: 2026-12-14T17:00\n", encoding="utf-8")
    _git(root, "add", str(rec))
    _git(root, "commit", "-q", "-m", "zoneless", env={"GIT_AUTHOR_DATE": "2026-12-14T18:00:00Z"})
    rec.write_text("Dated: 2026-12-14T16:00Z\n", encoding="utf-8")
    _git(root, "add", str(rec))
    _git(root, "commit", "-q", "-m", "fixed", env={"GIT_AUTHOR_DATE": "2026-12-14T18:05:00Z"})
    out = _hook(root, "--range", f"{base}..HEAD")
    assert out.returncode == 0, out.stderr


def _moved_records_repo(tmp_path: Path) -> tuple[Path, Path]:
    """A record with a zoneless stamp from before the zone rule, committed under docs/wip/changes,
    then moved to docs/changes with the config's records_dir following it (batch 4 A32)."""
    root = _repo(tmp_path)
    # The hook asks for renames itself; a user's diff.renames=false must not bring the bug back.
    _git(root, "config", "diff.renames", "false")
    config = root / cg.CONFIG_PATH
    settings = json.loads(config.read_text(encoding="utf-8"))
    settings["records_dir"] = "docs/wip/changes"
    config.write_text(json.dumps(settings), encoding="utf-8")
    old = root / "docs/wip/changes/0099_x.md"
    old.parent.mkdir(parents=True)
    old.write_text("## 4. Prediction\n\nDated: 2026-11-01T10:00\n", encoding="utf-8")
    _git(root, "add", str(old), str(config))
    _git(root, "commit", "-q", "-m", "an old record")
    settings["records_dir"] = "docs/changes"
    config.write_text(json.dumps(settings), encoding="utf-8")
    _git(root, "mv", "docs/wip/changes/0099_x.md", "docs/changes/0099_x.md")
    _git(root, "add", str(config))
    return root, root / "docs/changes/0099_x.md"


def test_a_moved_record_adds_none_of_its_old_stamps(tmp_path: Path) -> None:
    root, _ = _moved_records_repo(tmp_path)
    # Markdown outside the records dir is not a record: its dated lines are not judged.
    (root / "README.md").write_text("x\nDated: 2026-11-01T10:00\n", encoding="utf-8")
    _git(root, "add", "README.md")
    out = _hook(root, "--staged")
    assert out.returncode == 0, out.stderr


def test_a_line_added_to_a_moved_record_is_still_judged(tmp_path: Path) -> None:
    root, moved = _moved_records_repo(tmp_path)
    moved.write_text(moved.read_text(encoding="utf-8") + "Dated: 2026-12-14\n", encoding="utf-8")
    _git(root, "add", str(moved))
    out = _hook(root, "--staged")
    assert out.returncode == 1
    assert "zone" in out.stderr and "docs/changes/0099_x.md" in out.stderr
    assert "2026-11-01T10:00" not in out.stderr


def test_the_hook_module_loads_on_the_standard_library_alone() -> None:
    spec = importlib.util.spec_from_file_location("hook_under_test", HOOK)
    assert spec and spec.loader
