"""`make gates-changed` keeps pytest's temp trees under TMPDIR, never /tmp: with TMPDIR unset its
default pytest-of-<user> trees filled the X3's /tmp tmpfs to 100% of its inodes on 2026-12-28."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "scripts/tools").mkdir(parents=True)
    (repo / "scripts/tools/gates_changed.sh").write_text(
        (ROOT / "scripts/tools/gates_changed.sh").read_text(encoding="utf-8"), encoding="utf-8"
    )
    # The interpreter the script runs records each pytest command line, then hands over to the
    # real one (a copy or symlink would lose its venv).
    calls = tmp_path / "pytest_calls.log"
    py = repo / ".venv/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text(
        "#!/bin/sh\n"
        f'case " $* " in *" -m pytest "*) echo "$*" >> "{calls}";; esac\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    py.chmod(0o755)
    test = repo / "tests/unit/test_probe.py"
    test.parent.mkdir(parents=True)
    test.write_text("def test_probe():\n    pass\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "tests/unit/test_probe.py"], check=True)
    return repo, calls


def _gates(repo: Path, tmpdir: str | None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") and k != "TMPDIR"}
    if tmpdir is not None:
        env["TMPDIR"] = tmpdir
    return subprocess.run(
        ["bash", "scripts/tools/gates_changed.sh", "--staged"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )


def _pytest_calls(calls: Path) -> list[str]:
    return calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []


def test_pytest_refuses_to_run_with_tmpdir_unset(tmp_path: Path) -> None:
    repo, calls = _repo(tmp_path)
    out = _gates(repo, None)
    assert "FAIL pytest" in out.stdout, out.stdout + out.stderr
    assert "TMPDIR" in out.stdout
    assert _pytest_calls(calls) == []
    assert out.returncode != 0


def test_pytest_refuses_to_run_with_tmpdir_under_tmp(tmp_path: Path) -> None:
    repo, calls = _repo(tmp_path)
    out = _gates(repo, "/tmp/somewhere")
    assert "FAIL pytest" in out.stdout, out.stdout + out.stderr
    assert "TMPDIR" in out.stdout
    assert _pytest_calls(calls) == []


def test_pytest_runs_with_its_basetemp_under_tmpdir(tmp_path: Path) -> None:
    repo, calls = _repo(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    _gates(repo, str(scratch))
    runs = _pytest_calls(calls)
    assert len(runs) == 1, runs
    assert f"--basetemp={scratch}/gates-changed-pytest" in runs[0].split()
