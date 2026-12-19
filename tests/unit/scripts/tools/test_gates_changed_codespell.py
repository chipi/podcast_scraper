"""`make gates-changed` spell-checks what changed under src/ and docs/, as CI's `make spelling`
does: a variable name CI's codespell rejected passed every local gate on 2026-12-19 (#2783)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CODESPELL = Path(sys.executable).parent / "codespell"


def _repo(tmp_path: Path, rel: str, text: str) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts/tools").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/tools/gates_changed.sh", repo / "scripts/tools/gates_changed.sh")
    shutil.copy(ROOT / ".codespellrc", repo / ".codespellrc")
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/codespell").symlink_to(CODESPELL)
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", rel], check=True)
    return repo


def _gates(repo: Path) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["bash", "scripts/tools/gates_changed.sh", "--staged"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _failed(out: subprocess.CompletedProcess[str]) -> list[str]:
    # The whole-tree pytest guards run whatever changed and fail in this bare repo; only the
    # spelling gate's own verdict is judged here.
    lines = [x for x in out.stdout.splitlines() if x.startswith("failed: ")]
    return lines[0].removeprefix("failed: ").split() if lines else []


def test_a_misspelling_in_a_changed_src_file_fails_the_gates(tmp_path: Path) -> None:
    out = _gates(_repo(tmp_path, "src/notes.txt", "the end of teh line\n"))
    assert "FAIL codespell" in out.stdout, out.stdout + out.stderr
    assert "codespell" in _failed(out)
    assert out.returncode != 0


def test_a_clean_changed_src_file_passes_the_spelling_gate(tmp_path: Path) -> None:
    out = _gates(_repo(tmp_path, "src/notes.txt", "the end of the line\n"))
    assert "PASS codespell" in out.stdout, out.stdout + out.stderr
    assert "codespell" not in _failed(out)


def test_a_json_file_is_skipped_as_ci_skips_it(tmp_path: Path) -> None:
    out = _gates(_repo(tmp_path, "src/notes.json", '{"a": "teh"}\n'))
    assert "codespell" not in out.stdout, out.stdout
