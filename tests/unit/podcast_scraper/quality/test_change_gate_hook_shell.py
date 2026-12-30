"""The hook judges a shell write whatever form names its target.

Batch 3, 2026-12-14: a guarded path behind a shell variable (``black "$P/src/..."``,
``F=$P/src/...; sed -i ... $F``) gave the hook no target, so black and five sed edits rewrote
guarded migrations no open record listed. A ``cd`` into another checkout made a relative path
resolve against the session's directory, and a guarded file that is not ``.py`` (Common's
``stages/prompts/*``) never matched the path pattern.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from podcast_scraper.quality import change_gate as cg

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
HOOK = REPO / "scripts" / "hooks" / "corpus_change_gate_hook.py"
MIG = "src/podcast_scraper/upgrade/migrations/m0099_x.py"


def _hook():
    spec = importlib.util.spec_from_file_location("gate_hook_shell", HOOK)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _repo(tmp_path: Path, extra: tuple = ()) -> Path:
    root = tmp_path / "checkout"
    (root / "config").mkdir(parents=True)
    config = json.loads((REPO / cg.CONFIG_PATH).read_text(encoding="utf-8"))
    config["content_code"] = list(config["content_code"]) + list(extra)
    (root / cg.CONFIG_PATH).write_text(json.dumps(config), encoding="utf-8")
    (root / "docs/changes").mkdir(parents=True)
    return root


def _targets(command: str, cwd: Path) -> list:
    call = {"tool_name": "Bash", "cwd": str(cwd), "tool_input": {"command": command}}
    targets: list = _hook()._targets(call)
    return targets


@pytest.mark.parametrize(
    "command",
    [
        'P={root}; .venv/bin/black -q "$P/{mig}"',
        "P={root}; F=$P/{mig}; sed -i 's/a/b/' $F",
        "P={root}; sed -i 's/a/b/' ${{P}}/{mig}",
        'export P={root} && cp /tmp/draft.py "$P"/{mig}',
        "cd {root} && .venv/bin/black -q {mig}",
    ],
)
def test_a_guarded_path_behind_a_variable_or_a_cd_is_a_target(tmp_path: Path, command: str):
    root = _repo(tmp_path)
    elsewhere = tmp_path / "session"
    elsewhere.mkdir()
    targets = _targets(command.format(root=root, mig=MIG), elsewhere)
    assert targets == [(root.resolve(), MIG)]


@pytest.mark.parametrize(
    "command",
    [
        'P={root}; sed -n 1,20p "$P/{mig}"',
        'P={root}; grep -n x "$P/{mig}"',
        "cd {root} && .venv/bin/black --check {mig}",
        # Batch 4, 2026-12-26: --diff prints and writes nothing, yet named m0089 a target.
        "cd {root} && .venv/bin/black --diff {mig}",
        "cd {root} && .venv/bin/isort --diff {mig}",
        "cd {root} && .venv/bin/isort --check-only {mig}",
    ],
)
def test_a_read_through_a_variable_is_still_no_target(tmp_path: Path, command: str):
    root = _repo(tmp_path)
    assert _targets(command.format(root=root, mig=MIG), tmp_path) == []


def test_a_guarded_file_that_is_not_python_is_a_target(tmp_path: Path):
    prompt = "src/podcast_scraper/prompts/judge.j2"
    root = _repo(tmp_path, extra=("src/podcast_scraper/prompts/*",))
    assert _targets(f"cp /tmp/draft.j2 {prompt}", root) == [(root.resolve(), prompt)]


def test_an_unresolvable_variable_before_a_guarded_path_is_refused(tmp_path: Path):
    root = _repo(tmp_path)
    call = {
        "tool_name": "Bash",
        "cwd": str(root),
        "tool_input": {"command": f'.venv/bin/black -q "$NOT_SET_HERE/{MIG}"'},
    }
    out = subprocess.run(
        [sys.executable, str(HOOK)], input=json.dumps(call), capture_output=True, text=True
    )
    decision = json.loads(out.stdout)["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny"
    assert "$NOT_SET_HERE" in decision["permissionDecisionReason"]


def test_an_unresolvable_variable_in_a_read_is_left_alone(tmp_path: Path):
    root = _repo(tmp_path)
    call = {
        "tool_name": "Bash",
        "cwd": str(root),
        "tool_input": {"command": f'sed -n 1p "$NOT_SET_HERE/{MIG}"'},
    }
    out = subprocess.run(
        [sys.executable, str(HOOK)], input=json.dumps(call), capture_output=True, text=True
    )
    assert out.returncode == 0 and out.stdout == ""


MIG2 = "src/podcast_scraper/upgrade/migrations/m0100_y.py"


@pytest.mark.parametrize(
    "command",
    [
        "git -C {root} mv {mig} {mig2}",
        "git -C {parent} -C checkout mv {mig} {mig2}",
        "git --work-tree={root} --git-dir={root}/.git mv {mig} {mig2}",
        "git --git-dir {root}/.git mv {mig} {mig2}",
        "git -c core.quotepath=off -C {root} mv {mig} {mig2}",
    ],
)
def test_a_relative_path_in_a_git_command_is_judged_in_the_tree_git_is_pointed_at(
    tmp_path: Path, command: str
):
    """Batch 5, 2026-12-30: ``git -C <dir>`` (and ``--work-tree``, ``--git-dir``) runs in that
    tree, so its relative paths are that tree's, as after a ``cd``. The hook resolved them against
    the session's directory: a write was judged by another checkout's records, or by none."""
    root = _repo(tmp_path)
    elsewhere = tmp_path / "session"
    elsewhere.mkdir()
    line = command.format(root=root, parent=tmp_path, mig=MIG, mig2=MIG2)
    assert set(_targets(line, elsewhere)) == {(root.resolve(), MIG), (root.resolve(), MIG2)}


def test_a_git_read_pointed_at_a_tree_is_still_no_target(tmp_path: Path):
    root = _repo(tmp_path)
    assert _targets(f"git -C {root} show HEAD:{MIG}", tmp_path) == []
    assert _targets(f"git -C {root} diff -- {MIG}", tmp_path) == []
