"""The registry under a measured record (operator, 2026-12-30): a measured record's migration keeps
its entry and its position, a new entry may only be added after the measured ones, and any other
registry edit still refuses. A registration is an append: every line of the registry stays, the
migration list gains entries at its end, and the module gains their imports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.quality import change_gate as cg
from tests.unit.podcast_scraper.quality.test_change_gate import _repo, DONE

pytestmark = [pytest.mark.unit]

REG = "src/podcast_scraper/upgrade/registry.py"
HOOK = Path(__file__).resolve().parents[4] / "scripts/hooks/corpus_change_gate_hook.py"

BEFORE = '''"""Ordered registry."""

from typing import List

from .migration import Migration
from .migrations.m0095_a import AMigration
from .migrations.m0096_b import BMigration

_MIGRATIONS: List[Migration] = [
    # 0095 does a, at 2.8.45.
    AMigration(),
    # 0096 does b, at 2.8.46.
    BMigration(),
]
'''

APPENDED = BEFORE.replace(
    "from .migrations.m0096_b import BMigration\n",
    "from .migrations.m0096_b import BMigration\nfrom .migrations.m0097_c import CMigration\n",
).replace(
    "    BMigration(),\n]\n",
    "    BMigration(),\n    # 0097 does c, at 2.8.47.\n    CMigration(),\n]\n",
)


def _record(root: Path, rid: str, touches: list, measured: bool = False) -> None:
    body = "".join(f"## {k}. step\n\n{DONE[k]}\n\n" for k in cg.PRE_BUILD_STEPS)
    lines = "".join(f"  - {t}\n" for t in touches)
    text = f"---\nid: {rid}\nclass: full\nstatus: open\nissue: 1\ntouches:\n{lines}---\n\n{body}"
    (root / "docs/changes" / f"{rid}.md").write_text(text, encoding="utf-8")
    if measured:
        (root / "docs/changes" / f"{rid}.gate.json").write_text(
            json.dumps({"computed_class": "full", "measured_at": "2026-12-28T10:37:00"})
        )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Two measured records that list the registry (as 0095 and 0096 do) and a ready one that
    registers the next migration (as 0097 does)."""
    root = _repo(tmp_path)
    (root / REG).parent.mkdir(parents=True)
    (root / REG).write_text(BEFORE, encoding="utf-8")
    for rid in ("0095_a", "0096_b"):
        mod = f"src/podcast_scraper/upgrade/migrations/m{rid}.py"
        _record(root, rid, [mod, REG], measured=True)
    _record(root, "0097_c", ["src/podcast_scraper/upgrade/migrations/m0097_c.py", REG])
    return root


def _check(root: Path, new: str) -> list:
    return cg.check_edit(root, [REG], proposed={REG: (BEFORE, new)})


def test_an_append_after_the_measured_entries_is_allowed(root: Path) -> None:
    assert _check(root, APPENDED) == []


def test_without_the_proposed_text_the_registry_still_refuses(root: Path) -> None:
    """A shell write names no content: it cannot be judged an append."""
    problems = cg.check_edit(root, [REG])
    assert problems and any("0095_a.md" in p for p in problems)


def test_an_entry_inserted_before_a_measured_one_refuses(root: Path) -> None:
    inserted = APPENDED.replace("    CMigration(),\n", "").replace(
        "    AMigration(),\n", "    AMigration(),\n    CMigration(),\n"
    )
    problems = _check(root, inserted)
    assert len(problems) == 1 and "existing entry of the migration list moved" in problems[0]


def test_a_measured_entry_removed_refuses(root: Path) -> None:
    removed = APPENDED.replace("    BMigration(),\n", "")
    assert any("only as an append" in p for p in _check(root, removed))


def test_a_measured_entry_moved_refuses(root: Path) -> None:
    swapped = BEFORE.replace(
        "    AMigration(),\n    # 0096 does b, at 2.8.46.\n    BMigration(),\n",
        "    BMigration(),\n    # 0096 does b, at 2.8.46.\n    AMigration(),\n",
    )
    assert any("only as an append" in p for p in _check(root, swapped))


def test_a_changed_line_refuses_even_when_the_entries_stay(root: Path) -> None:
    """A comment or an import changed is an edit, not an append."""
    changed = APPENDED.replace("# 0096 does b, at 2.8.46.", "# 0096 does b, at 2.8.99.")
    assert any("only as an append" in p for p in _check(root, changed))


def test_code_added_outside_the_list_and_the_imports_refuses(root: Path) -> None:
    extra = APPENDED + "\n_MIGRATIONS.pop(0)\n"
    assert any("only as an append" in p for p in _check(root, extra))


def test_an_append_still_needs_a_ready_record_that_lists_the_registry(root: Path) -> None:
    (root / "docs/changes/0097_c.md").unlink()
    problems = _check(root, APPENDED)
    assert problems and all("0097_c" not in p for p in problems)


def test_a_measured_record_s_own_module_still_refuses_another_record_s_edit(root: Path) -> None:
    """The version lives in the migration's module, not the registry; that file stays guarded."""
    mod = "src/podcast_scraper/upgrade/migrations/m0096_b.py"
    _record(root, "0097_c", [mod, REG])
    problems = cg.check_edit(root, [mod], proposed={mod: ("x = 1\n", "x = 2\n")})
    assert problems and any("0096_b.md" in p for p in problems)


def test_the_config_names_the_registry() -> None:
    root = Path(__file__).resolve().parents[4]
    assert cg.load_config(root)["registry"] == REG


def _hook(root: Path, call: dict) -> str:
    out = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(call),
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
    )
    return out.stdout


def test_the_edit_hook_lets_an_appending_edit_through_and_refuses_an_insert(root: Path) -> None:
    edit = {
        "tool_name": "Edit",
        "cwd": str(root),
        "tool_input": {
            "file_path": str(root / REG),
            "old_string": "    BMigration(),\n]\n",
            "new_string": "    BMigration(),\n    CMigration(),\n]\n",
        },
    }
    assert _hook(root, edit) == ""
    edit["tool_input"] = {
        "file_path": str(root / REG),
        "old_string": "    AMigration(),\n",
        "new_string": "    CMigration(),\n    AMigration(),\n",
    }
    assert "only as an append" in _hook(root, edit)


def test_the_write_hook_judges_the_written_text(root: Path) -> None:
    write: dict[str, Any] = {
        "tool_name": "Write",
        "cwd": str(root),
        "tool_input": {"file_path": str(root / REG), "content": APPENDED},
    }
    assert _hook(root, write) == ""
    write["tool_input"]["content"] = BEFORE.replace("    AMigration(),\n", "")
    assert "only as an append" in _hook(root, write)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_the_commit_hook_judges_the_staged_registry_against_head(root: Path) -> None:
    _git(root, "init", "-q")
    _git(root, "-c", "user.email=t@e", "-c", "user.name=t", "add", "-A")
    _git(root, "-c", "user.email=t@e", "-c", "user.name=t", "commit", "-qm", "base")
    (root / REG).write_text(APPENDED, encoding="utf-8")
    _git(root, "add", REG)
    ok = subprocess.run(
        [sys.executable, str(HOOK), "--root", str(root), "--staged"],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert ok.returncode == 0, ok.stderr
    (root / REG).write_text(BEFORE.replace("    AMigration(),\n", ""), encoding="utf-8")
    _git(root, "add", REG)
    bad = subprocess.run(
        [sys.executable, str(HOOK), "--root", str(root), "--staged"],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert bad.returncode == 1 and "only as an append" in bad.stderr


def test_only_the_registry_takes_an_append_past_a_measured_record(root: Path) -> None:
    """A module that looks like the registry is still another measured file."""
    mod = "src/podcast_scraper/upgrade/migrations/m0096_b.py"
    _record(root, "0097_c", [mod, REG])
    problems = cg.check_edit(root, [mod], proposed={mod: (BEFORE, APPENDED)})
    assert problems and any("0096_b.md" in p for p in problems)
