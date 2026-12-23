"""The corpus change gate: content code waits for its record; a migration lands only complete."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from podcast_scraper.quality import change_gate as cg
from podcast_scraper.upgrade.registry import get_migrations

pytestmark = [pytest.mark.unit]

REPO = Path(__file__).resolve().parents[4]
MIG = "src/podcast_scraper/upgrade/migrations/m0099_x.py"
DONE = {s: f"done for step {s}" for s in cg.LANDING_STEPS}
DONE["4"] = "Dated: 2026-10-18T06:00Z\n\nS1n 1786 -> 7."
DONE["8"] = "Verdict: GO\n\nthe reviewer's reasons; outcome {sha}"


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "config").mkdir()
    shutil.copy(REPO / cg.CONFIG_PATH, tmp_path / cg.CONFIG_PATH)
    (tmp_path / "docs/wip/changes").mkdir(parents=True)
    return tmp_path


def _record(root: Path, rid: str, cls: str, sections: dict, extra: str = "", status: str = "open"):
    body = "".join(f"## {k}. step\n\n{v}\n\n" for k, v in sorted(sections.items()))
    text = (
        f"---\nid: {rid}\nclass: {cls}   # full | light\nstatus: {status}\nissue: 1\ntouches:\n"
        f"  - {MIG}\n---\n\n# {rid}\n\n{body}{extra}"
    )
    (root / "docs/wip/changes" / f"{rid}.md").write_text(text, encoding="utf-8")


GATE = {
    "scoreboard_before": {"S1": 2},
    "scoreboard_after": {"S1": 1},
    "plan_sha256": "p",
    "episode_deltas": {},
    "code_digest": "dg",
}


MODULE_SHA = "ab" * 32


@pytest.fixture(autouse=True)
def _tree_digest(monkeypatch):
    """The fixture migration ``0099_x`` is not registered: its tree digest and its own module's
    sha256 are the fixture's."""
    real = cg.current_digest
    monkeypatch.setattr(cg, "current_digest", lambda mid: "dg" if mid == "0099_x" else real(mid))
    own = cg.own_module_sha256
    monkeypatch.setattr(
        cg, "own_module_sha256", lambda mid: MODULE_SHA if mid == "0099_x" else own(mid)
    )


def _applied(outcome_sha: str, module_sha: str = MODULE_SHA) -> str:
    """Step 10 of a record applied on prod (decision 2026-12-09)."""
    return (
        "Applied on prod: 2026-12-08 16:47:17Z to 17:37:29Z, release 706b770, run 3 ok.\n"
        "Operator go: 2026-12-08 16:46:57Z\n"
        f"Outcome sha256: {outcome_sha}\n"
        f"Accept sha256: {'cd' * 32}\n"
        f"Module sha256: {module_sha}\n"
    )


def _gate(root: Path, rid: str, computed: str, outcome: bool = True, verdict: str = "GO") -> str:
    """The gate report and (for a full change) the shipped outcome; returns the outcome sha."""
    path = root / "docs/wip/changes" / f"{rid}.gate.json"
    path.write_text(json.dumps({"computed_class": computed, **GATE}), encoding="utf-8")
    if not outcome:
        return ""
    od = root / cg.OUTCOMES_DIR
    od.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"verdict": verdict, "code_dirty": False, **GATE}).encode()
    (od / f"{rid}.json").write_bytes(raw)
    import hashlib

    return hashlib.sha256(raw).hexdigest()


def test_the_config_guards_migrations_and_only_paths_that_exist() -> None:
    """Naming, GI and the ad cut left with E04 arc 2; their own checkout gates them now."""
    config = cg.load_config(REPO)
    assert cg.is_content_code(MIG, config)
    for pattern in config["content_code"]:
        assert any(REPO.glob(pattern)), f"{pattern} guards nothing in this checkout"
    for rel in ("src/podcast_scraper/server/app_cache_warm.py", "tests/unit/x.py", "docs/a.md"):
        assert not cg.is_content_code(rel, config), rel


def test_content_code_without_a_record_is_refused_and_other_code_is_not(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert cg.check_edit(root, ["src/podcast_scraper/server/app_cache_warm.py"]) == []
    [why] = cg.check_edit(root, [MIG])
    assert "no open change record" in why and "TEMPLATE.md" in why


def test_a_record_still_on_todo_names_every_missing_step(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", {s: cg.TODO for s in cg.PRE_BUILD_STEPS})
    problems = cg.check_edit(root, [MIG])
    assert [p.split(": ")[2] for p in problems] == [f"step {s}" for s in cg.PRE_BUILD_STEPS]


def test_steps_one_to_five_done_lets_the_code_be_written(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", {s: DONE[s] for s in cg.PRE_BUILD_STEPS})
    assert cg.check_edit(root, [MIG]) == []


def test_a_measured_change_is_revised_only_after_a_newer_prediction(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    sections: dict = {s: DONE[s] for s in cg.PRE_BUILD_STEPS}
    _record(root, "0099_x", "full", sections)
    gate = root / "docs/wip/changes/0099_x.gate.json"
    gate.write_text(json.dumps({"computed_class": "full", "measured_at": "2026-10-18T08:00:00"}))
    why = cg.check_edit(root, [MIG])
    assert len(why) == 2 and "new prediction" in why[0] and "new acceptance" in why[1]
    sections["4"] = DONE["4"] + "\n\nDated: 2026-10-18T07:59\nS1n 7 -> 36."
    _record(root, "0099_x", "full", sections)
    assert len(cg.check_edit(root, [MIG])) == 2  # dated before the measurement: still refused
    sections["4"] = DONE["4"] + "\n\nDated: 2026-10-18T08:30\nS1n 7 -> 36."
    _record(root, "0099_x", "full", sections)
    [only] = cg.check_edit(root, [MIG])
    assert "new acceptance" in only  # the prediction alone is not enough
    sections["5"] = "Dated: 2026-10-18T08:40\nCriteria by the reviewer."
    _record(root, "0099_x", "full", sections)
    assert cg.check_edit(root, [MIG]) == []


def test_a_measured_change_guards_its_paths_against_another_records_edit(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", {s: DONE[s] for s in cg.PRE_BUILD_STEPS})
    gate = root / "docs/wip/changes/0099_x.gate.json"
    gate.write_text(json.dumps({"computed_class": "full", "measured_at": "2026-10-18T08:00:00"}))
    _record(root, "hook_y", "full", {s: DONE[s] for s in cg.PRE_BUILD_STEPS})  # ready, unmeasured
    problems = cg.check_edit(root, [MIG])
    assert problems and all("0099_x.md" in p for p in problems)


def test_an_unmeasured_record_does_not_block_another_ready_one(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", {s: DONE[s] for s in cg.PRE_BUILD_STEPS})
    _record(root, "0098_held", "full", {s: cg.TODO for s in cg.PRE_BUILD_STEPS})
    assert cg.check_edit(root, [MIG]) == []


def test_a_landed_record_no_longer_opens_the_path(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", DONE, status="landed")
    assert "no open change record" in cg.check_edit(root, [MIG])[0]


def _measured_with_another_ready(root: Path, status: str) -> None:
    _record(root, "0099_x", "full", {s: DONE[s] for s in cg.PRE_BUILD_STEPS}, status=status)
    gate = root / "docs/wip/changes/0099_x.gate.json"
    gate.write_text(json.dumps({"computed_class": "full", "measured_at": "2026-10-18T08:00:00"}))
    _record(root, "hook_y", "full", {s: DONE[s] for s in cg.PRE_BUILD_STEPS})


def test_a_withdrawn_measured_record_no_longer_guards_its_paths(tmp_path: Path) -> None:
    """Withdrawn: the change will never run (0057-0062 and 0064, operator 2026-12-02), so another
    ready record may write its files; while it was open, it refused them."""
    root = _repo(tmp_path)
    _measured_with_another_ready(root, "open")
    assert cg.check_edit(root, [MIG])
    _measured_with_another_ready(root, "withdrawn")
    assert cg.check_edit(root, [MIG]) == []


def test_a_withdrawn_record_alone_does_not_open_the_path(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", DONE, status="withdrawn")
    assert "no open change record" in cg.check_edit(root, [MIG])[0]


def test_a_withdrawn_migration_never_lands(tmp_path: Path) -> None:
    """Withdrawn is not landed: a registered migration whose record is withdrawn is refused."""
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", DONE, status="withdrawn")
    _gate(root, "0099_x", "full")
    assert "withdrawn" in cg.check_landing(root, ["0099_x"])[0]


@pytest.mark.parametrize(
    "prediction, why",
    [
        ("S1n will fall a lot.", "no 'Dated"),
        ("Dated: 2026-10-18\n\nS1n will fall a lot.", "no integers"),
    ],
)
def test_a_prediction_needs_a_date_and_integers(tmp_path: Path, prediction: str, why: str) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", {**{s: DONE[s] for s in cg.PRE_BUILD_STEPS}, "4": prediction})
    [problem] = cg.check_edit(root, [MIG])
    assert why in problem


def test_a_missed_step_counts_only_once_the_operator_accepted_it(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    sections = {
        **{s: DONE[s] for s in cg.PRE_BUILD_STEPS},
        "4": "MISSED: measured before predicting",
    }
    _record(root, "0099_x", "full", sections)
    assert "Operator accepted" in cg.check_edit(root, [MIG])[0]
    _record(root, "0099_x", "full", sections, extra="Operator accepted: 2026-10-18 step 4 missed\n")
    assert cg.check_edit(root, [MIG]) == []


def test_light_needs_its_reason_and_lands_only_when_the_gate_measured_light(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _record(root, "0099_x", "light", {"0": cg.TODO})
    assert "Why light" in cg.check_edit(root, [MIG])[0]
    _record(root, "0099_x", "light", {"0": "writes only artwork copies"})
    assert cg.check_edit(root, [MIG]) == []
    assert "no gate report" in cg.check_landing(root, ["0099_x"])[0]
    _gate(root, "0099_x", "full")
    problems = cg.check_landing(root, ["0099_x"])
    assert "record says light, the gate measured 'full'" in problems[0]
    assert len(problems) > 1  # measured full, so every full-method step is required too
    _gate(root, "0099_x", "light", outcome=False)
    assert cg.check_landing(root, ["0099_x"]) == []


def test_landing_needs_steps_one_to_eight_and_ignores_migrations_before_the_regime(
    tmp_path: Path,
) -> None:
    root = _repo(tmp_path)
    assert cg.check_landing(root, ["0028_old"]) == []
    assert "no change record" in cg.check_landing(root, ["0099_x"])[0]
    _record(root, "0099_x", "full", {s: DONE[s] for s in cg.PRE_BUILD_STEPS})
    sha = _gate(root, "0099_x", "full")
    assert [p.split(": ")[1] for p in cg.check_landing(root, ["0099_x"])] == [
        "step 6",
        "step 7",
        "step 8",
        "step 8",  # not done, and no 'Verdict: GO' line
    ]
    _record(root, "0099_x", "full", {**DONE, "8": DONE["8"].format(sha=sha)})
    assert cg.check_landing(root, ["0099_x"]) == []


def test_landing_needs_the_shipped_outcome_bound_to_the_record(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _gate(root, "0099_x", "full", outcome=False)
    _record(root, "0099_x", "full", {**DONE, "8": DONE["8"].format(sha="x")})
    assert "no shipped outcome" in cg.check_landing(root, ["0099_x"])[0]
    sha = _gate(root, "0099_x", "full")
    assert "does not name the outcome's sha256" in cg.check_landing(root, ["0099_x"])[0]
    _record(root, "0099_x", "full", {**DONE, "8": DONE["8"].format(sha=sha)})
    assert cg.check_landing(root, ["0099_x"]) == []
    out = root / cg.OUTCOMES_DIR / "0099_x.json"
    doc = json.loads(out.read_text())
    doc["scoreboard_after"] = {"S1": 0}  # one integer changed after the verdict
    out.write_text(json.dumps(doc))
    problems = cg.check_landing(root, ["0099_x"])
    assert any("sha256" in p for p in problems) and any("scoreboard_after" in p for p in problems)
    sha = _gate(root, "0099_x", "full", verdict="GO WITH CONDITIONS")
    _record(root, "0099_x", "full", {**DONE, "8": DONE["8"].format(sha=sha)})
    assert "is not the record's" in cg.check_landing(root, ["0099_x"])[0]


def test_landing_needs_the_last_verdict_to_be_go(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    for text, ok, v in (
        ("Verdict: NO-GO\nH1", False, "NO-GO"),
        ("Verdict: NO-GO\n\nVerdict: GO WITH CONDITIONS\nC1", True, "GO WITH CONDITIONS"),
        ("Verdict: GO\n\nVerdict: NO-GO\nrevised", False, "NO-GO"),
        ("the reviewer liked it", False, "GO"),
    ):
        sha = _gate(root, "0099_x", "full", verdict=v)
        _record(root, "0099_x", "full", {**DONE, "8": text + f" outcome {sha}"})
        assert (cg.check_landing(root, ["0099_x"]) == []) is ok, text


def test_a_written_file_is_classed_by_what_changed_in_it() -> None:
    config = cg.load_config(REPO)
    meta_a = json.dumps({"content": {"speakers": [{"name": "A"}]}, "artwork": {"medium": None}})
    meta_art = json.dumps(
        {"content": {"speakers": [{"name": "A"}]}, "artwork": {"medium": "m.jpg"}}
    )
    meta_named = json.dumps({"content": {"speakers": [{"name": "B"}]}, "artwork": {"medium": None}})
    m = "feeds/f/run/metadata/e.metadata.json"
    assert cg.classify_written([(m, meta_a.encode(), meta_art.encode())], config)[0] == "light"
    cls, why = cg.classify_written([(m, meta_a.encode(), meta_named.encode())], config)
    assert cls == "full" and "content.speakers" in why[0]
    assert (
        cg.classify_written([("feeds/f/run/metadata/e.gi.json", b"{}", b"{}")], config)[0] == "full"
    )
    assert cg.classify_written([("feeds/f/run/transcripts/e.txt", b"a", b"b")], config)[0] == "full"
    assert cg.classify_written([("feeds/f/run/artwork/e.jpg", b"a", b"b")], config)[0] == "light"


def test_any_gating_move_is_reported() -> None:
    metrics = ["X_hidden"]
    assert cg.gating_moves({"X_hidden": 5}, {"X_hidden": 5}, metrics) == {}
    # A missing number reads as 0, and a number that is not gating never moves the class.
    moves = cg.gating_moves({"X_hidden": 5, "quotes": 1}, {"quotes": 9}, metrics)
    assert moves == {"X_hidden": -5}


def _hook():
    spec = importlib.util.spec_from_file_location(
        "gate_hook", REPO / "scripts/hooks/corpus_change_gate_hook.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "command, written",
    [
        (f"grep -n x {MIG} 2>&1 | head", False),
        (f"sed -n 1,20p {MIG}", False),
        (f"black --check {MIG}", False),
        (f"sed -i '' 's/a/b/' {MIG}", True),
        (f"cat > {MIG} <<'EOF'", True),
        (f"cp /tmp/draft.py {MIG}", True),
        (f"black {MIG}", True),
    ],
)
def test_the_hook_sees_shell_writes_and_not_reads(
    tmp_path: Path, command: str, written: bool
) -> None:
    root = _repo(tmp_path)
    hook = _hook()
    targets = hook._targets(
        {"tool_name": "Bash", "cwd": str(root), "tool_input": {"command": command}}
    )
    assert bool(targets) is written
    if written:
        assert targets == [(root.resolve(), MIG)]


def test_the_gate_loads_on_a_python_with_no_podcast_scraper() -> None:
    """The hook runs on the system Python and loads this file by path (``_gate``), so the gate may
    import only the standard library. #2658's ``from podcast_scraper.utils.utc import as_utc`` made
    every content-code write in a checkout of that tree fail with "the gate itself failed
    (ModuleNotFoundError: No module named 'podcast_scraper')" (2026-11-29)."""
    gate = REPO / "src" / "podcast_scraper" / "quality" / "change_gate.py"
    load = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('gate', {str(gate)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['gate'] = mod\n"
        "spec.loader.exec_module(mod)\n"
    )
    # -I: no PYTHONPATH, user site or script directory; -S: no site-packages (the editable
    # install's .pth lives there), as on a Python that never had the package installed.
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", load], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "value",
    [
        datetime(2026, 11, 29, 10, 0),
        datetime(2026, 11, 29, 11, 0, tzinfo=timezone(timedelta(hours=1))),
    ],
)
def test_the_gates_own_as_utc_is_the_packages(value: datetime) -> None:
    from podcast_scraper.utils.utc import as_utc

    assert cg.as_utc(value) == as_utc(value)
    assert cg.as_utc(value).tzinfo == timezone.utc


def test_the_hook_judges_a_file_by_its_own_checkout(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    hook = _hook()
    call = {"tool_name": "Edit", "cwd": "/", "tool_input": {"file_path": str(root / MIG)}}
    assert hook._targets(call) == [(root.resolve(), MIG)]
    outside = {"tool_name": "Write", "cwd": "/", "tool_input": {"file_path": "/etc/hosts"}}
    assert hook._targets(outside) == []


def test_every_registered_migration_under_the_regime_is_allowed_to_land() -> None:
    """The CI half of the gate: a migration from 0031 on lands only with a complete record.

    Public's own migrations, against public's records: an installed Common registers its 0031 to
    0045 too, whose records and outcomes live in Common's repo and are gated there."""
    from podcast_scraper.extensions import use_extensions

    with use_extensions([]):
        assert cg.check_landing(REPO, [m.id for m in get_migrations()]) == []


def test_landing_refuses_a_stale_outcome(tmp_path: Path, monkeypatch) -> None:
    """Hook condition C2: code changed after the outcome was measured cannot land."""
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    _record(root, "0099_x", "full", {**DONE, "8": DONE["8"].format(sha=sha)})
    assert cg.check_landing(root, ["0099_x"]) == []
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    [problem] = cg.check_landing(root, ["0099_x"])
    assert "the outcome is stale" in problem
    monkeypatch.setattr(cg, "current_digest", lambda mid: None)
    [problem] = cg.check_landing(root, ["0099_x"])
    assert "not a registered migration" in problem


def test_a_landed_outcome_is_not_compared_with_todays_code(tmp_path: Path, monkeypatch) -> None:
    """Applied on prod (landed, steps 10 and 11 done): the hook guards any later apply, so a later
    edit inside the migration's import closure does not refuse it on main."""
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    sections = {**DONE, "8": DONE["8"].format(sha=sha), "10": _applied(sha), "11": "receipt PASS"}
    _record(root, "0099_x", "full", sections, status="landed")
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    assert cg.check_landing(root, ["0099_x"]) == []


def test_a_landed_migration_whose_own_module_changed_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    """The closure may change after the apply; the migration's own file may not: a changed
    migration is a new change, measured again."""
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    sections = {**DONE, "8": DONE["8"].format(sha=sha), "10": _applied(sha), "11": "receipt PASS"}
    _record(root, "0099_x", "full", sections, status="landed")
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    monkeypatch.setattr(cg, "own_module_sha256", lambda mid: "ef" * 32)
    [problem] = cg.check_landing(root, ["0099_x"])
    assert "own module changed since it was applied" in problem


def test_a_landed_record_naming_another_outcome_is_refused(tmp_path: Path, monkeypatch) -> None:
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    sections = {
        **DONE,
        "8": DONE["8"].format(sha=sha),
        "10": _applied("0" * 64),
        "11": "receipt PASS",
    }
    _record(root, "0099_x", "full", sections, status="landed")
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    [problem] = cg.check_landing(root, ["0099_x"])
    assert f"step 10 names outcome sha256 {'0' * 12}" in problem


@pytest.mark.parametrize(
    "line, why",
    [
        ("Applied on prod:", "'Applied on prod: YYYY-MM-DD"),
        ("Operator go:", "'Operator go: YYYY-MM-DD"),
        ("Outcome sha256:", "'Outcome sha256:"),
        ("Module sha256:", "'Module sha256:"),
    ],
)
def test_a_landed_record_needs_each_apply_line(
    tmp_path: Path, monkeypatch, line: str, why: str
) -> None:
    """``Accept sha256:`` is the one optional line: only a run that stopped at the hook has one."""
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    step10 = "\n".join(x for x in _applied(sha).splitlines() if not x.startswith(line))
    sections = {**DONE, "8": DONE["8"].format(sha=sha), "10": step10, "11": "receipt PASS"}
    _record(root, "0099_x", "full", sections, status="landed")
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    [problem] = cg.check_landing(root, ["0099_x"])
    assert why in problem and "stale" not in problem


def test_a_landed_record_without_the_accept_line_lands(tmp_path: Path, monkeypatch) -> None:
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    step10 = "\n".join(x for x in _applied(sha).splitlines() if not x.startswith("Accept"))
    sections = {**DONE, "8": DONE["8"].format(sha=sha), "10": step10, "11": "receipt PASS"}
    _record(root, "0099_x", "full", sections, status="landed")
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    assert cg.check_landing(root, ["0099_x"]) == []


def test_a_landed_record_without_the_apply_evidence_is_refused(tmp_path: Path, monkeypatch) -> None:
    """``status: landed`` alone does not release the stale check: steps 10 and 11 must hold it."""
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    sections = {**DONE, "8": DONE["8"].format(sha=sha), "10": _applied(sha), "11": "_TODO_"}
    _record(root, "0099_x", "full", sections, status="landed")
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    [problem] = cg.check_landing(root, ["0099_x"])
    assert "landed: step 11: not done" in problem
    assert "stale" not in problem


def test_a_landed_record_needs_step_10_too(tmp_path: Path, monkeypatch) -> None:
    """Step 10 (prod's plan against the clone's) is half the apply's evidence, not optional."""
    root = _repo(tmp_path)
    sha = _gate(root, "0099_x", "full")
    sections = {**DONE, "8": DONE["8"].format(sha=sha), "10": "_TODO_", "11": "receipt PASS"}
    _record(root, "0099_x", "full", sections, status="landed")
    monkeypatch.setattr(cg, "current_digest", lambda mid: "changed")
    [problem] = cg.check_landing(root, ["0099_x"])
    assert "landed: step 10: not done" in problem


def _review(minutes: str, verdict: str, date: str = "2026-11-05", budget: bool = True) -> str:
    line = "Review budget: minutes 5, tokens 40000\n\n" if budget else ""
    return (
        f"{line}REVIEW 0099_x {date}  commit abc  reviewer fresh  {minutes}\n"
        f"INPUTS READ: x\nVERDICT: {verdict}  the deciding item\n"
    )


@pytest.mark.parametrize(
    "review, problem",
    [
        (_review("minutes 4", "GO"), None),
        (_review("minutes 14", "INCOMPLETE"), None),
        (_review("minutes 14", "GO"), "past the 10-minute hard stop"),
        (_review("", "GO"), "reports no 'minutes <n>'"),
        (_review("minutes 3", "GO", budget=False), "no 'Review budget:"),
        (_review("minutes 60", "GO", date="2026-10-27"), None),  # before the rule: stands as read
    ],
)
def test_a_review_keeps_the_4a_budget(tmp_path: Path, review: str, problem) -> None:
    """Method §4a: 5 minutes, a hard stop at 10 that returns INCOMPLETE, and the budget stated.
    The first read under it used 128,701 tokens against a 40k budget (2026-10-27)."""
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", {**DONE, "8": review})
    rec = cg.parse_record(root / "docs/wip/changes/0099_x.md")
    assert rec is not None
    found = cg.review_budget_problems(rec)
    if problem is None:
        assert found == []
    else:
        assert len(found) == 1 and problem in found[0], found


def test_every_record_in_the_repo_keeps_the_review_budget() -> None:
    assert cg.check_reviews(REPO) == []


def _problems(tmp_path: Path, body: str) -> list:
    root = _repo(tmp_path)
    _record(root, "0099_x", "full", {**DONE, "8": body})
    rec = cg.parse_record(root / "docs/wip/changes/0099_x.md")
    assert rec is not None
    return cg.review_budget_problems(rec)


def test_a_review_without_its_verdict_line_is_a_problem(tmp_path: Path) -> None:
    body = "Review budget: minutes 5, tokens 40000\n\nREVIEW 0099_x 2026-11-05 minutes 3\nnotes\n"
    [problem] = _problems(tmp_path, body)
    assert "no 'VERDICT:' line" in problem


def test_each_review_is_checked_on_its_own_block(tmp_path: Path) -> None:
    """Review 1, 2026-11-04: the second block's budget line and minutes were read off the first."""
    first = _review("minutes 4", "GO")
    second = "REVIEW 0099_x 2026-11-06  reviewer fresh  minutes 14\nVERDICT: GO  re-read\n"
    found = _problems(tmp_path, first + "\n" + second)
    assert len(found) == 2, found
    assert any("2026-11-06" in p and "hard stop" in p for p in found)
    assert any("2026-11-06" in p and "Review budget" in p for p in found)


def test_a_missing_verdict_does_not_borrow_the_next_blocks(tmp_path: Path) -> None:
    first = "Review budget: minutes 5, tokens 1\n\nREVIEW 0099_x 2026-11-05  reviewer a\nnotes\n"
    second = _review("minutes 4", "GO", date="2026-11-06")
    found = _problems(tmp_path, first + "\n" + second)
    assert any("2026-11-05" in p and "VERDICT" in p for p in found), found
    assert any("2026-11-05" in p and "minutes" in p for p in found), found


def test_the_budget_line_states_tokens_too(tmp_path: Path) -> None:
    body = "Review budget: minutes 5\n\nREVIEW 0099_x 2026-11-05 minutes 3\nVERDICT: GO  x\n"
    [problem] = _problems(tmp_path, body)
    assert "tokens <n>" in problem


def test_a_review_header_without_a_date_is_a_problem(tmp_path: Path) -> None:
    body = "Review budget: minutes 5, tokens 1\n\nREVIEW 0099_x yesterday minutes 3\nVERDICT: GO\n"
    [problem] = _problems(tmp_path, body)
    assert "no date" in problem


def test_an_indented_budget_line_counts(tmp_path: Path) -> None:
    """Review 2, 2026-11-04: a budget line inside a list item was not seen."""
    body = (
        "- Review budget: minutes 5, tokens 40000\n\n"
        "REVIEW 0099_x 2026-11-05 minutes 3\nVERDICT: GO\n"
    )
    assert _problems(tmp_path, body) == []


def test_three_reviews_are_three_blocks(tmp_path: Path) -> None:
    reviews = [_review("minutes 3", "GO", date=f"2026-11-0{d}") for d in (5, 6, 7)]
    (tmp_path / "ok").mkdir()
    assert _problems(tmp_path / "ok", "\n".join(reviews)) == []
    late = reviews[:2] + [_review("minutes 13", "GO", date="2026-11-07")]
    (tmp_path / "late").mkdir()
    [problem] = _problems(tmp_path / "late", "\n".join(late))
    assert "2026-11-07" in problem and "hard stop" in problem


EXT = "src/ext_pkg/stages/gi/pipeline.py"


def _extension_repo(tmp_path: Path, *, with_record: bool) -> Path:
    """An extension's checkout: its own gate config and records, no copy of the gate module."""
    root = tmp_path / "ext"
    (root / "config").mkdir(parents=True)
    (root / "docs/wip/changes").mkdir(parents=True)
    (root / EXT).parent.mkdir(parents=True)
    (root / EXT).write_text("x = 1\n", encoding="utf-8")
    config = json.loads((REPO / cg.CONFIG_PATH).read_text(encoding="utf-8"))
    config["content_code"] = ["src/ext_pkg/stages/gi/*.py"]
    (root / cg.CONFIG_PATH).write_text(json.dumps(config), encoding="utf-8")
    if with_record:
        body = "".join(f"## {k}. step\n\n{v}\n\n" for k, v in sorted(DONE.items()))
        (root / "docs/wip/changes/ext_change.md").write_text(
            "---\nid: ext_change\nclass: full\nstatus: open\nissue: 1\ntouches:\n"
            f"  - {EXT}\n---\n\n# ext_change\n\n{body}",
            encoding="utf-8",
        )
    return root


@pytest.mark.parametrize("with_record", [False, True], ids=["no_record", "record"])
def test_the_hook_gates_a_checkout_that_has_no_gate_module_of_its_own(
    tmp_path: Path, with_record: bool, capsys, monkeypatch
) -> None:
    """Moved content code is gated in its new repo by public's gate (E04 arc 2)."""
    root = _extension_repo(tmp_path, with_record=with_record)
    hook = _hook()
    call = {"tool_name": "Edit", "cwd": "/", "tool_input": {"file_path": str(root / EXT)}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(call)))
    monkeypatch.setattr(sys, "argv", ["hook"])
    assert hook.main() == 0
    out = capsys.readouterr().out
    if with_record:
        assert out == ""
    else:
        assert '"deny"' in out and "no open change record lists it" in out


def test_the_hook_sees_a_shell_write_to_another_package(tmp_path: Path) -> None:
    root = _extension_repo(tmp_path, with_record=False)
    hook = _hook()
    call = {
        "tool_name": "Bash",
        "cwd": str(root),
        "tool_input": {"command": f"sed -i 's/1/2/' {EXT}"},
    }
    assert hook._targets(call) == [(root.resolve(), EXT)]


@pytest.mark.parametrize("with_record", [False, True], ids=["no_record", "record"])
def test_the_commit_hook_gates_another_repos_staged_files(tmp_path: Path, with_record: bool):
    root = _extension_repo(tmp_path, with_record=with_record)
    git = ["git", "-C", str(root)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    run = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/hooks/corpus_change_gate_hook.py"),
            "--staged",
            "--root",
            str(root),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == (0 if with_record else 1), run.stderr
    if not with_record:
        assert EXT in run.stderr


def test_measured_at_falls_back_to_the_gate_file_time_in_utc(tmp_path: Path) -> None:
    """A gate report without ``measured_at`` is dated by its file's mtime, as aware UTC."""
    import os
    from datetime import datetime, timezone

    record = tmp_path / "x.md"
    record.write_text("", encoding="utf-8")
    gate = tmp_path / "x.gate.json"
    gate.write_text("{}", encoding="utf-8")
    os.utime(gate, (1763380000, 1763380000))
    got = cg._measured_at(cg.Record(path=record, meta={}))
    assert got == datetime.fromtimestamp(1763380000, timezone.utc)
    assert got is not None and got.tzinfo is not None


def test_a_written_change_needs_only_an_open_record_listing_it(tmp_path: Path) -> None:
    """What CI and gates-changed check over a diff: a record, not its readiness. A migration
    measured after its code was written must not fail for that code; a landed record no longer
    opens the path to a new change."""
    root = _repo(tmp_path)
    assert cg.unrecorded(root, ["src/podcast_scraper/server/app_cache_warm.py"]) == []
    [why] = cg.unrecorded(root, [MIG])
    assert "no open change record" in why
    _record(root, "0099_x", "full", {s: cg.TODO for s in cg.PRE_BUILD_STEPS})
    assert cg.unrecorded(root, [MIG]) == []
    gate = root / "docs/wip/changes/0099_x.gate.json"
    gate.write_text(json.dumps({"computed_class": "full", "measured_at": "2026-10-18T08:00:00"}))
    assert cg.check_edit(root, [MIG]) and cg.unrecorded(root, [MIG]) == []
    _record(root, "0099_x", "full", DONE, status="landed")
    assert len(cg.unrecorded(root, [MIG])) == 1


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def test_the_hook_fails_a_diff_that_changes_content_code_with_no_record(tmp_path: Path) -> None:
    """d2005461b (2026-12-19): a script wrote ``upgrade/file_rewrite.py``, which neither the edit
    hook nor an uninstalled pre-commit hook saw. ``--diff`` (CI) and ``--files`` (gates-changed)
    catch it from the change itself."""
    root = _repo(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    (root / MIG).parent.mkdir(parents=True)
    (root / MIG).write_text("x = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "an unrecorded change")
    hook = [sys.executable, str(REPO / "scripts/hooks/corpus_change_gate_hook.py"), "--root"]
    red = subprocess.run([*hook, str(root), "--diff", "HEAD^1"], capture_output=True, text=True)
    assert red.returncode == 1 and f"{MIG} is content code" in red.stderr
    named = subprocess.run([*hook, str(root), "--files", MIG], capture_output=True, text=True)
    assert named.returncode == 1
    _record(root, "0099_x", "light", {"0": "why light"})
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "its record")
    green = subprocess.run([*hook, str(root), "--diff", "HEAD~2"], capture_output=True, text=True)
    assert green.returncode == 0, green.stderr


@pytest.mark.parametrize(
    ("args", "stdin"),
    [
        (["--no-such-flag", "HEAD^1"], ""),
        (["--no-such-flag", "HEAD^1"], '{"tool_name": "Bash", "tool_input": {"command": "ls"}}'),
        ([], ""),
        ([], "not json"),
        ([], "{}"),
        ([], '{"tool_input": {"command": "ls"}}'),
        (["--files"], ""),
        (["--files", "--base", "HEAD"], ""),
        (["--diff"], ""),
        (["--root"], ""),
        (["--range"], ""),
        (["--files", "x.py", "--base"], ""),
        (["--diff", "--root", "."], ""),
    ],
    ids=[
        "unknown-flag",
        "unknown-flag-with-a-call",
        "empty-input",
        "invalid-input",
        "empty-call",
        "call-without-tool-name",
        "files-without-paths",
        "files-before-a-flag",
        "diff-last",
        "root-last",
        "range-last",
        "base-last",
        "diff-without-a-value",
    ],
)
def test_the_hook_fails_a_call_it_cannot_read(args: list, stdin: str) -> None:
    """Common's CI ran ``--diff`` against a hook with no ``--diff`` (2026-12-20): the flag fell
    through to the tool-call path, which read an empty stdin and passed. A flag the hook does not
    know, or input that is not a tool call, is an error: exit 2, which also blocks a tool call."""
    run = subprocess.run(
        [sys.executable, str(REPO / "scripts/hooks/corpus_change_gate_hook.py"), *args],
        input=stdin,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2, (run.returncode, run.stderr)
    assert "corpus change gate:" in run.stderr
    assert "Traceback" not in run.stderr


def _flip_repo(tmp_path: Path, *, open_at_base: bool) -> Path:
    """A base commit, then one change that adds ``MIG`` and leaves its record ``landed``: the
    record either was open at the base (the change lands it) or is born landed in the change."""
    root = _repo(tmp_path)
    if open_at_base:
        _record(root, "0099_x", "light", {"0": "why light"})
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    (root / MIG).parent.mkdir(parents=True)
    (root / MIG).write_text("x = 1\n", encoding="utf-8")
    _record(root, "0099_x", "light", {"0": "why light"}, status="landed")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "the code, and its record landed")
    return root


@pytest.mark.parametrize("open_at_base", [True, False], ids=["landed-in-the-change", "born-landed"])
def test_a_record_open_at_the_base_covers_a_change_that_lands_it(
    tmp_path: Path, open_at_base: bool
) -> None:
    """Reviewer of 324a7181f (2026-12-20): a PR that lands its code and flips its record to
    ``landed`` failed CI, the record listing the file (as a5191c102 and bc8ab25b9 would have). A
    record open at the base covers; one added already landed does not (written before the code)."""
    root = _flip_repo(tmp_path, open_at_base=open_at_base)
    hook = [sys.executable, str(REPO / "scripts/hooks/corpus_change_gate_hook.py"), "--root"]
    for args in (["--diff", "HEAD^1"], ["--base", "HEAD^1", "--files", MIG]):
        run = subprocess.run([*hook, str(root), *args], capture_output=True, text=True)
        assert run.returncode == (0 if open_at_base else 1), (args, run.stderr)


@pytest.mark.parametrize("history", ["opened-then-landed", "born-landed-then-more"])
def test_a_record_landed_inside_the_diff_covers_what_it_was_open_for(
    tmp_path: Path, history: str
) -> None:
    """A release branch into main (Common #196, m0061): the record is absent on main, opened on the
    branch with its code, then landed on the branch. Open at neither end of the diff, the gate
    refused it (batch 4 item 45). A version open inside the diff covers, as one open at the base
    does; a record born landed still covers nothing, however many commits follow it."""
    root = _repo(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "main: no record")
    (root / MIG).parent.mkdir(parents=True)
    (root / MIG).write_text("x = 1\n", encoding="utf-8")
    landed_now = history == "born-landed-then-more"
    _record(
        root, "0099_x", "light", {"0": "why light"}, **({"status": "landed"} if landed_now else {})
    )
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "the code under its record")
    if landed_now:
        (root / "README.md").write_text("more\n", encoding="utf-8")
    else:
        _record(root, "0099_x", "light", {"0": "why light"}, status="landed")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "the next commit")
    hook = [sys.executable, str(REPO / "scripts/hooks/corpus_change_gate_hook.py"), "--root"]
    for args in (["--diff", "HEAD~2"], ["--base", "HEAD~2", "--files", MIG]):
        run = subprocess.run([*hook, str(root), *args], capture_output=True, text=True)
        assert run.returncode == (1 if landed_now else 0), (args, run.stderr)


def _ci_step() -> str:
    import yaml

    jobs = yaml.safe_load((REPO / ".github/workflows/python-app.yml").read_text(encoding="utf-8"))
    for step in jobs["jobs"]["lint"]["steps"]:
        if step.get("name") == "Content code changed under a change record":
            return str(step["run"])
    raise AssertionError("the change-record step is gone from python-app.yml")


@pytest.mark.parametrize("event", ["workflow_dispatch", "push"])
def test_ci_diffs_a_run_with_no_before_against_the_default_branch(
    tmp_path: Path, event: str
) -> None:
    """Reviewer of 324a7181f: a dispatch or a new branch's first push printed "no base to diff" and
    passed unchecked. It diffs against the merge base with the default branch instead."""
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    (tmp_path / "work").mkdir()
    root = _repo(tmp_path / "work")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    _git(root, "remote", "add", "origin", str(origin))
    _git(root, "push", "-q", "origin", "main")
    _git(root, "checkout", "-qb", "feature")
    (root / MIG).parent.mkdir(parents=True)
    (root / MIG).write_text("x = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "an unrecorded change")
    hook = f'"{sys.executable}" "{REPO}/scripts/hooks/corpus_change_gate_hook.py" --root "$PWD"'
    script = _ci_step().replace("python3 scripts/hooks/corpus_change_gate_hook.py", hook)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "EVENT": event, "DEFAULT": "main"}
    env["BEFORE"] = "" if event == "workflow_dispatch" else "0" * 40
    run = subprocess.run(["bash", "-ec", script], cwd=root, env=env, capture_output=True, text=True)
    assert run.returncode == 1 and f"{MIG} is content code" in run.stderr, (run.stdout, run.stderr)


@pytest.mark.parametrize("undo", ["deleted", "touches-emptied", "withdrawn"])
def test_a_base_record_the_change_undoes_covers_nothing(tmp_path: Path, undo: str) -> None:
    """Reviewer of 2714271d1 (2026-12-20): a record open at the base covered a file even when the
    same change deleted it, emptied its ``touches`` or withdrew it. It covers only while it still
    exists at HEAD, still lists the file, and is open or landed."""
    root = _repo(tmp_path)
    _record(root, "0099_x", "light", {"0": "why light"})
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    (root / MIG).parent.mkdir(parents=True)
    (root / MIG).write_text("x = 1\n", encoding="utf-8")
    rec = root / "docs/wip/changes/0099_x.md"
    if undo == "deleted":
        rec.unlink()
    elif undo == "touches-emptied":
        rec.write_text(rec.read_text(encoding="utf-8").replace(f"  - {MIG}\n", ""), "utf-8")
    else:
        _record(root, "0099_x", "light", {"0": "why light"}, status="withdrawn")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "the code, and its record undone")
    hook = [sys.executable, str(REPO / "scripts/hooks/corpus_change_gate_hook.py"), "--root"]
    for args in (["--diff", "HEAD^1"], ["--base", "HEAD^1", "--files", MIG]):
        run = subprocess.run([*hook, str(root), *args], capture_output=True, text=True)
        assert run.returncode == 1 and f"{MIG} is content code" in run.stderr, (args, run.stderr)


def test_a_push_is_judged_over_every_commit_it_brings(tmp_path: Path) -> None:
    """CI diffs a push from the branch's tip before it (``github.event.before``), not from the last
    commit's parent: an unrecorded change in the first of two pushed commits still fails."""
    root = _repo(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "the tip before the push")
    before = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    (root / MIG).parent.mkdir(parents=True)
    (root / MIG).write_text("x = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "pushed 1: an unrecorded change")
    (root / "README.md").write_text("a later commit\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "pushed 2: nothing guarded")
    hook = [sys.executable, str(REPO / "scripts/hooks/corpus_change_gate_hook.py"), "--root"]
    push = subprocess.run([*hook, str(root), "--diff", before], capture_output=True, text=True)
    assert push.returncode == 1 and f"{MIG} is content code" in push.stderr
    last_only = subprocess.run([*hook, str(root), "--diff", "HEAD^1"], capture_output=True)
    assert last_only.returncode == 0  # what a last-commit diff would have let through


def test_the_refusal_names_the_configured_template_and_it_exists() -> None:
    """Batch 4 audit D6 (item 27): public's record template and README live in docs/guides, not
    docs/wip; the refusal must name the template where it is."""
    config = cg.load_config(REPO)
    assert (REPO / config["template"]).is_file()
    assert f"Start one from {config['template']} " in cg._unrecorded_reason("x.py", config)
    assert not (REPO / config["records_dir"] / "TEMPLATE.md").exists()
    assert not (REPO / config["records_dir"] / "README.md").exists()


def test_without_a_template_key_the_refusal_names_the_records_dir_template() -> None:
    """Common's config has no ``template``: its template stays in its records directory."""
    reason = cg._unrecorded_reason("x.py", {"records_dir": "docs/wip/changes"})
    assert "Start one from docs/wip/changes/TEMPLATE.md " in reason
