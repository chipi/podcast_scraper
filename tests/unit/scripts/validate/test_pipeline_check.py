"""pipeline-check (#2287): the recorder sees every keyed choice; the comparator fails when it must.

A check that has only ever passed proves nothing, so most of these build the failure the tool
exists to catch and assert it is reported — a lookup by a spelling the map does not hold, two
variants that drift apart, a stage that no longer matches the base ref.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "validate"))

from pipeline_check import cli, compare, drivers, recorder, report  # noqa: E402

pytestmark = pytest.mark.unit


# --- recorder ------------------------------------------------------------------------------------


@pytest.fixture
def fake_package(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A module with a language-keyed map, a non-keyed dict, and a function taking `language`."""
    mod = types.ModuleType("pc_fake_naming")
    mod.__file__ = "/tmp/pc_fake_naming.py"
    mod.WORDS_BY_LANGUAGE = {"en": ["host"], "es": ["presentador"]}
    mod.UNRELATED = {"alpha": 1, "beta": 2}

    def pick(language: Optional[str] = None) -> List[str]:
        return list(mod.WORDS_BY_LANGUAGE.get(language or "en", []))

    pick.__module__ = "pc_fake_naming"
    mod.pick = pick
    user = types.ModuleType("pc_fake_naming_user")
    user.pick = pick  # a `from pc_fake_naming import pick` copy
    monkeypatch.setitem(sys.modules, "pc_fake_naming", mod)
    monkeypatch.setitem(sys.modules, "pc_fake_naming_user", user)
    monkeypatch.setattr(recorder, "RECORDER", recorder.Recorder())
    return mod


def test_a_language_keyed_map_is_discovered_and_others_are_not(fake_package) -> None:
    rec = recorder.install(["pc_fake_naming"])
    assert rec.maps == ["pc_fake_naming.WORDS_BY_LANGUAGE"]
    assert isinstance(fake_package.WORDS_BY_LANGUAGE, recorder.RecordingMap)
    assert not isinstance(fake_package.UNRELATED, recorder.RecordingMap)


def test_every_lookup_is_logged_with_its_key_and_whether_it_hit(fake_package) -> None:
    rec = recorder.install(["pc_fake_naming"])
    fake_package.WORDS_BY_LANGUAGE.get("en")
    fake_package.WORDS_BY_LANGUAGE.get("en_gb")
    maps = [(e.key, e.hit) for e in rec.events if e.kind == "map"]
    assert maps == [("en", True), ("en_gb", False)]


def test_a_dimension_function_is_wrapped_everywhere_it_was_imported(fake_package) -> None:
    rec = recorder.install(["pc_fake_naming"])
    sys.modules["pc_fake_naming_user"].pick(language="es")
    calls = [e for e in rec.events if e.kind == "call"]
    assert [(c.site, c.key) for c in calls] == [("pc_fake_naming.pick", {"language": "es"})]
    assert calls[0].result == ["presentador"]


def test_iteration_is_not_a_decision(fake_package) -> None:
    """Reading every row (building one regex over all languages) is not a choice between them."""
    rec = recorder.install(["pc_fake_naming"])
    list(fake_package.WORDS_BY_LANGUAGE.items())
    assert rec.events == []


# --- comparator ----------------------------------------------------------------------------------


def _worker(
    results: Dict[str, Dict[str, Any]], events: Sequence[Dict[str, Any]] = ()
) -> Dict[str, Any]:
    episodes = sorted(next(iter(results.values())))
    return {
        "episodes": episodes,
        "variants": list(results),
        "results": results,
        "events": list(events),
        "normalised": {"en": "en", "en-US": "en", "English": "en", "es": "es"},
        "decision_points": {"maps": ["m.WORDS_BY_LANGUAGE"], "functions": ["m.pick"]},
        "import_time_copies": [],
        "skipped_modules": {},
    }


def _ev(kind: str, key: Any, hit: Optional[bool] = True, variant: str = "en") -> Dict[str, Any]:
    return {
        "kind": kind,
        "site": "m.WORDS_BY_LANGUAGE" if kind == "map" else "m.pick",
        "key": key,
        "hit": hit,
        "result": None,
        "caller": "m.py:1",
        "variant": variant,
        "stage": "hosts",
    }


_REC = {"hosts": {"hosts": ["Jane Doe"]}, "language": {"language": "en", "raw": "en"}}


def test_a_lookup_by_a_spelling_the_map_does_not_hold_is_a_hole() -> None:
    cand = _worker({"en": {"e1": _REC}}, [_ev("map", "en"), _ev("map", "en_gb", hit=False)])
    res = compare.evaluate("c", {"decisions_resolve_to": "en"}, cand, None)
    assert [f.kind for f in res.findings] == ["hole"]
    assert "en_gb" in res.findings[0].detail


def test_a_language_argument_that_normalises_to_the_target_is_fine() -> None:
    cand = _worker(
        {"en": {"e1": _REC}},
        [_ev("call", {"language": "English"}), _ev("call", {"language": None})],
    )
    assert compare.evaluate("c", {"decisions_resolve_to": "en"}, cand, None).passed


def test_a_language_argument_for_another_language_is_a_hole() -> None:
    cand = _worker({"en": {"e1": _REC}}, [_ev("call", {"language": "es"})])
    assert not compare.evaluate("c", {"decisions_resolve_to": "en"}, cand, None).passed


def test_variants_that_must_be_identical_but_differ_fail() -> None:
    other = {"hosts": {"hosts": []}, "language": {"language": "en", "raw": "en-US"}}
    cand = _worker({"en": {"e1": _REC}, "en-US": {"e1": other}})
    res = compare.evaluate(
        "c", {"variants_identical": True, "variants_identical_ignore": ["language.raw"]}, cand, None
    )
    assert [(f.kind, f.detail.split(":")[0]) for f in res.findings] == [("variant", "hosts")]


def test_the_ignored_field_alone_does_not_make_variants_differ() -> None:
    other = {"hosts": {"hosts": ["Jane Doe"]}, "language": {"language": "en", "raw": "en-US"}}
    cand = _worker({"en": {"e1": _REC}, "en-US": {"e1": other}})
    check = {"variants_identical": True, "variants_identical_ignore": ["language.raw"]}
    assert compare.evaluate("c", check, cand, None).passed


def test_a_stage_that_no_longer_matches_the_base_fails() -> None:
    cand = _worker({"en": {"e1": _REC}})
    base = _worker({"en": {"e1": {"hosts": {"hosts": ["Someone Else"]}}}})
    res = compare.evaluate("c", {"base_identical_stages": ["hosts"]}, cand, base)
    assert [f.kind for f in res.findings] == ["base"]
    assert res.stage_status["Host detection"] == "1 of 1 differ from base"


def test_a_pinned_value_that_does_not_hold_fails() -> None:
    cand = _worker({"en": {"e1": _REC}})
    res = compare.evaluate("c", {"expect_values": {"language.language": "es"}}, cand, None)
    assert [f.kind for f in res.findings] == ["value"]


def test_a_report_only_check_never_fails_and_reports_the_differences() -> None:
    other = {"hosts": {"hosts": []}, "language": {"language": "pt"}}
    cand = _worker({"pt-BR": {"e1": _REC}, "pt-PT": {"e1": other}})
    res = compare.evaluate("c", {"report_only": True, "variants_identical": True}, cand, None)
    assert res.passed
    assert res.report_only == {"pt-BR vs pt-PT": ["e1:hosts"]}


def test_coverage_names_the_decision_points_never_exercised() -> None:
    cand = _worker({"en": {"e1": _REC}}, [_ev("map", "en")])
    res = compare.evaluate("c", {}, cand, None)
    assert res.coverage["not_exercised"] == ["m.pick"]


def test_the_report_leads_with_the_verdict() -> None:
    cand = _worker({"en": {"e1": _REC}}, [_ev("map", "en_gb", hit=False)])
    res = compare.evaluate("c", {"decisions_resolve_to": "en"}, cand, None)
    page = report.render([res], base_label="main", candidate_label="HEAD")
    assert page.splitlines()[2].startswith("**Verdict: FAIL**")
    assert "en_gb" in page


# --- a check that checks nothing fails, loudly (batch 4 item 30) ---------------------------------


def test_a_run_that_loads_no_episode_fails_and_says_where_it_looked() -> None:
    """0 episodes passed every check: the default corpus had moved and the glob matched nothing."""
    cand = _worker({"en": {}})
    cand["corpus_glob"] = "/c/feeds/*/run_*/metadata/*.metadata.json"
    res = compare.evaluate("c", {"decisions_resolve_to": "en"}, cand, None)
    assert [f.kind for f in res.findings] == ["vacuous"]
    assert "0 episodes" in res.findings[0].detail
    assert "/c/feeds/*/run_*/metadata/*.metadata.json" in res.findings[0].detail


def test_a_stage_absent_on_every_episode_fails_and_says_when_no_extension_loaded() -> None:
    """The host, naming and ad stages moved out of this repo; absent everywhere, they compared
    equal."""
    rec = {**_REC, "naming": {"absent": "apply_diarization_to_result or segments"}}
    cand = _worker({"en": {"e1": rec, "e2": rec}})
    cand["extensions_loaded"] = 0
    res = compare.evaluate("c", {}, cand, None)
    assert [(f.kind, f.where) for f in res.findings] == [("vacuous", "naming")]
    assert "apply_diarization_to_result" in res.findings[0].detail
    assert "no extension loaded" in res.findings[0].detail


def test_a_stage_that_errors_on_every_episode_fails() -> None:
    """A hook that raises on every episode ran nothing; it must not pass as a match."""
    rec = {**_REC, "naming": {"error": "RuntimeError: roster failed"}}
    other = {**_REC, "naming": {"absent": "segments"}}
    cand = _worker({"en": {"e1": rec, "e2": other}})
    res = compare.evaluate("c", {}, cand, None)
    assert [(f.kind, f.where) for f in res.findings] == [("vacuous", "naming")]
    assert "RuntimeError: roster failed" in res.findings[0].detail


def test_a_stage_absent_on_one_episode_only_is_not_vacuous() -> None:
    """One episode without segments is that episode's gap, not a stage that never ran."""
    cand = _worker(
        {"en": {"e1": _REC, "e2": {**_REC, "hosts": {"absent": "detect_hosts_from_feed"}}}}
    )
    assert compare.evaluate("c", {}, cand, None).passed


def test_a_report_only_check_still_fails_when_it_checked_nothing() -> None:
    cand = _worker({"en": {}})
    res = compare.evaluate("c", {"report_only": True}, cand, None)
    assert not res.passed
    page = report.render([res], base_label="main", candidate_label="HEAD")
    assert page.splitlines()[2].startswith("**Verdict: FAIL**")
    assert "0 episodes" in page


# --- the moved stages are reached through the stage hooks, and the extension that owns them ------


@pytest.fixture
def owners(monkeypatch: pytest.MonkeyPatch):
    """Control which stage-hook owners exist and hide the legacy direct imports."""
    from podcast_scraper import stage_hooks
    from podcast_scraper.builtin_stage_hooks import BUILTIN

    def install(*extra: Any) -> None:
        monkeypatch.setattr(stage_hooks, "_all", lambda: iter([BUILTIN, *extra]))

    monkeypatch.setattr(drivers, "first_available", lambda *candidates: None)
    install()
    return install


def _fake_owner():
    from podcast_scraper.stage_hooks import PipelineHooks

    seen: Dict[str, Any] = {}

    def stated(title, description, language, authors):
        seen["stated"] = (title, description, language, authors)
        return [
            ("Jane Doe", "feed_statement"),
            ("Not A Host", "feed_statement_refused"),
            ("Ann Lee", "author_tag"),
        ]

    def roster(result, cfg, **context):
        seen["roster_context"] = context
        seen["roster_segments"] = result["segments"]
        segments = [
            {**s, "speaker_label": "Jane Doe" if s["speaker"] == "SPEAKER_00" else "Guest"}
            for s in result["segments"]
        ]
        voices = [
            {"voice": "SPEAKER_01", "resolved_name": None, "role": "guest", "named": False},
            {"voice": "SPEAKER_00", "resolved_name": "Jane Doe", "role": "host", "named": True},
        ]
        return {"segments": segments, "speaker_diagnostics": {"voices": voices}}

    def excise(text, *, segments=None):
        meta = types.SimpleNamespace(chars_removed=4, preroll_cut_end=2, postroll_cut_start=None)
        return text[5:], segments, meta

    hooks = PipelineHooks(
        name="fake", stated_show_hosts=stated, native_roster=roster, excise_ads=excise
    )
    return hooks, seen


def _episode(tmp_path: Path) -> Dict[str, Any]:
    segs = [
        {"start": 0.0, "end": 1.0, "text": "hello", "speaker_label": "Jane Doe"},
        {"start": 1.0, "end": 2.0, "text": "hi", "speaker_label": "Bob"},
        {"start": 2.0, "end": 3.0, "text": "again", "speaker_label": "Jane Doe"},
    ]
    (tmp_path / "segments.json").write_text(json.dumps(segs), encoding="utf-8")
    (tmp_path / "t.txt").write_text("ADS! the real words", encoding="utf-8")
    return {
        "key": "p01/e1",
        "meta": {
            "feed": {"title": "Show", "description": "d", "authors": ["Ann Lee"]},
            "episode": {"title": "Ep", "description": "ed"},
        },
        "segments_path": tmp_path / "segments.json",
        "run_root": tmp_path,
        "transcript_rel": "t.txt",
    }


def test_the_host_stage_records_what_the_owner_of_the_hook_returns(owners, tmp_path) -> None:
    hooks, seen = _fake_owner()
    owners(hooks)
    cfg = types.SimpleNamespace(feed_declared_language=None)
    rec = drivers.stage_hosts(_episode(tmp_path), cfg)
    # A name the feed statement refused is not a host; the record has the legacy shape, so a
    # base from before the move compares like for like.
    assert rec == {"hosts": ["Ann Lee", "Jane Doe"]}
    assert seen["stated"] == ("Show", "d", "en", ["Ann Lee"])


def test_the_naming_stage_hands_the_owner_anonymous_voices_and_records_its_answer(
    owners, tmp_path
) -> None:
    hooks, seen = _fake_owner()
    owners(hooks)
    rec = drivers.stage_naming(_episode(tmp_path), types.SimpleNamespace(), ["Jane Doe"])
    assert [(s["speaker"], s["text"]) for s in seen["roster_segments"]] == [
        ("SPEAKER_00", "hello"),
        ("SPEAKER_01", "hi"),
        ("SPEAKER_00", "again"),
    ]
    assert seen["roster_context"] == {
        "feed_hosts": ["Jane Doe"],
        "episode_title": "Ep",
        "episode_description": "ed",
        "detection_ran": True,
        "detected_speaker_names": None,
    }
    assert rec["labels"] == ["Guest", "Jane Doe"]
    assert [v["voice"] for v in rec["voices"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert rec["voices"][0]["resolved_name"] == "Jane Doe"


def test_the_ad_stage_records_what_the_owner_of_the_hook_cuts(owners, tmp_path) -> None:
    hooks, _ = _fake_owner()
    owners(hooks)
    rec = drivers.stage_ad_regions(_episode(tmp_path), types.SimpleNamespace())
    assert "absent" not in rec
    assert rec["kept"] == drivers.text_digest("the real words")
    assert (rec["removed_chars"], rec["preroll_end"], rec["postroll_start"]) == (4, 2, None)


def test_a_hook_nobody_sets_is_absent_not_a_fall_through_to_the_default(owners, tmp_path) -> None:
    """The dispatchers answer with a default when no owner sets the hook; that default is not
    a stage that ran."""
    cfg = types.SimpleNamespace(feed_declared_language=None)
    ep = _episode(tmp_path)
    assert drivers.stage_hosts(ep, cfg) == {
        "absent": "stated_show_hosts (no owner) or detect_hosts_from_feed"
    }
    assert drivers.stage_naming(ep, cfg, None) == {
        "absent": "native_roster (no owner) or apply_diarization_to_result"
    }
    assert drivers.stage_ad_regions(ep, cfg) == {
        "absent": "excise_ads (no owner) or excise_ad_regions"
    }


def test_the_legacy_function_still_answers_for_a_base_ref_from_before_the_move(
    owners, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        drivers,
        "first_available",
        lambda *candidates: (lambda title, description, authors, _x, language=None: ["Old Host"]),
    )
    cfg = types.SimpleNamespace(feed_declared_language=None)
    assert drivers.stage_hosts(_episode(tmp_path), cfg) == {"hosts": ["Old Host"]}


# --- --extension ---------------------------------------------------------------------------------


def _extension_checkout(root: Path, *, table: bool = True, name: str = "acme-ext") -> Path:
    (root / "src").mkdir(parents=True)
    body = f'[project]\nname = "{name}"\nversion = "1.0"\n'
    if table:
        body += (
            '\n[project.entry-points."podcast_scraper.extensions"]\n'
            'acme = "acme_ext:register"\nother = "acme_ext.other:register"\n'
        )
    (root / "pyproject.toml").write_text(body, encoding="utf-8")
    return root


def test_an_extension_path_without_the_entry_point_table_is_refused(tmp_path) -> None:
    checkout = _extension_checkout(tmp_path / "ext", table=False)
    with pytest.raises(SystemExit) as exc:
        cli.inspect_extension(str(checkout))
    assert "podcast_scraper.extensions" in str(exc.value)


def test_an_extension_path_without_src_is_refused(tmp_path) -> None:
    checkout = _extension_checkout(tmp_path / "ext")
    (checkout / "src").rmdir()
    with pytest.raises(SystemExit) as exc:
        cli.inspect_extension(str(checkout))
    assert "src" in str(exc.value)


def test_a_valid_extension_gets_a_shim_with_its_entry_points(tmp_path) -> None:
    ext = cli.inspect_extension(str(_extension_checkout(tmp_path / "ext")))
    shim_dir = cli.write_shims([ext], tmp_path / "shims")
    info = shim_dir / "acme_ext-0.0.0.dist-info"
    assert (info / "METADATA").read_text() == (
        "Metadata-Version: 2.1\nName: acme-ext\nVersion: 0.0.0\n"
    )
    assert (info / "entry_points.txt").read_text() == (
        "[podcast_scraper.extensions]\nacme = acme_ext:register\nother = acme_ext.other:register\n"
    )


def test_the_worker_path_holds_the_extension_src_and_its_shim(monkeypatch, tmp_path) -> None:
    ext = cli.inspect_extension(str(_extension_checkout(tmp_path / "ext")))
    shims = cli.write_shims([ext], tmp_path / "shims")
    seen: Dict[str, Any] = {}

    def fake_run(cmd, cwd=None, env=None, **kw):
        seen["env"] = env
        (tmp_path / "out.json").write_text("{}", encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="done\n", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    args = types.SimpleNamespace(
        locales=None, feeds="", profile="", overrides="{}", extensions=[ext], extension_shims=shims
    )
    cli.run_worker(tmp_path / "pub" / "src", tmp_path, {}, args, tmp_path / "out.json")
    parts = seen["env"]["PYTHONPATH"].split(":")
    assert parts[0] == str(tmp_path / "pub" / "src")
    assert str(shims) in parts
    assert str(ext.path / "src") in parts
    assert parts[-1] == str(cli.TOOL_DIR.parent)


def test_the_report_header_names_the_extensions_the_run_included() -> None:
    res = compare.CheckResult(name="c", episodes=1, variants=["en"])
    page = report.render(
        [res], base_label=None, candidate_label="HEAD", extensions=["/x/ext (sha abc123)"]
    )
    assert "/x/ext (sha abc123)" in page
    assert "(same for both sides): none" in report.render(
        [res], base_label=None, candidate_label="HEAD"
    )


def test_the_absent_message_names_the_extensions_variable() -> None:
    rec = {**_REC, "naming": {"absent": "x"}}
    cand = _worker({"en": {"e1": rec}})
    cand["extensions_loaded"] = 0
    res = compare.evaluate("c", {}, cand, None)
    assert "EXTENSIONS=<extension checkout>" in res.findings[0].detail


# --- the make target -----------------------------------------------------------------------------


def _make_dry_run(*variables: str, env: Optional[Dict[str, str]] = None) -> str:
    import os
    import shutil
    import subprocess

    if shutil.which("make") is None:
        pytest.skip("make is not installed")
    environ = {k: v for k, v in os.environ.items() if k != "CORPUS"}
    environ.update(env or {})
    out = subprocess.run(
        ["make", "-n", "pipeline-check", *variables],
        cwd=REPO_ROOT,
        env=environ,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout


def test_make_leaves_the_corpus_to_the_expectations_unless_one_is_given() -> None:
    assert "--corpus" not in _make_dry_run()
    assert '--corpus "tests/x"' in _make_dry_run("CORPUS=tests/x")
    assert '--corpus "tests/y"' in _make_dry_run(env={"CORPUS": "tests/y"})


def test_make_passes_one_extension_flag_per_checkout() -> None:
    out = _make_dry_run("EXTENSIONS=/a /b")
    assert '--extension "/a"' in out
    assert '--extension "/b"' in out
    assert out.count("--extension") == 2
    assert "--extension" not in _make_dry_run()
