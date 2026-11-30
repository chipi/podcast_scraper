"""Unit tests for the upgrade CLI surface (#862): list, --json, non-TTY refusal."""

from __future__ import annotations

import json
import logging

import pytest

from podcast_scraper.upgrade.cli_handlers import parse_upgrade_argv, run_upgrade_cli

pytestmark = pytest.mark.unit
log = logging.getLogger("test")


def _run(corpus, *argv, capsys=None):
    args = parse_upgrade_argv([argv[0], "--corpus-dir", str(corpus), *argv[1:]])
    return run_upgrade_cli(args, log)


def test_missing_corpus_dir_errors(monkeypatch):
    monkeypatch.delenv("CORPUS_DIR", raising=False)
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    args = parse_upgrade_argv(["status"])
    assert run_upgrade_cli(args, log) == 1  # no --corpus-dir → error


def test_status_json(tmp_path, capsys):
    assert _run(tmp_path, "status", "--json") == 2  # pending → exit 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["up_to_date"] is False
    assert "0001_faiss_to_lance" in payload["pending"]


def test_list_text_and_json(tmp_path, capsys):
    assert _run(tmp_path, "list") == 0
    assert "0001_faiss_to_lance" in capsys.readouterr().out
    assert _run(tmp_path, "list", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert all(r["state"] == "pending" for r in rows)


def test_verify_json_with_nothing_applied(tmp_path, capsys):
    assert _run(tmp_path, "verify", "--json") == 0  # nothing applied → vacuously ok
    assert json.loads(capsys.readouterr().out) == []


def test_run_without_yes_refuses_on_non_tty(tmp_path, capsys):
    # pytest stdin is not a TTY → must refuse (safety gate), not apply.
    assert _run(tmp_path, "run") == 1
    assert "Aborted" in capsys.readouterr().out
    assert not (tmp_path / "upgrade_ledger.json").exists()


def test_run_up_to_date_is_noop(tmp_path, monkeypatch, capsys):
    # Force "nothing pending" so the up-to-date branch runs.
    from podcast_scraper.upgrade import cli_handlers

    class _UpToDate:
        state = type("S", (), {"current_version": staticmethod(lambda: "2.7.0")})()

        def status(self):
            return type("St", (), {"pending": []})()

    monkeypatch.setattr(cli_handlers, "_runner_for", lambda root: _UpToDate())
    args = parse_upgrade_argv(["run", "--corpus-dir", str(tmp_path), "--yes"])
    assert run_upgrade_cli(args, log) == 0
    assert "Up to date" in capsys.readouterr().out


def test_run_yes_json_on_empty_corpus(tmp_path, capsys):
    # No FAISS, no metadata → 0001 no-ops, 0002 native build finds nothing; --json prints.
    import json as _json

    from podcast_scraper.upgrade.registry import get_migrations

    rc = _run(tmp_path, "run", "--yes", "--json")
    assert rc == 0
    payload = _json.loads(capsys.readouterr().out)
    # Derived from the registry, not a literal list. The assertion is "a full run reports EVERY
    # registered migration"; spelling the ids out meant each new migration broke this test for a
    # reason unrelated to what it guards (0009 did, and 0008 before it). A migration on rows runs
    # only with --database (runner.py skips kind "rows"), so a file run reports every other one.
    files = {m.id for m in get_migrations() if getattr(m, "kind", None) != "rows"}
    assert {r["id"] for r in payload} == files
    assert len(payload) >= 9


def test_unknown_subcommand_errors(tmp_path):
    from argparse import Namespace

    from podcast_scraper.upgrade.cli_handlers import run_upgrade_cli

    args = Namespace(
        command="upgrade", upgrade_subcommand="bogus", corpus_dir=str(tmp_path), json=False
    )
    assert run_upgrade_cli(args, log) == 1


def test_confirm_prompt_tty(monkeypatch):
    from podcast_scraper.upgrade import cli_handlers as ch

    status = type("St", (), {"pending": [type("M", (), {"id": "0001_x"})()]})()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *_a: "y")
    assert ch._confirm(status, log) is True
    monkeypatch.setattr("builtins.input", lambda *_a: "n")
    assert ch._confirm(status, log) is False


def test_verify_text_mode_no_applied(tmp_path, capsys):
    assert _run(tmp_path, "verify") == 0  # text mode (no --json)
    assert "No applied migrations" in capsys.readouterr().out


# --- pre-upgrade snapshot (#1250-adjacent: safe in-place upgrade) -------------


def test_snapshot_corpus_creates_copy_outside_root(tmp_path):
    from podcast_scraper.upgrade.cli_handlers import _snapshot_corpus

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "marker.txt").write_text("data")
    snap = _snapshot_corpus(corpus, "2.6.1", None, log)
    assert snap is not None and snap.exists()
    # MUST live outside the corpus root, else the migrations would walk the backup.
    assert corpus.resolve() != snap.resolve()
    assert corpus.resolve() not in snap.resolve().parents
    assert (snap / "marker.txt").read_text() == "data"  # contents copied


def test_snapshot_corpus_refuses_inside_corpus(tmp_path):
    from podcast_scraper.upgrade.cli_handlers import _snapshot_corpus

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    # A snapshot dir INSIDE the corpus is refused (migrations traverse the corpus).
    assert _snapshot_corpus(corpus, "2.6.1", str(corpus / "inside"), log) is None


def test_snapshot_corpus_custom_dir(tmp_path):
    from podcast_scraper.upgrade.cli_handlers import _snapshot_corpus

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "f").write_text("x")
    dest_base = tmp_path / "snaps"
    snap = _snapshot_corpus(corpus, "2.6.1", str(dest_base), log)
    assert snap is not None and snap.parent == dest_base and (snap / "f").read_text() == "x"


# ---- D2 item 6: verify one migration, and report each check as it finishes -----------------------


class _Mig:
    def __init__(self, mid: str, ok: bool = True) -> None:
        self.id, self._ok = mid, ok
        self.verified = False

    def verify(self, ctx):
        self.verified = True
        return self._ok, f"{self.id} checked"


def _fake_runner(monkeypatch, migs):
    from podcast_scraper.upgrade import cli_handlers
    from podcast_scraper.upgrade.runner import UpgradeRunner

    runner = UpgradeRunner.__new__(UpgradeRunner)  # no registry or state from disk
    runner.migrations = migs
    runner.state = type(
        "S", (), {"applied_migration_ids": staticmethod(lambda: [m.id for m in migs])}
    )()
    monkeypatch.setattr(cli_handlers, "_runner_for", lambda root: runner)
    return runner


def test_verify_only_checks_the_named_migration(tmp_path, monkeypatch, capsys):
    migs = [_Mig("0037_named_voices_corrected"), _Mig("0038_raw_label_speakers_removed")]
    _fake_runner(monkeypatch, migs)
    assert _run(tmp_path, "verify", "--only", "0038") == 0
    out = capsys.readouterr().out
    assert "0038_raw_label_speakers_removed" in out and "0037" not in out
    assert [m.verified for m in migs] == [False, True]


def test_verify_only_an_unknown_id_is_an_error(tmp_path, monkeypatch, capsys):
    _fake_runner(monkeypatch, [_Mig("0038_raw_label_speakers_removed")])
    assert _run(tmp_path, "verify", "--only", "0099") == 2
    assert "0099" in capsys.readouterr().err


def test_verify_prints_each_result_before_the_next_check(tmp_path, monkeypatch, capsys):
    seen = []

    class _Watching(_Mig):
        def verify(self, ctx):
            seen.append(capsys.readouterr().out)  # what was printed before this check ran
            return super().verify(ctx)

    _fake_runner(monkeypatch, [_Watching("0001_a"), _Watching("0002_b", ok=False)])
    assert _run(tmp_path, "verify") == 1
    assert "0001_a" in seen[1]  # the first result was out before the second check started
