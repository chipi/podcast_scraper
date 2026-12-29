"""Corpus-completeness + index-staleness gates (#1494 / #1497 → #16).

Verifies the preventative guard catches a stale/absent LanceDB index, and that the corpus checks
(``db check-corpus``, whose own tests state the stages: ``db/test_db_check_corpus.py``) are the
gate's other half.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.corpus_completeness import (
    assess_index_staleness,
    check_corpus,
    LANCE_SCHEMA_VERSION,
)

pytestmark = pytest.mark.unit


def _write_index(root: Path, schema_version: int | None) -> None:
    idx = root / "search" / "lance_index"
    idx.mkdir(parents=True, exist_ok=True)
    meta = {} if schema_version is None else {"schema_version": schema_version}
    (idx / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")


# ---------------- index staleness (#1494) ----------------


def test_index_fresh_is_ok(tmp_path: Path):
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    s = assess_index_staleness(tmp_path)
    assert s.present and not s.stale and s.ok
    assert s.served_version == LANCE_SCHEMA_VERSION


def test_index_old_schema_is_stale(tmp_path: Path):
    _write_index(tmp_path, 1)  # the FAISS-era v1 on v3 code — the #1494 incident
    s = assess_index_staleness(tmp_path)
    assert s.present and s.stale and not s.ok
    assert "stale" in s.reason()


def test_index_absent_is_not_ok(tmp_path: Path):
    s = assess_index_staleness(tmp_path)
    assert not s.present and not s.ok
    assert "no LanceDB index" in s.reason()


# ---------------- CLI-level verdict ----------------


import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_check(corpus: Path) -> "subprocess.CompletedProcess[str]":
    from podcast_scraper.db.settings import ENV_CORPUS_RO_URL
    from tests._database import worker_database_url

    url = worker_database_url()
    assert url is not None, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    return subprocess.run(
        ["make", "corpus-completeness-check", f"CORPUS_DIR={corpus}"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, ENV_CORPUS_RO_URL: url},
    )


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
def test_make_target_exits_nonzero_on_a_failing_gate(tmp_path: Path):
    """The `make corpus-completeness-check` wiring must exit non-zero when the gate fails: the
    wrapper is what makes it usable as a pre-deploy gate, not just check_corpus."""
    bad = tmp_path / "bad"
    bad.mkdir()
    _write_index(bad, 1)  # a stale index fails the gate whatever the rows hold
    r = _make_check(bad)
    assert r.returncode != 0
    assert "VERDICT: FAIL" in (r.stdout + r.stderr)


def test_make_target_requires_corpus_dir():
    r = subprocess.run(
        ["make", "corpus-completeness-check"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "CORPUS_DIR"},
    )
    assert r.returncode != 0
    assert "CORPUS_DIR required" in (r.stdout + r.stderr)


# ---------------- the gate: check-corpus and the index (plan row 22) ----------------


def _check_corpus_answering(monkeypatch: pytest.MonkeyPatch, failing: dict[str, int]) -> list[str]:
    """With check-corpus answering ``failing`` (name -> count); returns the names of the checks it
    was asked to run."""
    from podcast_scraper.db import corpus_checks
    from podcast_scraper.db.corpus_checks import CheckResult

    asked: list[str] = []

    def run(checks: list[corpus_checks.Check]) -> list[CheckResult]:
        asked.extend(c.name for c in checks)
        return [
            CheckResult(c.name, failing.get(c.name, 0), ("x",) if c.name in failing else (), 0.0)
            for c in checks
        ]

    monkeypatch.setattr(corpus_checks, "run_on_corpus_db", run)
    return asked


def test_it_is_check_corpus_and_the_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.db.corpus_checks import NAMES

    asked = _check_corpus_answering(monkeypatch, {})
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    ok, text = check_corpus(tmp_path)
    assert ok, text
    assert asked == list(NAMES)
    assert f"index: index schema v{LANCE_SCHEMA_VERSION} matches" in text
    assert "PASS present_insights" in text and text.endswith("VERDICT: PASS")


def test_a_failing_check_fails_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _check_corpus_answering(monkeypatch, {"present_theme_build": 1})
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    ok, text = check_corpus(tmp_path)
    assert not ok
    assert "FAIL present_theme_build: 1 e.g. x" in text and text.endswith("VERDICT: FAIL")


def test_a_stale_or_absent_index_fails_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _check_corpus_answering(monkeypatch, {})
    ok, text = check_corpus(tmp_path)
    assert not ok and "no LanceDB index" in text
    _write_index(tmp_path, 1)
    ok, text = check_corpus(tmp_path)
    assert not ok and "stale" in text
