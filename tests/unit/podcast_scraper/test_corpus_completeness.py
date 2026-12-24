"""Corpus-completeness + index-staleness gates (#1494 / #1497 → #16).

Verifies the preventative guard catches exactly the shapes the two incidents produced:
a stale/absent LanceDB index, and a corpus missing typed edges / enrichments / diarization.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.corpus_completeness import (
    assess_completeness,
    assess_index_staleness,
    check_corpus,
    format_report,
    LANCE_SCHEMA_VERSION,
)

pytestmark = pytest.mark.unit


def _write_index(root: Path, schema_version: int | None) -> None:
    idx = root / "search" / "lance_index"
    idx.mkdir(parents=True, exist_ok=True)
    meta = {} if schema_version is None else {"schema_version": schema_version}
    (idx / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_episode(root: Path, eid: str, edge_types: list[str]) -> None:
    run = root / "feeds" / "feedA" / "run_1" / "metadata"
    run.mkdir(parents=True, exist_ok=True)
    edges = [{"type": t, "from": f"a:{i}", "to": f"b:{i}"} for i, t in enumerate(edge_types)]
    (run / f"{eid}.gi.json").write_text(
        json.dumps({"episode": {"episode_id": eid}, "edges": edges}), encoding="utf-8"
    )


def _write_enrichments(root: Path) -> None:
    enr = root / "feeds" / "feedA" / "run_1" / "enrichments"
    enr.mkdir(parents=True, exist_ok=True)
    (enr / "insight_density.json").write_text("{}", encoding="utf-8")


def _write_topic_clusters(root: Path) -> None:
    idx = root / "search"
    idx.mkdir(parents=True, exist_ok=True)
    (idx / "topic_clusters.json").write_text(json.dumps({"clusters": [{"id": "tc1"}]}), "utf-8")


def _complete_corpus(root: Path) -> Path:
    """A fully-populated corpus: fresh index, typed edges, diarization, enrichments, clusters."""
    _write_index(root, LANCE_SCHEMA_VERSION)
    _write_episode(root, "e1", ["HAS_EPISODE", "MENTIONS_PERSON", "MENTIONS_ORG", "SPOKEN_BY"])
    _write_enrichments(root)
    _write_topic_clusters(root)
    return root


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


# ---------------- edge / stage completeness (#1497) ----------------


def test_complete_corpus_passes(tmp_path: Path):
    _complete_corpus(tmp_path)
    report = assess_completeness(tmp_path)
    assert report.ok
    assert report.missing_hard == []
    assert report.missing_soft == []
    assert report.has_enrichments
    assert report.episodes_scanned == 1


def test_missing_has_episode_fails_hard(tmp_path: Path):
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    _write_episode(tmp_path, "e1", ["MENTIONS_PERSON", "SPOKEN_BY"])  # no item edge
    _write_enrichments(tmp_path)
    report = assess_completeness(tmp_path)
    assert not report.ok
    stages = [m.stage for m in report.missing_hard]
    # The item edge is named by GI 4.0's HAS_ITEM; a 3.1 file's HAS_EPISODE reads as it (item 70).
    assert any("HAS_ITEM" in s for s in stages)
    assert "show_episodes" in {t for m in report.missing_hard for t in m.kills}


def test_only_generic_mentions_fails_typed_drift(tmp_path: Path):
    """The exact prod drift: generic MENTIONS present but no typed MENTIONS_PERSON/ORG."""
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    _write_episode(tmp_path, "e1", ["HAS_EPISODE", "MENTIONS", "SPOKEN_BY"])
    _write_enrichments(tmp_path)
    report = assess_completeness(tmp_path)
    assert not report.ok
    assert any("MENTIONS_PERSON/ORG" in m.stage for m in report.missing_hard)


def test_missing_enrichments_fails(tmp_path: Path):
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    _write_episode(tmp_path, "e1", ["HAS_EPISODE", "MENTIONS_PERSON", "SPOKEN_BY"])
    # no enrichments/ dir
    report = assess_completeness(tmp_path)
    assert not report.ok
    assert not report.has_enrichments


def test_missing_diarization_is_soft_only(tmp_path: Path):
    """Diarization is optional (bridge-only audio) → warn, don't fail the gate."""
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    _write_episode(tmp_path, "e1", ["HAS_EPISODE", "MENTIONS_PERSON"])  # no SPOKEN_BY
    _write_enrichments(tmp_path)
    _write_topic_clusters(tmp_path)
    report = assess_completeness(tmp_path)
    assert report.ok  # hard checks pass → gate passes
    assert any("SPOKEN_BY" in m.stage for m in report.missing_soft)


def test_missing_topic_clusters_is_no_gap_when_themes_are_not_installed(tmp_path: Path):
    """ADR-168: themes are a private feature. With no extension providing them nothing builds the
    artifact and nothing serves it, so the gate must not demand it."""
    from podcast_scraper.extensions import use_extensions

    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    _write_episode(tmp_path, "e1", ["HAS_EPISODE", "MENTIONS_PERSON", "SPOKEN_BY"])
    _write_enrichments(tmp_path)
    with use_extensions([]):
        report = assess_completeness(tmp_path)
    assert report.ok and not report.themes_expected
    assert "topic_clusters.json" not in format_report(report)


def test_stale_index_fails_even_if_edges_complete(tmp_path: Path):
    _write_index(tmp_path, 1)  # stale
    _write_episode(tmp_path, "e1", ["HAS_EPISODE", "MENTIONS_PERSON", "SPOKEN_BY"])
    _write_enrichments(tmp_path)
    report = assess_completeness(tmp_path)
    assert not report.ok
    assert report.index.stale


# ---------------- CLI-level verdict ----------------


def test_check_corpus_pass_and_fail(tmp_path: Path):
    complete = tmp_path / "good"
    complete.mkdir()
    _complete_corpus(complete)
    ok, text = check_corpus(complete)
    assert ok and "VERDICT: PASS" in text

    bad = tmp_path / "bad"
    bad.mkdir()
    _write_index(bad, 1)  # stale + no edges + no enrichments
    ok2, text2 = check_corpus(bad)
    assert not ok2 and "VERDICT: FAIL" in text2


import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
def test_make_target_exits_nonzero_on_hard_gap(tmp_path: Path):
    """The `make corpus-completeness-check` wiring must exit non-zero on a HARD gap and 0 when
    complete — the wrapper is what makes it usable as a pre-deploy gate, not just check_corpus."""

    def _make(corpus: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["make", "corpus-completeness-check", f"CORPUS_DIR={corpus}"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env={**os.environ},
        )

    good = tmp_path / "good"
    good.mkdir()
    _complete_corpus(good)
    assert _make(good).returncode == 0

    bad = tmp_path / "bad"
    bad.mkdir()
    _write_index(bad, 1)  # stale + missing stages → HARD gap
    r = _make(bad)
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


# ---------------- served from rows (plan row 22) ----------------


def _walks_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper import corpus_completeness

    def refuse(*args: object) -> None:
        raise AssertionError("served from rows, a corpus file walk ran")

    for name in ("_collect_edge_types", "_has_enrichments", "_has_topic_clusters"):
        monkeypatch.setattr(corpus_completeness, name, refuse)


def _served_from_rows(monkeypatch: pytest.MonkeyPatch, failing: dict[str, int]) -> list[str]:
    """Served from rows, with check-corpus answering ``failing`` (name -> count); returns the
    names of the checks it was asked to run."""
    from podcast_scraper.db import corpus_checks
    from podcast_scraper.db.corpus_checks import CheckResult
    from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    _walks_refuse(monkeypatch)
    asked: list[str] = []

    def run(checks: list[corpus_checks.Check]) -> list[CheckResult]:
        asked.extend(c.name for c in checks)
        return [
            CheckResult(c.name, failing.get(c.name, 0), ("x",) if c.name in failing else (), 0.0)
            for c in checks
        ]

    monkeypatch.setattr(corpus_checks, "run_on_corpus_db", run)
    return asked


def test_served_from_rows_it_is_check_corpus_and_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db.corpus_checks import NAMES

    asked = _served_from_rows(monkeypatch, {})
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    ok, text = check_corpus(tmp_path)
    assert ok, text
    assert asked == list(NAMES)
    assert f"index: index schema v{LANCE_SCHEMA_VERSION} matches" in text
    assert "PASS present_insights" in text and text.endswith("VERDICT: PASS")


def test_served_from_rows_a_failing_check_fails_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_from_rows(monkeypatch, {"present_theme_build": 1})
    _write_index(tmp_path, LANCE_SCHEMA_VERSION)
    ok, text = check_corpus(tmp_path)
    assert not ok
    assert "FAIL present_theme_build: 1 e.g. x" in text and text.endswith("VERDICT: FAIL")


def test_served_from_rows_a_stale_or_absent_index_fails_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_from_rows(monkeypatch, {})
    ok, text = check_corpus(tmp_path)
    assert not ok and "no LanceDB index" in text
    _write_index(tmp_path, 1)
    ok, text = check_corpus(tmp_path)
    assert not ok and "stale" in text
