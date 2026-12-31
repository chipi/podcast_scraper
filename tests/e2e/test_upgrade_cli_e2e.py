"""Pytest E2E: ``upgrade`` + ``index-two-tier`` CLI entrypoints (RFC-090 / #862).

Exercises the real operator commands end-to-end via subprocess (coverage is captured
through coverage.py's subprocess patching) so the migration / LanceDB / upgrade-runner
code is covered at the E2E layer, not just unit/integration.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterator

import pytest

from tests.e2e.conftest import requires

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

pytestmark = [pytest.mark.e2e, pytest.mark.critical_path]

pytest.importorskip("lancedb")


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "podcast_scraper.cli", *args]
    return subprocess.run(
        cmd, capture_output=True, text=True, cwd=str(cwd), timeout=180, env=os.environ.copy()
    )


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _build_corpus(root: Path) -> None:
    """A minimal corpus of artifacts (metadata + gi.json + transcript) the native two-tier
    build (0002) indexes into LanceDB, so a post-migration ``search`` exercises the real path
    (#995 — FAISS retired; the index is built natively from artifacts, not migrated).
    """
    meta = root / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    (root / "ep1.txt").write_text(
        "Markets moved as the central bank signaled a rate policy shift.", encoding="utf-8"
    )
    (meta / "ep1.gi.json").write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": "insight:n1",
                        "type": "Insight",
                        "properties": {"text": "the central bank shifted monetary policy"},
                    },
                    {
                        "id": "quote:q1",
                        "type": "Quote",
                        "properties": {"timestamp_start_ms": 0, "timestamp_end_ms": 4000},
                    },
                ],
                "edges": [{"type": "SUPPORTED_BY", "from": "insight:n1", "to": "quote:q1"}],
            }
        ),
        encoding="utf-8",
    )
    (meta / "ep1.metadata.json").write_text(
        json.dumps(
            {
                "episode": {"episode_id": "ep1"},
                "feed": {"feed_id": "show1"},
                "content": {"transcript_file_path": "ep1.txt"},
                "grounded_insights": {"artifact_path": "metadata/ep1.gi.json"},
            }
        ),
        encoding="utf-8",
    )
    (root / "corpus_manifest.json").write_text(
        json.dumps({"produced_by": {"code_version": "2.6.0"}}), encoding="utf-8"
    )


def _first_step_that_runs_alone(corpus: Path) -> tuple[str, str, str | None] | None:
    """The first pending step the outcome hook makes run alone (a regime migration with a plan,
    or one whose plan it cannot read), as ``(id, its version, the version before it)``; None when
    there is none (Public's own chain: none of its steps has a plan on this corpus)."""
    from podcast_scraper.upgrade import outcome_hook
    from podcast_scraper.upgrade.cli_handlers import _runner_for

    pending = _runner_for(corpus).pending()
    for i, mig in enumerate(pending):
        if not outcome_hook.in_regime(mig.id):
            continue
        try:
            planned = bool(outcome_hook.episode_plan(mig, corpus))
        except outcome_hook.HookError:
            planned = True
        if planned:
            before = pending[i - 1].to_version if i else None
            return mig.id, mig.to_version, before
    return None


def _status(corpus: Path, cwd: Path) -> dict:
    r = _run_cli(["upgrade", "status", "--corpus-dir", str(corpus), "--json"], cwd)
    status: dict = json.loads(r.stdout)
    return status


def _run_to_the_step_that_runs_alone(
    corpus: Path, cwd: Path, step: str, version: str, before: str | None
) -> None:
    """An installed extension's step that runs alone (ADR-174) applies only as measured on a clone
    of the corpus it was measured on, which a test corpus is not. So the chain runs in the steps
    the hook asks for, up to that step: a bare run is refused before anything is written, every
    step before it applies and verifies, and the step itself, alone, is refused too."""
    r = _run_cli(["upgrade", "run", "--corpus-dir", str(corpus), "--yes"], cwd)
    assert r.returncode == 3, f"bare run: {r.returncode} {r.stderr!r}"
    assert f"{step} runs alone" in r.stdout + r.stderr
    assert _status(corpus, cwd)["applied"] == []
    assert before is not None, f"{step} is the first pending step"

    r = _run_cli(["upgrade", "run", "--corpus-dir", str(corpus), "--yes", "--to", before], cwd)
    assert r.returncode == 0, f"run --to {before}: {r.returncode} {r.stderr!r}"
    assert (corpus / "search" / "lance_index").exists()
    applied = _status(corpus, cwd)["applied"]
    assert applied and step not in applied
    # The step every corpus-writing path ends with, when an installed extension registers it: a
    # migration that verifies against the identity ledger finds one, as after a real apply.
    from podcast_scraper.extensions import cli_command

    if cli_command("identity-ledger") is not None:
        r = _run_cli(["identity-ledger", "--output-dir", str(corpus)], cwd)
        assert r.returncode == 0, f"identity-ledger: {r.returncode} {r.stderr!r}"
    r = _run_cli(["upgrade", "verify", "--corpus-dir", str(corpus)], cwd)
    assert r.returncode == 0, f"verify: {r.returncode} {r.stdout!r}"

    r = _run_cli(["upgrade", "run", "--corpus-dir", str(corpus), "--yes", "--to", version], cwd)
    assert r.returncode == 3, f"{step} alone: {r.returncode} {r.stderr!r}"
    assert "OUTCOME HOOK" in r.stdout + r.stderr
    assert _status(corpus, cwd)["applied"] == applied


class TestUpgradeCliE2E:
    @requires("sentence_transformers")  # builds a real index / runs the ML pipeline
    def test_upgrade_full_chain_via_cli(self, project_root: Path, tmp_path: Path) -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        _build_corpus(corpus)

        # status → pending (exit 2)
        r = _run_cli(["upgrade", "status", "--corpus-dir", str(corpus)], project_root)
        assert r.returncode == 2, f"status: {r.returncode} {r.stderr!r}"

        # list → both migrations shown
        r = _run_cli(["upgrade", "list", "--corpus-dir", str(corpus)], project_root)
        assert r.returncode == 0 and "0001_faiss_to_lance" in r.stdout

        # dry-run → writes nothing, exit 0
        r = _run_cli(["upgrade", "run", "--corpus-dir", str(corpus), "--dry-run"], project_root)
        assert r.returncode == 0
        assert not (corpus / "search" / "lance_index").exists()

        stop = _first_step_that_runs_alone(corpus)
        if stop is None:
            # run --yes → 0001 no-op (FAISS retired), 0002 builds LanceDB natively, records ledger
            r = _run_cli(["upgrade", "run", "--corpus-dir", str(corpus), "--yes"], project_root)
            assert r.returncode == 0, f"run: {r.returncode} {r.stderr!r}"
            assert (corpus / "search" / "lance_index").exists()
            assert (corpus / "upgrade_ledger.json").is_file()

            # status after → up to date (exit 0); verify → ok
            assert (
                _run_cli(
                    ["upgrade", "status", "--corpus-dir", str(corpus)], project_root
                ).returncode
                == 0
            )
            assert (
                _run_cli(
                    ["upgrade", "verify", "--corpus-dir", str(corpus)], project_root
                ).returncode
                == 0
            )

            # JSON surface
            r = _run_cli(["upgrade", "status", "--corpus-dir", str(corpus), "--json"], project_root)
            assert json.loads(r.stdout)["up_to_date"] is True
        else:
            _run_to_the_step_that_runs_alone(corpus, project_root, *stop)

        # Search path: `search` hits the LanceDB two-tier index built above — the single
        # search path (FAISS retired, #995). Exercises hybrid_search + corpus_search
        # through the real CLI. Its transcript hits are read from the corpus rows only
        # (r-search slice 3), so the corpus is imported into the test database first (a catalog
        # read imports it, tests._corpus_rows) and the CLI reads it as corpus_ro.
        from podcast_scraper.db.settings import ENV_CORPUS_RO_URL
        from podcast_scraper.server import catalog_cache
        from tests._database import worker_database_url

        url = worker_database_url()
        assert url is not None, "the search step needs PODCAST_TEST_DATABASE_URL"
        catalog_cache._catalog_rows(corpus)
        env = {**os.environ, ENV_CORPUS_RO_URL: url}
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "podcast_scraper.cli",
                "search",
                "central bank policy",
                "--output-dir",
                str(corpus),
                "--top-k",
                "5",
            ],
            capture_output=True,
            text=True,
            cwd=str(project_root),
            timeout=180,
            env=env,
        )
        assert r.returncode == 0, f"hybrid search: {r.returncode} {r.stderr!r}"

    def test_upgrade_no_faiss_corpus(self, project_root: Path, tmp_path: Path) -> None:
        # Corpus with a manifest but no FAISS index: 0001 no-ops, 0002 native-builds
        # (empty → nothing) — exercises the no-FAISS migration branches.
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "corpus_manifest.json").write_text(
            json.dumps({"produced_by": {"code_version": "2.6.0"}}), encoding="utf-8"
        )
        # An installed extension whose migrations verify against the identity ledger registers
        # the command that writes it, the step every corpus-writing path ends with: the corpus
        # gets its ledger as a real one does, and that verify stays strict (no ledger fails it).
        from podcast_scraper.extensions import cli_command

        if cli_command("identity-ledger") is not None:
            r = _run_cli(["identity-ledger", "--output-dir", str(corpus)], project_root)
            assert r.returncode == 0, f"identity-ledger: {r.returncode} {r.stderr!r}"
        assert (
            _run_cli(
                ["upgrade", "run", "--corpus-dir", str(corpus), "--yes"], project_root
            ).returncode
            == 0
        )
        assert (
            _run_cli(["upgrade", "verify", "--corpus-dir", str(corpus)], project_root).returncode
            == 0
        )

    def test_upgrade_status_missing_corpus_dir(self, project_root: Path) -> None:
        env = os.environ.copy()
        env.pop("CORPUS_DIR", None)
        env.pop("OUTPUT_DIR", None)
        r = subprocess.run(
            [sys.executable, "-m", "podcast_scraper.cli", "upgrade", "status"],
            capture_output=True,
            text=True,
            cwd=str(project_root),
            timeout=60,
            env=env,
        )
        assert r.returncode == 1  # no --corpus-dir → error


def _build_real_corpus(root: Path) -> None:
    """A minimal corpus the from-corpus indexer can walk: metadata → gi.json + transcript."""
    (root / "metadata").mkdir(parents=True)
    (root / "ep1.txt").write_text(
        "The central bank signaled a major rate policy shift today. " * 8, encoding="utf-8"
    )
    (root / "ep1.gi.json").write_text(
        json.dumps(
            {
                "episode_id": "ep1",
                "nodes": [
                    {
                        "id": "insight:n1",
                        "type": "Insight",
                        "properties": {"text": "central bank shifted policy", "grounded": True},
                    },
                    {
                        "id": "quote:q1",
                        "type": "Quote",
                        "properties": {
                            "text": "we are shifting policy",
                            "timestamp_start_ms": 1000,
                            "timestamp_end_ms": 4000,
                        },
                    },
                ],
                "edges": [{"type": "SUPPORTED_BY", "from": "insight:n1", "to": "quote:q1"}],
            }
        ),
        encoding="utf-8",
    )
    (root / "metadata" / "ep1.metadata.json").write_text(
        json.dumps(
            {
                "episode": {"episode_id": "ep1", "published_date": "2026-01-01"},
                "feed": {"feed_id": "show1", "title": "Show 1"},
                "grounded_insights": {"artifact_path": "ep1.gi.json"},
                "content": {"transcript_file_path": "ep1.txt"},
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def corpus_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The per-process test database, its corpus tables empty, as the database both the import
    and the index build of the CLI write (the index is built from the corpus rows)."""
    from sqlalchemy import create_engine

    from tests._corpus_rows import _empty_corpus_tables as empty_corpus_tables
    from tests._database import worker_database_url

    url = worker_database_url()
    if url is None:
        pytest.fail("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            empty_corpus_tables(conn)
    finally:
        engine.dispose()
    monkeypatch.setenv("PODCAST_DATABASE_URL", url)
    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", url)
    yield


def _import_corpus(root: Path, cwd: Path) -> None:
    r = _run_cli(["db", "import-corpus", "--root", str(root), "--unlisted", "review"], cwd)
    assert r.returncode == 0, f"db import-corpus: {r.returncode} {r.stderr!r}"
    assert "refused: 0" in r.stdout, r.stdout


@pytest.mark.usefixtures("corpus_database")
class TestIndexTwoTierCliE2E:
    @requires("sentence_transformers")  # builds a real index / runs the ML pipeline
    def test_index_two_tier_real_corpus_without_gi(
        self, project_root: Path, tmp_path: Path
    ) -> None:
        """Public's rows only: the transcript's segments. Insight rows come from GI, which an
        installed extension imports and indexes (its copy of this test checks ``insights=1``).
        ``index-two-tier`` clears the index each run, so a second run indexes the same rows
        again."""
        corpus = tmp_path / "corpus"
        _build_real_corpus(corpus)
        _import_corpus(corpus, project_root)
        r = _run_cli(
            ["index-two-tier", "--output-dir", str(corpus), "--allow-download"], project_root
        )
        assert r.returncode == 0, f"index-two-tier: {r.returncode} {r.stderr!r}"
        assert "segments=1" in r.stdout and "insights=0" in r.stdout
        assert (corpus / "search" / "lance_index").exists()
        again = _run_cli(
            ["index-two-tier", "--output-dir", str(corpus), "--allow-download"], project_root
        )
        assert again.returncode == 0, f"index-two-tier: {again.returncode} {again.stderr!r}"
        assert "segments=1" in again.stdout, again.stdout

    def test_index_two_tier_empty_corpus(self, project_root: Path, tmp_path: Path) -> None:
        r = _run_cli(["index-two-tier", "--output-dir", str(tmp_path)], project_root)
        assert r.returncode == 0, f"index-two-tier: {r.returncode} {r.stderr!r}"
        assert "episodes=0" in r.stdout  # no served item → nothing indexed, clean exit

    def test_index_two_tier_without_a_database_is_refused(
        self, project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("PODCAST_DATABASE_PIPELINE_RW_URL")
        r = _run_cli(["index-two-tier", "--output-dir", str(tmp_path)], project_root)
        assert r.returncode == 2, r.stderr
        assert "PODCAST_DATABASE_PIPELINE_RW_URL" in r.stderr
        assert "Traceback" not in r.stderr
        assert not (tmp_path / "search").exists()

    def test_index_two_tier_requires_output_dir(self, project_root: Path) -> None:
        r = _run_cli(["index-two-tier"], project_root)
        assert r.returncode == 2  # argparse: --output-dir required
